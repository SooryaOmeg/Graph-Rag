import numpy as np

# ================================================
# GRAPH WALK — Two-Phase Retrieval
# ================================================
#
# Phase 1: get_candidates()
#   Structured Neo4j query using hard filters (country, institution type).
#   Finds ALL authors matching (topic ∩ country ∩ institution_type).
#   This is exact — no embeddings, no drift, no missing results.
#   Returns up to CANDIDATE_LIMIT authors ranked by citation count.
#
# Phase 2: beam_search_enrich()
#   Starts from each confirmed candidate author.
#   Walks outward to enrich context: co-topics, collaborators,
#   related institutions.
#   Depth is shallow (2) — we already have the right authors,
#   we just want surrounding context for Gemini.
#
# Why this split:
#   Beam search alone cannot reliably find all relevant authors
#   in a topic cluster with 80+ members — it only explores a
#   tiny fraction before hitting depth limit.
#   Neo4j structured queries find ALL matches instantly.
#   Beam search then adds the relational context that makes
#   Gemini's answer richer and more useful.
# ================================================


# ── Phase 1: Structured candidate retrieval ──────────────────────

def get_candidates(session, topic_ids: list, structured_filters: dict,
                   limit: int = 20) -> list:
    """
    Find authors who research ANY of the given topics AND satisfy
    the structured filters (country, institution type).

    Falls back progressively if no results:
      1. topic ∩ country ∩ institution_type  (full constraints)
      2. topic ∩ country                     (drop institution type)
      3. topic only                           (drop country too)

    Args:
        session:            Neo4j session
        topic_ids:          List of topic node IDs from vector search
        structured_filters: {"country_codes": [...], "institution_types": [...]}
        limit:              Max authors to return
    """
    country_codes = structured_filters.get("country_codes", [])
    institution_types = structured_filters.get("institution_types", [])

    # Attempt 1: full constraints
    if country_codes and institution_types:
        result = _query_candidates(
            session, topic_ids, country_codes, institution_types, limit
        )
        if result:
            print(f"  [Candidates] Found {len(result)} via full constraints "
                  f"(topic + country + institution type)")
            return result

    # Attempt 2: country only
    if country_codes:
        result = _query_candidates(
            session, topic_ids, country_codes, [], limit
        )
        if result:
            print(f"  [Candidates] Found {len(result)} via topic + country "
                  f"(institution type dropped)")
            return result

    # Attempt 3: topic only
    result = _query_candidates(session, topic_ids, [], [], limit)
    print(f"  [Candidates] Found {len(result)} via topic only "
          f"(no geographic filter — sparse data)")
    return result


def _query_candidates(session, topic_ids: list, country_codes: list,
                      institution_types: list, limit: int) -> list:
    """
    Parameterized Neo4j query. No LLM touches this Cypher.
    All values injected as parameters — zero hallucination risk.
    """
    has_country = bool(country_codes)
    has_type = bool(institution_types)

    if has_country or has_type:
        # Need to join through Institution
        country_clause = "AND i.country IN $country_codes" if has_country else ""
        type_clause = "AND i.type IN $institution_types" if has_type else ""

        cypher = f"""
            MATCH (a:Author)-[:RESEARCHES]->(t:Topic)
            WHERE t.id IN $topic_ids
            AND a.embedding IS NOT NULL
            MATCH (a)-[:AFFILIATED_WITH]->(i:Institution)
            WHERE 1=1 {country_clause} {type_clause}
            WITH a, collect(DISTINCT t.name) AS matched_topics
            RETURN
                a.id AS id,
                a.name AS name,
                labels(a)[0] AS type,
                a.serialized_text AS text,
                a.embedding AS embedding,
                matched_topics,
                a.cited AS citations
            ORDER BY a.cited DESC
            LIMIT $limit
        """
    else:
        # Topic only — no institution join needed
        cypher = """
            MATCH (a:Author)-[:RESEARCHES]->(t:Topic)
            WHERE t.id IN $topic_ids
            AND a.embedding IS NOT NULL
            WITH a, collect(DISTINCT t.name) AS matched_topics
            RETURN
                a.id AS id,
                a.name AS name,
                labels(a)[0] AS type,
                a.serialized_text AS text,
                a.embedding AS embedding,
                matched_topics,
                a.cited_by_count AS citations
            ORDER BY a.cited_by_count DESC
            LIMIT $limit
        """

    result = session.run(
        cypher,
        topic_ids=topic_ids,
        country_codes=country_codes,
        institution_types=institution_types,
        limit=limit,
    )
    return result.data()


# ── Phase 2: Beam search for context enrichment ──────────────────

def compute_similarity(e1, e2) -> float:
    """Cosine similarity between two embedding vectors."""
    v1, v2 = np.array(e1), np.array(e2)
    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm == 0:
        return 0.0
    return float(np.dot(v1, v2) / norm)


def fetch_neighbors(session, node_id: str, node_type: str) -> list:
    """Fetch immediate neighbors with degree for beam expansion."""
    if node_type == "Author":
        result = session.run("""
            MATCH (a:Author {id: $id})-[r]->(neighbor)
            WHERE neighbor.embedding IS NOT NULL
            WITH neighbor, type(r) AS relationship
            OPTIONAL MATCH (neighbor)-[all_r]-()
            RETURN
                neighbor.id AS id,
                neighbor.name AS name,
                labels(neighbor)[0] AS type,
                neighbor.serialized_text AS text,
                neighbor.embedding AS embedding,
                relationship,
                count(all_r) AS degree
            UNION
            MATCH (neighbor)-[r]->(a:Author {id: $id})
            WHERE neighbor.embedding IS NOT NULL
            WITH neighbor, type(r) AS relationship
            OPTIONAL MATCH (neighbor)-[all_r]-()
            RETURN
                neighbor.id AS id,
                neighbor.name AS name,
                labels(neighbor)[0] AS type,
                neighbor.serialized_text AS text,
                neighbor.embedding AS embedding,
                relationship,
                count(all_r) AS degree
        """, id=node_id)

    elif node_type == "Topic":
        result = session.run("""
            MATCH (a:Author)-[r:RESEARCHES]->(t:Topic {id: $id})
            WHERE a.embedding IS NOT NULL
            WITH a, type(r) AS relationship
            OPTIONAL MATCH (a)-[all_r]-()
            RETURN
                a.id AS id,
                a.name AS name,
                labels(a)[0] AS type,
                a.serialized_text AS text,
                a.embedding AS embedding,
                relationship,
                count(all_r) AS degree
        """, id=node_id)

    elif node_type == "Institution":
        result = session.run("""
            MATCH (a:Author)-[r:AFFILIATED_WITH]->(i:Institution {id: $id})
            WHERE a.embedding IS NOT NULL
            WITH a, type(r) AS relationship
            OPTIONAL MATCH (a)-[all_r]-()
            RETURN
                a.id AS id,
                a.name AS name,
                labels(a)[0] AS type,
                a.serialized_text AS text,
                a.embedding AS embedding,
                relationship,
                count(all_r) AS degree
        """, id=node_id)

    else:
        return []

    return result.data()


def score_node(node: dict, query_embedding: list,
               prev_embedding: list, path_avg: np.ndarray,
               alpha: float, beta: float) -> float:
    """
    Score a candidate neighbor for beam expansion.

    score = (1-α-β)*relevance + α*progress + β*coherence - log(1+degree)

    relevance: cosine(node, query)
    progress:  moving toward query vs previous node
    coherence: fit with path history
    """
    if not node.get("embedding"):
        return -np.inf

    emb = node["embedding"]
    relevance_weight = max(0.0, 1.0 - alpha - beta)
    relevance = compute_similarity(emb, query_embedding)

    if prev_embedding:
        progress = relevance - compute_similarity(prev_embedding, query_embedding)
    else:
        progress = relevance

    coherence = (
        compute_similarity(emb, path_avg.tolist())
        if path_avg is not None else 0.0
    )

    degree = node.get("degree", 1) or 1

    return (
        relevance_weight * relevance
        + alpha * progress
        + beta * coherence
        - np.log1p(degree)
    )


def beam_search_enrich(session, author_node: dict, query_embedding: list,
                       depth: int = 2, beam_width: int = 4,
                       alpha: float = 0.3, beta: float = 0.2) -> list:
    """
    Shallow beam search from a CONFIRMED candidate author.
    Purpose: gather surrounding context (topics, collaborators,
    institutions) to enrich Gemini's answer — not to find candidates.

    Returns the single best path found.
    """
    if not author_node.get("embedding"):
        return [{"node": author_node, "relationship": None}]

    entry_emb = np.array(author_node["embedding"], dtype=float)
    initial_path = [{"node": author_node, "relationship": None}]
    beam = [(0.0, initial_path, entry_emb.copy(), {author_node["id"]})]

    for _ in range(depth):
        candidates = []

        for cum_score, path, emb_sum, visited in beam:
            current = path[-1]["node"]
            path_count = len(path)
            path_avg = emb_sum / path_count
            norm = np.linalg.norm(path_avg)
            path_avg_normalized = path_avg / norm if norm > 0 else None

            neighbors = fetch_neighbors(session, current["id"], current["type"])
            neighbors = [n for n in neighbors if n["id"] not in visited]

            if not neighbors:
                candidates.append((cum_score, path, emb_sum, visited))
                continue

            for neighbor in neighbors:
                ns = score_node(
                    node=neighbor,
                    query_embedding=query_embedding,
                    prev_embedding=current.get("embedding"),
                    path_avg=path_avg_normalized,
                    alpha=alpha,
                    beta=beta,
                )
                candidates.append((
                    cum_score + ns,
                    path + [{"node": neighbor,
                             "relationship": neighbor.get("relationship")}],
                    emb_sum + np.array(
                        neighbor.get("embedding", np.zeros_like(entry_emb)),
                        dtype=float),
                    visited | {neighbor["id"]},
                ))

        if not candidates:
            break

        candidates.sort(key=lambda x: x[0], reverse=True)
        beam = candidates[:beam_width]

    return beam[0][1]  # best path


# ── Context builder ───────────────────────────────────────────────

def build_context(all_paths: list) -> str:
    """Format enriched candidate paths into context string for Gemini."""
    context_parts = []
    for i, path in enumerate(all_paths):
        context_parts.append(f"\n--- Candidate {i + 1} ---")
        for step_idx, step in enumerate(path):
            node = step["node"]
            rel = step["relationship"]
            if step_idx == 0:
                context_parts.append(f"AUTHOR: {node['text']}")
            else:
                context_parts.append(
                    f"  → via {rel} → [{node['type']}] {node['text']}"
                )
    return "\n".join(context_parts)