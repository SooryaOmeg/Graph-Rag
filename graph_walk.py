import numpy as np

# ================================================
# FETCH NEIGHBORS
# ================================================

def fetch_neighbors(session, node_id: str, node_type: str) -> list:
    """Fetch all neighboring nodes (with embeddings) for a given node."""
    if node_type == "Author":
        result = session.run("""
            MATCH (a:Author {id: $id})-[r]->(neighbor)
            WHERE neighbor.embedding IS NOT NULL
            RETURN 
                neighbor.id AS id,
                neighbor.name AS name,
                labels(neighbor)[0] AS type,
                neighbor.serialized_text AS text,
                neighbor.embedding AS embedding,
                type(r) AS relationship,
                properties(r) AS rel_props
            UNION
            MATCH (neighbor)-[r]->(a:Author {id: $id})
            WHERE neighbor.embedding IS NOT NULL
            RETURN 
                neighbor.id AS id,
                neighbor.name AS name,
                labels(neighbor)[0] AS type,
                neighbor.serialized_text AS text,
                neighbor.embedding AS embedding,
                type(r) AS relationship,
                properties(r) AS rel_props
        """, id=node_id)
    elif node_type == "Topic":
        result = session.run("""
            MATCH (a:Author)-[r:RESEARCHES]->(t:Topic {id: $id})
            WHERE a.embedding IS NOT NULL
            RETURN 
                a.id AS id,
                a.name AS name,
                labels(a)[0] AS type,
                a.serialized_text AS text,
                a.embedding AS embedding,
                type(r) AS relationship,
                properties(r) AS rel_props
        """, id=node_id)
    elif node_type == "Institution":
        result = session.run("""
            MATCH (a:Author)-[r:AFFILIATED_WITH]->(i:Institution {id: $id})
            WHERE a.embedding IS NOT NULL
            RETURN 
                a.id AS id,
                a.name AS name,
                labels(a)[0] AS type,
                a.serialized_text AS text,
                a.embedding AS embedding,
                type(r) AS relationship,
                properties(r) AS rel_props
        """, id=node_id)
    return result.data()


# ================================================
# BIASED RANDOM WALK
# ================================================

def compute_similarity(e1, e2):
    """Cosine similarity between two embedding vectors."""
    v1, v2 = np.array(e1), np.array(e2)
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))


def sample_next_node(neighbors, question_embedding, temperature):
    """Softmax-weighted sampling biased toward the question embedding."""
    if not neighbors:
        return None
    scores = np.array([
        compute_similarity(n["embedding"], question_embedding)
        if n.get("embedding") else 0.0
        for n in neighbors
    ])
    scaled = scores / temperature
    exp_scores = np.exp(scaled - np.max(scaled))
    probabilities = exp_scores / exp_scores.sum()
    return neighbors[np.random.choice(len(neighbors), p=probabilities)]


def biased_random_walk(session, entry_node, question_embedding, depth, temperature):
    """Walk the graph from an entry node, biased toward the question."""
    path = []
    visited = set()
    current_node = entry_node
    visited.add(current_node["id"])
    path.append({"node": current_node, "relationship": None})

    for _ in range(depth):
        neighbors = fetch_neighbors(session, current_node["id"], current_node["type"])
        neighbors = [n for n in neighbors if n["id"] not in visited]
        if not neighbors:
            break
        next_node = sample_next_node(neighbors, question_embedding, temperature)
        if not next_node:
            break
        visited.add(next_node["id"])
        path.append({
            "node": next_node,
            "relationship": next_node.get("relationship")
        })
        current_node = next_node

    return path


# ================================================
# CONTEXT BUILDER
# ================================================

def build_context(all_paths):
    """Serialize all walk paths into a deduplicated text context."""
    seen_nodes = set()
    context_parts = []

    for path_idx, path in enumerate(all_paths):
        context_parts.append(f"\n--- Path {path_idx + 1} ---")
        for step_idx, step in enumerate(path):
            node = step["node"]
            relationship = step["relationship"]

            node_key = node["id"]
            if node_key in seen_nodes:
                context_parts.append(
                    f"  → via {relationship} → [already seen: {node['name']}]"
                )
                continue
            seen_nodes.add(node_key)

            if step_idx == 0:
                context_parts.append(f"START: [{node['type']}] {node['text']}")
            else:
                context_parts.append(
                    f"  → via {relationship} → [{node['type']}] {node['text']}"
                )

    return "\n".join(context_parts)
