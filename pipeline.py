from colorama import init, Fore, Style
from config import (
    driver, embedder,
    TOP_N_CANDIDATES, ENRICH_DEPTH, ENRICH_BEAM_WIDTH,
    CANDIDATE_LIMIT, CONSTRAINT_ALPHA, PATH_COHERENCE_BETA
)
from router import route_question, vector_search
from graph_walk import get_candidates, beam_search_enrich, build_context
from answer import generate_answer

init(autoreset=True)

# ── Colour helpers ───────────────────────────────────────────────
def _sep(char="=", n=60):
    print(Style.DIM + char * n)

def _header(text):
    print(Fore.YELLOW + Style.BRIGHT + text)

def _question(text):
    print(Fore.CYAN + Style.BRIGHT + text)

def _info(text):
    print(Fore.GREEN + text)

def _detail(text):
    print(Fore.BLUE + text)

def _warn(text):
    print(Fore.RED + text)

def _context_header(text):
    print(Fore.MAGENTA + Style.BRIGHT + text)
# ────────────────────────────────────────────────────────────────


def graph_rag(
    question: str,
    top_n: int = TOP_N_CANDIDATES,
    candidate_limit: int = CANDIDATE_LIMIT,
    enrich_depth: int = ENRICH_DEPTH,
    enrich_beam_width: int = ENRICH_BEAM_WIDTH,
    alpha: float = CONSTRAINT_ALPHA,
    beta: float = PATH_COHERENCE_BETA,
):
    _question(f"\nQuestion: {question}")
    _sep()

    if alpha + beta > 1.0:
        _warn(f"WARNING: alpha ({alpha}) + beta ({beta}) > 1.0 — "
              f"relevance weight is negative. Adjust config.")

    query_embedding = embedder.encode(
        question, normalize_embeddings=True
    ).tolist()

    with driver.session() as session:

        # ── Phase 0: Route ────────────────────────────────────────
        _header("\nRouting question...")
        route = route_question(question)
        _info(f"Entry nodes:        {route['entry_nodes']}")
        _info(f"Structured filters: {route['structured_filters']}")

        # ── Phase 0b: Vector search for topic entry nodes ─────────
        _header("\nVector search for entry topics...")
        topic_ids = []
        for node_type in route["entry_nodes"]:
            search_term = route["search_terms"].get(node_type, question)
            candidates = vector_search(session, node_type, search_term, top_n)
            _info(f"  {node_type}: {len(candidates)} candidates")
            for c in candidates:
                _detail(f"    → {c['name']} (score: {c['score']:.3f})")
            if node_type == "Topic":
                topic_ids.extend([c["id"] for c in candidates])

        # ── Phase 1: Structured candidate retrieval ───────────────
        _header("\nPhase 1: Structured candidate retrieval...")
        structured_filters = route["structured_filters"]
        _info(f"  Country filter:          {structured_filters.get('country_codes', [])}")
        _info(f"  Institution type filter: {structured_filters.get('institution_types', [])}")

        author_candidates = get_candidates(
            session=session,
            topic_ids=topic_ids,
            structured_filters=structured_filters,
            limit=candidate_limit,
        )

        if not author_candidates:
            _warn("  No candidates found. Check your graph data.")
            return "No relevant researchers found in the knowledge graph."

        _info(f"  Returning top {len(author_candidates)} authors by citation count:")
        for a in author_candidates:
            _detail(f"    → {a['name']} | citations: {a.get('citations', 0)} "
                    f"| topics: {a.get('matched_topics', [])}")

        # ── Phase 2: Beam search enrichment ───────────────────────
        _header(f"\nPhase 2: Enriching {len(author_candidates)} candidates "
                f"(depth={enrich_depth}, beam_width={enrich_beam_width})...")

        all_paths = []
        for author in author_candidates:
            path = beam_search_enrich(
                session=session,
                author_node=author,
                query_embedding=query_embedding,
                depth=enrich_depth,
                beam_width=enrich_beam_width,
                alpha=alpha,
                beta=beta,
            )
            _detail(f"  {author['name']} → enriched to depth {len(path) - 1}")
            all_paths.append(path)

        # ── Build context & answer ────────────────────────────────
        context = build_context(all_paths)

        print()
        _sep()
        _context_header("CONTEXT BEING PASSED TO GEMINI:")
        _sep()
        print(Style.DIM + context)
        _sep()
        print()
        _header("Generating answer...")
        answer = generate_answer(question, context)

    return answer