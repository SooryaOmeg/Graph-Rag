from config import driver, embedder, TOP_N_CANDIDATES, WALK_DEPTH, TEMPERATURE
from classifier import classify_question
from cypher_engine import generate_cypher, execute_cypher
from router import route_question, vector_search
from graph_walk import biased_random_walk, build_context
from answer import generate_answer

# ================================================
# MAIN PIPELINE
# ================================================

def graph_rag(question: str, top_n=TOP_N_CANDIDATES,
              depth=WALK_DEPTH, temperature=TEMPERATURE):

    print(f"\nQuestion: {question}")
    print("=" * 60)

    question_embedding = embedder.encode(
        question, normalize_embeddings=True
    ).tolist()

    # --- Classify question type ---
    print("Classifying question...")
    q_type = classify_question(question)
    print(f"Question type: {q_type}")

    with driver.session() as session:

        context_parts = []

        # --- Cypher path ---
        if q_type in ["cypher", "hybrid"]:
            print("\nGenerating Cypher query...")
            try:
                cypher = generate_cypher(question)
                print(f"Generated Cypher:\n{cypher}\n")
                cypher_context = execute_cypher(session, cypher)
                context_parts.append("=== STRUCTURED QUERY RESULTS ===")
                context_parts.append(cypher_context)
            except Exception as e:
                print(f"Cypher path failed: {e}, falling back to walk only.")
                q_type = "walk"

        # --- Walk path ---
        if q_type in ["walk", "hybrid"]:
            print("\nRouting for graph walk...")
            route = route_question(question)
            print(f"Entry nodes: {route['entry_nodes']}")

            all_candidates = []
            for node_type in route["entry_nodes"]:
                search_term = route["search_terms"].get(node_type, question)
                candidates = vector_search(session, node_type, search_term, top_n)
                print(f"  {node_type}: {len(candidates)} candidates")
                for c in candidates:
                    print(f"    → {c['name']} (score: {c['score']:.3f})")
                all_candidates.extend(candidates)

            print(f"\nWalking graph (depth={depth}, temperature={temperature})...")
            all_paths = []
            for candidate in all_candidates:
                print(f"  Walking from: [{candidate['type']}] {candidate['name']}")
                path = biased_random_walk(
                    session, candidate, question_embedding, depth, temperature
                )
                all_paths.append(path)

            context_parts.append("=== GRAPH WALK RESULTS ===")
            context_parts.append(build_context(all_paths))

        # --- Generate answer ---
        full_context = "\n\n".join(context_parts)
        print("\nGenerating answer with Gemini...")
        answer = generate_answer(question, full_context)

    return answer
