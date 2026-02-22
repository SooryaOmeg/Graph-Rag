import json
from config import gemini, embedder

# ================================================
# ROUTER
# ================================================

def route_question(question: str) -> dict:
    """
    Ask Gemini which node types are relevant entry points
    and what search terms to use for each.
    """
    prompt = f"""
You are a routing agent for a research knowledge graph.
The graph has three node types:
- Author: researchers with name, works, citations, h_index, i10_index
- Topic: research areas with name, field, domain, subfield
- Institution: universities/hospitals with name, country, type

Given the question, decide which node types are relevant entry points
and what search term to use for each.

Return ONLY valid JSON:
{{
    "entry_nodes": ["Author", "Topic"],
    "search_terms": {{
        "Author": "cardiology researcher high citations",
        "Topic": "cardiology heart disease"
    }}
}}

Question: {question}
"""
    response = gemini.generate_content(prompt)
    text = response.text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


# ================================================
# VECTOR SEARCH
# ================================================

def vector_search(session, node_type: str, search_term: str, top_n: int) -> list:
    """Find the top-N most similar nodes of a given type using vector similarity."""
    index_map = {
        "Author": "author_embeddings",
        "Topic": "topic_embeddings",
        "Institution": "institution_embeddings"
    }
    query_embedding = embedder.encode(
        search_term, normalize_embeddings=True
    ).tolist()

    result = session.run("""
        CALL db.index.vector.queryNodes($index, $top_n, $embedding)
        YIELD node, score
        RETURN 
            node.id AS id,
            node.name AS name,
            labels(node)[0] AS type,
            node.serialized_text AS text,
            node.embedding AS embedding,
            score
    """, index=index_map[node_type], top_n=top_n, embedding=query_embedding)

    return result.data()
