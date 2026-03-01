import json
from config import gemini, embedder

# ================================================
# ROUTER
# ================================================
# Two responsibilities:
#   1. route_question()  — LLM decides entry nodes + search terms
#   2. vector_search()   — embed search term, query Neo4j vector index
#
# Also extracts structured filters (country codes, institution types)
# that get passed to the Neo4j candidate retrieval phase.
# These are HARD filters — not soft embedding biases.
# ================================================

# Natural language → ISO 3166-1 alpha-2
COUNTRY_MAP = {
    "american": "US", "united states": "US", "usa": "US", "u.s.": "US",
    "chinese": "CN", "china": "CN",
    "british": "GB", "uk": "GB", "united kingdom": "GB", "english": "GB",
    "german": "DE", "germany": "DE",
    "french": "FR", "france": "FR",
    "japanese": "JP", "japan": "JP",
    "canadian": "CA", "canada": "CA",
    "indian": "IN", "india": "IN",
    "brazilian": "BR", "brazil": "BR",
    "indonesian": "ID", "indonesia": "ID",
    "australian": "AU", "australia": "AU",
    "italian": "IT", "italy": "IT",
    "spanish": "ES", "spain": "ES",
    "korean": "KR", "south korea": "KR",
}

# Natural language → Neo4j Institution.type values
INSTITUTION_TYPE_MAP = {
    "hospital": "healthcare",
    "hospitals": "healthcare",
    "clinic": "healthcare",
    "medical center": "healthcare",
    "university": "education",
    "universities": "education",
    "college": "education",
    "institute": "education",
    "lab": "facility",
    "laboratory": "facility",
    "company": "company",
    "corporation": "company",
}


def extract_structured_filters(question: str) -> dict:
    """
    Extract hard filter values directly from the question text.
    These bypass embedding search entirely — they are used as exact
    WHERE clauses in the Neo4j candidate retrieval query.

    Returns:
        {
            "country_codes": ["US"],          # ISO codes, can be multiple
            "institution_types": ["healthcare"] # Neo4j type values
        }
    """
    q = question.lower()

    country_codes = list({
        code for keyword, code in COUNTRY_MAP.items()
        if keyword in q
    })

    institution_types = list({
        itype for keyword, itype in INSTITUTION_TYPE_MAP.items()
        if keyword in q
    })

    return {
        "country_codes": country_codes,
        "institution_types": institution_types,
    }


def route_question(question: str) -> dict:
    """
    Use Gemini to determine:
      - entry_nodes: which node type to start vector search from
      - search_terms: what to search for per entry node type

    Also attaches structured_filters extracted from the question text
    for use in the Neo4j candidate retrieval phase.
    """
    prompt = f"""
You are a routing agent for a research knowledge graph.
The graph has three node types:
- Author: researchers with name, works, citations, h_index, i10_index
- Topic: research areas with name, field, domain, subfield
- Institution: universities/hospitals with name, country, type

Given the question, identify:
1. The PRIMARY entry node type for semantic search
2. The best search term for that entry node

ROUTING RULES — follow these exactly:

RULE 1 - Entry node selection:
  Use Topic as entry node when the question asks for researchers
  defined by their field: "cardiologists", "neuroscientists",
  "ML researchers", "physicists", "oncologists" etc.
  Use Author ONLY when the question names a specific person.
  Use Institution when the question is about a specific place.

RULE 2 - Topic search terms must be broad and multi-faceted:
  Use 6-10 related terms covering the FULL domain vocabulary,
  not just the obvious words. Think about subfields, methods,
  applications, and adjacent areas.
  Examples (Only examples, not to be used sacrosanct):
    "agriculture researchers" →
      "agriculture farming crop soil plant yield rural food pest irrigation"
    "ML researchers" →
      "machine learning deep learning neural network AI classification model"
    "cardiologists" →
      "cardiac surgery cardiology heart valve coronary artery aortic"
    "neuroscientists" →
      "neuroscience neurology brain neural cognitive memory"
  More terms = more topic nodes captured = better candidate coverage.

RULE 3 - No institution constraints in search_terms:
  Country and institution type are handled separately as hard filters.
  Do NOT include them in search_terms.

Return ONLY valid JSON with no constraints field — constraints are
handled by the structured filter system now:
{{
    "entry_nodes": ["Topic"],
    "search_terms": {{
        "Topic": "cardiac surgery cardiology heart valve"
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

    route = json.loads(text.strip())

    # Attach hard filters — these don't go through embedding search
    route["structured_filters"] = extract_structured_filters(question)

    return route


def vector_search(session, node_type: str, search_term: str, top_n: int) -> list:
    """Semantic vector search against Neo4j vector index."""
    index_map = {
        "Author": "author_embeddings",
        "Topic": "topic_embeddings",
        "Institution": "institution_embeddings",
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