from config import gemini

# ================================================
# CYPHER GENERATOR & EXECUTOR
# ================================================

def generate_cypher(question: str) -> str:
    """
    Ask Gemini to generate a safe read-only Cypher query
    for analytical/counting questions.
    """
    prompt = f"""
You are an expert in Neo4j Cypher queries.

The knowledge graph has this schema:
- (a:Author) with properties: id, name, works, cited, h_index, i10_index
- (i:Institution) with properties: id, name, country, type
- (t:Topic) with properties: id, name, field, domain, subfield
- (a:Author)-[:AFFILIATED_WITH {{year}}]->(i:Institution)
- (a:Author)-[:RESEARCHES {{score, count}}]->(t:Topic)

Generate a READ-ONLY Cypher query (only MATCH, WHERE, RETURN, ORDER BY, LIMIT)
to answer this question. Always add LIMIT 50 at the end.
Return ONLY the raw Cypher query, no explanation, no markdown.

Question: {question}
"""
    response = gemini.generate_content(prompt)
    query = response.text.strip()

    # Strip markdown if present
    if query.startswith("```"):
        query = query.split("```")[1]
        if query.startswith("cypher"):
            query = query[6:]
    query = query.strip()

    # Safety check — block any write operations
    forbidden = ["CREATE", "DELETE", "MERGE", "SET", "REMOVE", "DROP"]
    for word in forbidden:
        if word in query.upper():
            raise ValueError(f"Unsafe Cypher detected: contains {word}")

    return query


def execute_cypher(session, query: str) -> str:
    """Execute Cypher and format results as readable text."""
    try:
        result = session.run(query)
        records = result.data()

        if not records:
            return "No results found for this query."

        lines = []
        for i, record in enumerate(records):
            line = " | ".join(
                [f"{k}: {v}" for k, v in record.items() if v is not None]
            )
            lines.append(f"{i+1}. {line}")

        return f"Query results ({len(records)} records):\n" + "\n".join(lines)

    except Exception as e:
        return f"Cypher execution failed: {str(e)}"
