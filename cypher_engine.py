import json
from config import gemini

INSTITUTION_TYPES = [
    "archive", "company", "education", "facility",
    "funder", "government", "healthcare", "nonprofit", "other"
]

TOPIC_FIELDS = [
    "Agricultural and Biological Sciences", "Arts and Humanities",
    "Biochemistry, Genetics and Molecular Biology",
    "Business, Management and Accounting", "Chemical Engineering",
    "Chemistry", "Computer Science", "Decision Sciences", "Dentistry",
    "Earth and Planetary Sciences", "Economics, Econometrics and Finance",
    "Energy", "Engineering", "Environmental Science", "Health Professions",
    "Immunology and Microbiology", "Materials Science", "Mathematics",
    "Medicine", "Neuroscience", "Nursing",
    "Pharmacology, Toxicology and Pharmaceutics",
    "Physics and Astronomy", "Psychology", "Social Sciences", "Veterinary"
]

TOPIC_DOMAINS = [
    "Health Sciences", "Life Sciences", "Physical Sciences", "Social Sciences"
]

H_INDEX_RANGE = {"min": 0, "max": 144}


def generate_cypher(question: str, anchor_ids: dict = None) -> str:
    """
    anchor_ids: dict of {node_type: [list of ids]} from vector search
    e.g. {"Topic": ["https://openalex.org/T123", ...],
          "Institution": ["https://openalex.org/I456", ...]}
    """

    # Build anchor context string if provided
    anchor_context = ""
    if anchor_ids:
        anchor_context = "\nVECTOR SEARCH ANCHORS — use these exact IDs to narrow your query:\n"
        for node_type, ids in anchor_ids.items():
            anchor_context += f"- {node_type} IDs: {ids}\n"
        anchor_context += """
Use these IDs in your WHERE clause like:
  WHERE t.id IN $topic_ids
  WHERE i.id IN $institution_ids
  WHERE a.id IN $author_ids
The parameter names must match exactly: $topic_ids, $institution_ids, $author_ids
"""

    prompt = f"""
You are an expert in Neo4j Cypher queries.

The knowledge graph has this schema:
- (a:Author) with properties: id, name, works, cited, h_index, i10_index
- (i:Institution) with properties: id, name, country, type
- (t:Topic) with properties: id, name, field, domain, subfield
- (a:Author)-[:AFFILIATED_WITH {{year}}]->(i:Institution)
- (a:Author)-[:RESEARCHES {{score, count}}]->(t:Topic)

IMPORTANT — use ONLY these exact values when filtering:

Institution types (i.type):
{INSTITUTION_TYPES}

Topic fields (t.field):
{TOPIC_FIELDS}

Topic domains (t.domain):
{TOPIC_DOMAINS}

h_index range: {H_INDEX_RANGE["min"]} to {H_INDEX_RANGE["max"]}

{anchor_context}

RULES:
1. For country filtering, use CONTAINS or toLower() since country codes vary.
   Example: toLower(i.country) CONTAINS 'us' for United States,
            toLower(i.country) CONTAINS 'cn' for China
2. If anchor IDs are provided, ALWAYS use them as the primary filter.
   They are semantically matched and more precise than field/domain guessing.
3. For topic names, NEVER filter by exact t.name — use t.field, t.domain, or anchor IDs.
4. For institution name filtering use CONTAINS.
5. Only use MATCH, WHERE, RETURN, ORDER BY, WITH, LIMIT — no write operations.
6. Always add LIMIT 50 at the end.
7. Return human readable fields like name, not just ids.

Generate a Cypher query to answer this question.
Return ONLY the raw Cypher query, no explanation, no markdown.

Question: {question}
"""
    response = gemini.generate_content(prompt)
    query = response.text.strip()

    if query.startswith("```"):
        query = query.split("```")[1]
        if query.startswith("cypher"):
            query = query[6:]
    query = query.strip()

    forbidden = ["CREATE", "DELETE", "MERGE", "SET", "REMOVE", "DROP"]
    for word in forbidden:
        if word in query.upper():
            raise ValueError(f"Unsafe Cypher detected: contains {word}")

    return query


def execute_cypher(session, query: str, anchor_ids: dict = None) -> str:
    """
    anchor_ids: same dict passed to generate_cypher,
    used to inject actual ID lists as Cypher parameters.
    """
    try:
        # Build params from anchor_ids so $topic_ids etc work in the query
        params = {}
        if anchor_ids:
            if "Topic" in anchor_ids:
                params["topic_ids"] = anchor_ids["Topic"]
            if "Institution" in anchor_ids:
                params["institution_ids"] = anchor_ids["Institution"]
            if "Author" in anchor_ids:
                params["author_ids"] = anchor_ids["Author"]

        result = session.run(query, **params)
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