import json
from config import gemini

# ================================================
# QUESTION CLASSIFIER
# ================================================

def classify_question(question: str) -> str:
    """
    Classify whether the question needs:
    - 'cypher'  : counting, filtering, aggregation, ranking
    - 'walk'    : discovery, similarity, exploration
    - 'hybrid'  : both (complex questions)
    """
    prompt = f"""
You are a routing agent for a research knowledge graph.

Classify the following question into one of three categories:

1. "cypher" — the question requires counting, filtering by thresholds, 
   aggregating, or ranking across the full dataset. 
   Examples: "how many", "which has the most", "filter by h_index > 10",
   "top 5 institutions by citation count"

2. "walk" — the question requires discovery, exploration, finding similar 
   entities, or understanding relationships.
   Examples: "find researchers similar to X", "what topics are connected to Y",
   "explore connections between A and B"

3. "hybrid" — the question needs both filtering AND exploration.
   Examples: "find researchers in cardiology with h_index > 10 and show 
   their connections"

Return ONLY valid JSON:
{{"type": "cypher" | "walk" | "hybrid"}}

Question: {question}
"""
    response = gemini.generate_content(prompt)
    text = response.text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())["type"]
