from config import gemini

# ================================================
# ANSWER GENERATOR
# ================================================

def generate_answer(question: str, context: str) -> str:
    prompt = f"""
You are an expert research analyst with access to a knowledge graph
of academic authors, their research topics, and institutional affiliations.

Use the context below to answer the question.

IMPORTANT INSTRUCTIONS:
- Researchers are identified by their research TOPICS, not job titles.
  A researcher whose topics include "Cardiac Valve Diseases" or
  "Cardiac Surgery Techniques" IS a cardiac researcher for this query.
  Do not refuse to identify someone because their exact job title
  is not stated — infer from their research areas.
- Report ALL relevant researchers found. Do not omit any.
- For each researcher include: name, key research areas, institution, country.
- If multiple researchers are found, list all of them clearly.
- Only say the context is insufficient if NO relevant researchers 
  appear at all after genuinely checking all candidates.
- If the context shows researchers from the wrong country or institution,
  say so clearly rather than presenting them as matches.

Context:
{context}

Question: {question}

Answer:
"""
    return gemini.generate_content(prompt).text