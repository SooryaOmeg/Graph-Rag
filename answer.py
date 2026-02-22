from config import gemini

# ================================================
# ANSWER GENERATOR
# ================================================

def generate_answer(question: str, context: str) -> str:
    """Send the question and graph context to Gemini and return an answer."""
    prompt = f"""
You are an expert research analyst with access to a knowledge graph
of academic authors, their research topics, and institutional affiliations.

Use the context below to answer the question.
Pay attention to patterns and connections that emerge across paths.
If the context does not contain enough information, say so clearly.

Context:
{context}

Question: {question}

Answer:
"""
    return gemini.generate_content(prompt).text
