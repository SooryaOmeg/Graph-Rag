from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME")
PASSWORD = os.getenv("NEO4J_PASSWORD")

AUTH = (USERNAME, PASSWORD)
driver = GraphDatabase.driver(URI, auth=AUTH)
BATCH_SIZE = 100

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# ================================================
# INSTITUTIONS
# ================================================

def fetch_institutions(session):
    result = session.run("""
        MATCH (i:Institution)
        OPTIONAL MATCH (a:Author)-[:AFFILIATED_WITH]->(i)
        RETURN 
            i.id AS id,
            i.name AS name,
            i.country AS country,
            i.type AS type,
            count(DISTINCT a) AS author_count
    """)
    return result.data()

def serialize_institution(record):
    name = record["name"] or "Unknown"
    country = record["country"] or "Unknown"
    inst_type = record["type"] or "Unknown"
    author_count = record["author_count"] or 0

    return f"""Institution: {name}.
Country: {country}. Type: {inst_type}.
Number of affiliated authors in dataset: {author_count}."""

# ================================================
# TOPICS
# ================================================

def fetch_topics(session):
    result = session.run("""
        MATCH (t:Topic)
        OPTIONAL MATCH (a:Author)-[r:RESEARCHES]->(t)
        RETURN
            t.id AS id,
            t.name AS name,
            t.field AS field,
            t.domain AS domain,
            t.subfield AS subfield,
            count(DISTINCT a) AS author_count,
            avg(r.score) AS avg_score
    """)
    return result.data()

def serialize_topic(record):
    name = record["name"] or "Unknown"
    field = record["field"] or "Unknown"
    domain = record["domain"] or "Unknown"
    subfield = record["subfield"] or "Unknown"
    author_count = record["author_count"] or 0
    avg_score = round(record["avg_score"] or 0, 3)

    return f"""Topic: {name}.
Field: {field}. Domain: {domain}. Subfield: {subfield}.
Number of researchers in dataset: {author_count}.
Average relevance score among researchers: {avg_score}."""

# ================================================
# SHARED: Store + Index
# ================================================

def store_embeddings(session, batch, label):
    session.run(f"""
        UNWIND $batch AS row
        MATCH (n:{label} {{id: row.id}})
        SET n.embedding = row.embedding,
            n.serialized_text = row.text
    """, batch=batch)

def create_vector_index(session, label, index_name):
    session.run(f"""
        CREATE VECTOR INDEX {index_name} IF NOT EXISTS
        FOR (n:{label}) ON (n.embedding)
        OPTIONS {{
            indexConfig: {{
                `vector.dimensions`: 384,
                `vector.similarity_function`: 'cosine'
            }}
        }}
    """)
    print(f"Vector index created for {label}.")

def embed_and_store(session, records, serialize_fn, label, index_name):
    create_vector_index(session, label, index_name)
    print(f"Fetched {len(records)} {label} nodes. Embedding...")

    batch = []
    for i, record in enumerate(records):
        text = serialize_fn(record)
        embedding = model.encode(text, normalize_embeddings=True).tolist()

        batch.append({
            "id": record["id"],
            "text": text,
            "embedding": embedding
        })

        if len(batch) >= BATCH_SIZE:
            store_embeddings(session, batch, label)
            print(f"Stored {i+1}/{len(records)} {label} nodes...")
            batch = []

    if batch:
        store_embeddings(session, batch, label)

    print(f"All {label} embeddings stored!\n")

# ================================================
# MAIN
# ================================================

with driver.session() as session:

    # Institutions
    institutions = fetch_institutions(session)
    embed_and_store(
        session, institutions,
        serialize_institution,
        label="Institution",
        index_name="institution_embeddings"
    )

    # Topics
    topics = fetch_topics(session)
    embed_and_store(
        session, topics,
        serialize_topic,
        label="Topic",
        index_name="topic_embeddings"
    )

driver.close()
print("Done!")