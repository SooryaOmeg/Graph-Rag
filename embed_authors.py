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

# --- Load model ---
# all-MiniLM-L6-v2 is a great balance of speed and quality
# produces 384-dimensional vectors
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

driver = GraphDatabase.driver(URI, auth=AUTH)

# --- Step 1: Pull Authors with their context from Neo4j ---
def fetch_authors(session):
    result = session.run("""
        MATCH (a:Author)
        OPTIONAL MATCH (a)-[r:RESEARCHES]->(t:Topic)
        OPTIONAL MATCH (a)-[af:AFFILIATED_WITH]->(i:Institution)
        RETURN 
            a.id AS id,
            a.name AS name,
            a.works AS works,
            a.cited AS cited,
            a.h_index AS h_index,
            a.i10_index AS i10_index,
            collect(DISTINCT {
                name: t.name, 
                field: t.field, 
                score: r.score
            }) AS topics,
            collect(DISTINCT {
                name: i.name, 
                country: i.country, 
                year: af.year
            }) AS institutions
    """)
    return result.data()

# --- Step 2: Serialize Author into a meaningful text string ---
def serialize_author(record):
    name = record["name"] or "Unknown"
    works = record["works"] or 0
    cited = record["cited"] or 0
    h_index = record["h_index"] or 0
    i10_index = record["i10_index"] or 0

    # Build topics string, sorted by score so most relevant come first
    topics = [t for t in record["topics"] if t.get("name")]
    topics_sorted = sorted(topics, key=lambda x: x.get("score") or 0, reverse=True)
    topics_str = ", ".join(
        [f"{t['name']} ({t['field']})" for t in topics_sorted[:5]]  # top 5 topics
    ) or "No topics"

    # Build institutions string with years
    institutions = [i for i in record["institutions"] if i.get("name")]
    institutions_str = ", ".join(
        [f"{i['name']} ({i['country']}, {i['year']})" for i in institutions]
    ) or "No institutional affiliation"

    return f"""Author: {name}.
Published works: {works}. Total citations: {cited}.
H-index: {h_index}. i10-index: {i10_index}.
Research areas: {topics_str}.
Affiliated with: {institutions_str}."""

# --- Step 3: Store embeddings back in Neo4j ---
def store_embeddings(session, batch):
    session.run("""
        UNWIND $batch AS row
        MATCH (a:Author {id: row.id})
        SET a.embedding = row.embedding,
            a.serialized_text = row.text
    """, batch=batch)

# --- Step 4: Create vector index ---
def create_vector_index(session):
    session.run("""
        CREATE VECTOR INDEX author_embeddings IF NOT EXISTS
        FOR (a:Author) ON (a.embedding)
        OPTIONS {
            indexConfig: {
                `vector.dimensions`: 384,
                `vector.similarity_function`: 'cosine'
            }
        }
    """)
    print("Vector index created.")

# --- Main pipeline ---
with driver.session() as session:

    # Create index first
    create_vector_index(session)

    # Fetch all authors with context
    print("Fetching authors from Neo4j...")
    authors = fetch_authors(session)
    print(f"Found {len(authors)} authors.")

    # Process in batches
    batch = []
    for i, record in enumerate(authors):
        text = serialize_author(record)
        embedding = model.encode(text, normalize_embeddings=True).tolist()

        batch.append({
            "id": record["id"],
            "text": text,
            "embedding": embedding
        })

        # Store when batch is full
        if len(batch) >= BATCH_SIZE:
            store_embeddings(session, batch)
            print(f"Stored {i+1}/{len(authors)} authors...")
            batch = []

    # Store remaining
    if batch:
        store_embeddings(session, batch)

    print("All author embeddings stored!")

driver.close()