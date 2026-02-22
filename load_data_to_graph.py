from neo4j import GraphDatabase
import pandas as pd
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME")
PASSWORD = os.getenv("NEO4J_PASSWORD")

AUTH = (USERNAME, PASSWORD)
driver = GraphDatabase.driver(URI, auth=AUTH)

# --- Load CSVs ---
authors      = pd.read_csv("authors.csv").to_dict("records")
institutions = pd.read_csv("institutions.csv").to_dict("records")
topics       = pd.read_csv("topics.csv").to_dict("records")
affil_edges  = pd.read_csv("author_institution.csv").to_dict("records")
topic_edges  = pd.read_csv("author_topic.csv").to_dict("records")

BATCH = 500

def batch(data, size=BATCH):
    for i in range(0, len(data), size):
        yield data[i:i+size]

with driver.session() as session:

    # --- Constraints (run once, ensures uniqueness + index) ---
    session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (a:Author) REQUIRE a.id IS UNIQUE")
    session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (i:Institution) REQUIRE i.id IS UNIQUE")
    session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (t:Topic) REQUIRE t.id IS UNIQUE")

    # --- Nodes ---
    print("Loading authors...")
    for chunk in batch(authors):
        session.run("""
            UNWIND $rows AS row
            MERGE (a:Author {id: row.id})
            SET a.name    = row.name,
                a.works   = row.works,
                a.cited   = row.cited,
                a.h_index = row.h_index,
                a.i10_index = row.i10_index
        """, rows=chunk)

    print("Loading institutions...")
    for chunk in batch(institutions):
        session.run("""
            UNWIND $rows AS row
            MERGE (i:Institution {id: row.id})
            SET i.name    = row.name,
                i.country = row.country,
                i.type    = row.type
        """, rows=chunk)

    print("Loading topics...")
    for chunk in batch(topics):
        session.run("""
            UNWIND $rows AS row
            MERGE (t:Topic {id: row.id})
            SET t.name     = row.name,
                t.subfield = row.subfield,
                t.field    = row.field,
                t.domain   = row.domain
        """, rows=chunk)

    # --- Edges ---
    print("Loading affiliation edges...")
    for chunk in batch(affil_edges):
        session.run("""
            UNWIND $rows AS row
            MATCH (a:Author {id: row.author_id})
            MATCH (i:Institution {id: row.institution_id})
            MERGE (a)-[r:AFFILIATED_WITH {year: row.year}]->(i)
        """, rows=chunk)

    print("Loading topic edges...")
    for chunk in batch(topic_edges):
        session.run("""
            UNWIND $rows AS row
            MATCH (a:Author {id: row.author_id})
            MATCH (t:Topic {id: row.topic_id})
            MERGE (a)-[r:RESEARCHES]->(t)
            SET r.count = row.count,
                r.score = row.score
        """, rows=chunk)

print("Done! Graph loaded.")
driver.close()
