from neo4j import GraphDatabase
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Get credentials from environment variables
URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME")
PASSWORD = os.getenv("NEO4J_PASSWORD")

class Neo4jClient:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def test_connection(self):
        query = "RETURN 'Connected to Neo4j!' AS message"
        with self.driver.session() as session:
            result = session.run(query)
            for record in result:
                print(record["message"])


if __name__ == "__main__":
    client = Neo4jClient(URI, USERNAME, PASSWORD)

    try:
        client.test_connection()
    finally:
        client.close()
