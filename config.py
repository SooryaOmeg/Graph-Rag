import os
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv

# ================================================
# CONFIG
# ================================================

load_dotenv()

URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME")
PASSWORD = os.getenv("NEO4J_PASSWORD")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Walk parameters
TOP_N_CANDIDATES = 5  # number of entry nodes per node type
WALK_DEPTH = 6        # hops per walk
TEMPERATURE = 0.7     # 0.1 = focused, 1.0 = exploratory

# ================================================
# SHARED CLIENTS
# ================================================

print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

genai.configure(api_key=GEMINI_API_KEY)
gemini = genai.GenerativeModel("gemini-2.5-flash")

AUTH = (USERNAME, PASSWORD)
driver = GraphDatabase.driver(URI, auth=AUTH)
