import os
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME")
PASSWORD = os.getenv("NEO4J_PASSWORD")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ── Phase 0: Vector search ───────────────────────────────────────
TOP_N_CANDIDATES = 15        # topic nodes retrieved by vector search
                            # more topics = broader candidate pool in Phase 1

# ── Phase 1: Structured retrieval ───────────────────────────────
CANDIDATE_LIMIT = 20        # max authors returned by Neo4j structured query
                            # these are your actual answer candidates
                            # ranked by citation count

# ── Phase 2: Beam search enrichment ─────────────────────────────
ENRICH_DEPTH = 2            # hops from each confirmed author
                            # 2 is enough: Author → Topic → CoAuthor
                            #              Author → Institution
ENRICH_BEAM_WIDTH = 4       # paths kept per author during enrichment
CONSTRAINT_ALPHA = 0.3      # weight for progress toward query
PATH_COHERENCE_BETA = 0.2   # weight for path coherence
                            # relevance weight = 1 - 0.3 - 0.2 = 0.5

# ── Shared clients ───────────────────────────────────────────────
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

genai.configure(api_key=GEMINI_API_KEY)
gemini = genai.GenerativeModel("gemini-2.5-flash")

AUTH = (USERNAME, PASSWORD)
driver = GraphDatabase.driver(URI, auth=AUTH)