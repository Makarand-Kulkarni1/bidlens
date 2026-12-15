"""All settings live here, so you change them in one place."""
import os
from dotenv import load_dotenv

load_dotenv()  # reads the .env file into environment variables

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "models/gemini-embedding-001")
CHUNK_SIZE = 1200      # characters per chunk
CHUNK_OVERLAP = 200    # repeated text, so a sentence is not lost at a cut
TOP_K = 5              # chunks sent to the LLM
BATCH_SIZE = 20        # chunks stored per call
COLLECTION = "tenders"
APP_API_KEY = os.getenv("APP_API_KEY", "")
MAX_PAGES = 60   # reject bigger PDFs
MAX_MB = 10
DATABASE_URL = os.getenv("DATABASE_URL", "")
EMBED_DIM = 768  # shrink Gemini's default 3072 numbers per chunk to 768