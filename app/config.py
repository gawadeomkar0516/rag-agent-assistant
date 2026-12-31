"""Central configuration. Nothing here fails at import time; the API key is
only required when an LLM call is actually made."""
import os
from pathlib import Path

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "openai/gpt-oss-20b")

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 300))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 100))
TOP_K = int(os.environ.get("TOP_K", 6))
MAX_AGENT_STEPS = 4

DATA_DIR = Path(os.environ.get("DATA_DIR", "data/sample_docs"))
LOG_PATH = Path(os.environ.get("LOG_PATH", "logs/queries.jsonl"))


def get_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY environment variable is not set")
    return key
