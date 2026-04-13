import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

FAQ_PATH = Path(__file__).parent / "steel_faq.json"


def load_faq_data(path: Path = FAQ_PATH) -> list[dict]:
    """Load FAQ entries from JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} FAQ entries from {path}")
    return data


def ingest_corpus(vector_store, path: Path = FAQ_PATH) -> int:
    """Load FAQ data and add to vector store. Returns document count."""
    data = load_faq_data(path)
    vector_store.add_documents(data)
    count = vector_store.count()
    logger.info(f"Ingested {count} documents into vector store")
    return count
