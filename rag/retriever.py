import logging

logger = logging.getLogger(__name__)


class Retriever:
    """Retrieval logic with post-processing."""

    def __init__(self, vector_store, similarity_threshold: float = 0.3):
        self.vector_store = vector_store
        self.similarity_threshold = similarity_threshold

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search for similar documents, filter by threshold."""
        results = self.vector_store.query(query, top_k=top_k)

        # Filter by similarity threshold
        filtered = [r for r in results if r["score"] >= self.similarity_threshold]

        if not filtered:
            logger.info(f"No results above threshold {self.similarity_threshold} for: {query}")

        return filtered
