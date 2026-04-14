import logging
from typing import Optional

logger = logging.getLogger(__name__)


class Retriever:
    """Retrieval logic with post-processing and optional reranking."""

    def __init__(
        self,
        vector_store,
        similarity_threshold: float = 0.3,
        reranker: Optional["Reranker"] = None,  # type hint only, avoid circular
    ):
        self.vector_store = vector_store
        self.similarity_threshold = similarity_threshold
        self.reranker = reranker

    def search(self, query: str, top_k: int = 5, use_rerank: bool = False) -> list[dict]:
        """
        Search for similar documents, optionally rerank results.

        Args:
            query: Search query
            top_k: Number of results to return
            use_rerank: If True and reranker is available, rerank results for better precision
        """
        # Import here to avoid circular dependency
        from config import settings

        # Determine how many to retrieve before reranking
        retrieve_k = top_k if not use_rerank or not self.reranker else settings.RERANK_TOP_K

        results = self.vector_store.query(query, top_k=retrieve_k)

        # Filter by similarity threshold
        filtered = [r for r in results if r["score"] >= self.similarity_threshold]

        if not filtered:
            logger.info(f"No results above threshold {self.similarity_threshold} for: {query}")
            return filtered

        # Rerank if enabled and reranker is available
        if use_rerank and self.reranker:
            filtered = self.reranker.rerank(query, filtered, top_k=top_k)

        return filtered
