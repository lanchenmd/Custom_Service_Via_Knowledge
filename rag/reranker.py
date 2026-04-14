"""
Reranker using Cross-Encoder for precision re-ranking of retrieved results.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Lazy import to avoid loading model at import time
_cross_encoder_model = {}


def _get_cross_encoder(model_name: str):
    """Lazy-load CrossEncoder model."""
    if model_name not in _cross_encoder_model:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading CrossEncoder model: {model_name}")
        _cross_encoder_model[model_name] = CrossEncoder(model_name, max_length=512)
        logger.info(f"CrossEncoder model loaded: {model_name}")
    return _cross_encoder_model[model_name]


class Reranker:
    """Cross-Encoder based reranker for precision improvement."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model_name = model_name

    def rerank(self, query: str, results: list[dict], top_k: int = 5) -> list[dict]:
        """
        Re-rank results using Cross-Encoder scores.

        Args:
            query: Original search query
            results: List of retrieved documents from vector search
            top_k: Number of top results to return after reranking

        Returns:
            Re-ranked list of documents (up to top_k)
        """
        if not results:
            return results

        model = _get_cross_encoder(self.model_name)
        pairs = [(query, r.get("answer", "")) for r in results]
        scores = model.predict(pairs)

        scored = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
        reranked = [r for r, _ in scored[:top_k]]

        logger.debug(f"Reranked {len(results)} results to {len(reranked)} using {self.model_name}")
        return reranked
