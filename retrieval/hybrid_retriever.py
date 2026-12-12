"""
Hybrid Retriever for Hybrid-RAG Medical Report Generation.

Implements visual-semantic hybrid retrieval combining:
- Visual similarity using BioMedCLIP features
- Semantic filtering using disease labels
- Reranking for improved relevance
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from retrieval.vector_db import FAISSVectorDB
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievalResult:
    """Single retrieval result."""

    id: str
    score: float
    report: str
    labels: np.ndarray
    image_path: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "score": float(self.score),
            "report": self.report,
            "labels": self.labels.tolist() if isinstance(self.labels, np.ndarray) else self.labels,
            "image_path": self.image_path,
            "metadata": self.metadata,
        }


class HybridRetriever:
    """
    Hybrid retriever combining visual and semantic retrieval.

    Args:
        vector_db: Vector database for visual retrieval
        visual_weight: Weight for visual similarity scores
        semantic_weight: Weight for semantic matching scores
        top_k: Number of candidates to retrieve
        rerank: Whether to apply reranking
        rerank_top_k: Number of results after reranking
        label_similarity_threshold: Threshold for label matching
    """

    def __init__(
        self,
        vector_db: FAISSVectorDB,
        visual_weight: float = 0.6,
        semantic_weight: float = 0.4,
        top_k: int = 10,
        rerank: bool = True,
        rerank_top_k: int = 5,
        label_similarity_threshold: float = 0.5,
    ):
        self.vector_db = vector_db
        self.visual_weight = visual_weight
        self.semantic_weight = semantic_weight
        self.top_k = top_k
        self.rerank = rerank
        self.rerank_top_k = rerank_top_k
        self.label_similarity_threshold = label_similarity_threshold

    def retrieve(
        self,
        query_vector: np.ndarray,
        query_labels: Optional[np.ndarray] = None,
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Retrieve similar cases using hybrid retrieval.

        Args:
            query_vector: Visual query vector
            query_labels: Optional disease labels for semantic filtering
            top_k: Override default top_k

        Returns:
            List of retrieval results
        """
        top_k = top_k or self.top_k

        # Step 1: Visual retrieval
        visual_results = self._visual_retrieve(query_vector, top_k)

        # Step 2: Semantic reranking if labels provided
        if query_labels is not None:
            visual_results = self._semantic_rerank(
                visual_results, query_labels
            )

        # Step 3: Final reranking
        if self.rerank:
            visual_results = self._final_rerank(
                visual_results, query_vector, query_labels
            )

        return visual_results[:self.rerank_top_k]

    def _visual_retrieve(
        self,
        query_vector: np.ndarray,
        top_k: int,
    ) -> List[RetrievalResult]:
        """
        Perform visual similarity retrieval.

        Args:
            query_vector: Visual query vector
            top_k: Number of results

        Returns:
            List of retrieval results
        """
        ids, distances, metadatas = self.vector_db.search(query_vector, k=top_k)

        results = []
        for i, (id_, distance, metadata) in enumerate(zip(ids, distances, metadatas)):
            if id_ is None:
                continue

            result = RetrievalResult(
                id=id_,
                score=float(distance),
                report=metadata.get("report", ""),
                labels=np.array(metadata.get("labels", [])),
                image_path=metadata.get("image_path", ""),
                metadata=metadata,
            )
            results.append(result)

        return results

    def _semantic_rerank(
        self,
        results: List[RetrievalResult],
        query_labels: np.ndarray,
    ) -> List[RetrievalResult]:
        """
        Rerank results based on label similarity.

        Args:
            results: Visual retrieval results
            query_labels: Query disease labels

        Returns:
            Reranked results
        """
        for result in results:
            if result.labels is not None and len(result.labels) > 0:
                # Compute label similarity (Jaccard or Dice)
                similarity = self._compute_label_similarity(
                    query_labels, result.labels
                )
                # Combine scores
                result.score = (
                    self.visual_weight * result.score +
                    self.semantic_weight * similarity
                )

        # Sort by combined score
        results.sort(key=lambda x: x.score, reverse=True)
        return results

    def _compute_label_similarity(
        self,
        labels1: np.ndarray,
        labels2: np.ndarray,
        method: str = "jaccard",
    ) -> float:
        """
        Compute similarity between label vectors.

        Args:
            labels1: First label vector
            labels2: Second label vector
            method: Similarity method ('jaccard', 'dice', 'cosine')

        Returns:
            Similarity score
        """
        if isinstance(labels1, torch.Tensor):
            labels1 = labels1.cpu().numpy()
        if isinstance(labels2, torch.Tensor):
            labels2 = labels2.cpu().numpy()

        labels1 = labels1.flatten()
        labels2 = labels2.flatten()

        if method == "jaccard":
            intersection = np.logical_and(labels1, labels2).sum()
            union = np.logical_or(labels1, labels2).sum()
            return intersection / (union + 1e-8)

        elif method == "dice":
            intersection = np.logical_and(labels1, labels2).sum()
            return 2 * intersection / (labels1.sum() + labels2.sum() + 1e-8)

        elif method == "cosine":
            norm1 = np.linalg.norm(labels1)
            norm2 = np.linalg.norm(labels2)
            if norm1 == 0 or norm2 == 0:
                return 0.0
            return np.dot(labels1, labels2) / (norm1 * norm2)

        else:
            raise ValueError(f"Unknown similarity method: {method}")

    def _final_rerank(
        self,
        results: List[RetrievalResult],
        query_vector: np.ndarray,
        query_labels: Optional[np.ndarray],
    ) -> List[RetrievalResult]:
        """
        Apply final reranking step.

        Args:
            results: Current results
            query_vector: Query vector
            query_labels: Query labels

        Returns:
            Reranked results
        """
        # Compute diversity score to avoid redundant results
        for i, result in enumerate(results):
            diversity_score = 0.0

            # Penalize similarity to already selected results
            for j in range(i):
                if results[j].labels is not None and result.labels is not None:
                    overlap = self._compute_label_similarity(
                        results[j].labels, result.labels
                    )
                    diversity_score -= 0.1 * overlap

            result.score += diversity_score

        results.sort(key=lambda x: x.score, reverse=True)
        return results

    def retrieve_batch(
        self,
        query_vectors: np.ndarray,
        query_labels: Optional[np.ndarray] = None,
        top_k: Optional[int] = None,
    ) -> List[List[RetrievalResult]]:
        """
        Batch retrieval for multiple queries.

        Args:
            query_vectors: Array of query vectors (N, D)
            query_labels: Optional array of query labels (N, num_classes)
            top_k: Override default top_k

        Returns:
            List of retrieval result lists
        """
        results = []

        for i in range(len(query_vectors)):
            labels = query_labels[i] if query_labels is not None else None
            result = self.retrieve(query_vectors[i], labels, top_k)
            results.append(result)

        return results

    def get_similar_reports(
        self,
        query_vector: np.ndarray,
        query_labels: Optional[np.ndarray] = None,
        n_reports: int = 5,
    ) -> List[str]:
        """
        Get similar reports for query.

        Args:
            query_vector: Visual query vector
            query_labels: Optional disease labels
            n_reports: Number of reports to return

        Returns:
            List of report texts
        """
        results = self.retrieve(
            query_vector, query_labels, top_k=n_reports * 2
        )
        return [r.report for r in results[:n_reports]]

    def get_diverse_examples(
        self,
        query_vector: np.ndarray,
        query_labels: Optional[np.ndarray] = None,
        n_examples: int = 5,
        diversity_threshold: float = 0.7,
    ) -> List[RetrievalResult]:
        """
        Get diverse examples for in-context learning.

        Args:
            query_vector: Visual query vector
            query_labels: Optional disease labels
            n_examples: Number of examples to return
            diversity_threshold: Minimum diversity threshold

        Returns:
            List of diverse retrieval results
        """
        # Retrieve more candidates than needed
        candidates = self.retrieve(
            query_vector, query_labels, top_k=n_examples * 3
        )

        # Select diverse subset
        selected = []

        for candidate in candidates:
            if len(selected) >= n_examples:
                break

            # Check diversity with already selected
            is_diverse = True
            for s in selected:
                if s.labels is not None and candidate.labels is not None:
                    similarity = self._compute_label_similarity(
                        s.labels, candidate.labels
                    )
                    if similarity > diversity_threshold:
                        is_diverse = False
                        break

            if is_diverse:
                selected.append(candidate)

        return selected


class RetrievalCache:
    """
    Cache for retrieval results to avoid redundant computations.
    """

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache: Dict[str, List[RetrievalResult]] = {}

    def get(self, query_id: str) -> Optional[List[RetrievalResult]]:
        """Get cached results."""
        return self.cache.get(query_id)

    def put(self, query_id: str, results: List[RetrievalResult]):
        """Cache results."""
        if len(self.cache) >= self.max_size:
            # Remove oldest entry
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]

        self.cache[query_id] = results

    def clear(self):
        """Clear cache."""
        self.cache.clear()


def create_retriever(
    vector_db_path: str,
    visual_weight: float = 0.6,
    semantic_weight: float = 0.4,
    top_k: int = 10,
    **kwargs,
) -> HybridRetriever:
    """
    Factory function to create hybrid retriever.

    Args:
        vector_db_path: Path to vector database
        visual_weight: Weight for visual similarity
        semantic_weight: Weight for semantic matching
        top_k: Number of candidates to retrieve

    Returns:
        HybridRetriever instance
    """
    vector_db = FAISSVectorDB(dimension=kwargs.get("dimension", 512))
    vector_db.load(vector_db_path)

    return HybridRetriever(
        vector_db=vector_db,
        visual_weight=visual_weight,
        semantic_weight=semantic_weight,
        top_k=top_k,
        rerank=kwargs.get("rerank", True),
        rerank_top_k=kwargs.get("rerank_top_k", 5),
    )
