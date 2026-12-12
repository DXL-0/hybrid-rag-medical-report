"""
In-Context Learning Module for Hybrid-RAG Medical Report Generation.

Implements adaptive in-context learning for example selection:
- Adaptive example count based on query complexity
- Diversity-aware selection to avoid redundant examples
- Relevance scoring for example ranking
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from constants import CHEXBERT_LABELS
from retrieval.hybrid_retriever import RetrievalResult
from utils.common import labels_to_names
from utils.logger import get_logger

logger = get_logger(__name__)


class ICLModule:
    """
    In-Context Learning module for example selection.

    Args:
        max_examples: Maximum number of examples
        min_examples: Minimum number of examples
        diversity_threshold: Threshold for filtering similar examples
        relevance_threshold: Minimum relevance score for examples
    """

    def __init__(
        self,
        max_examples: int = 5,
        min_examples: int = 1,
        diversity_threshold: float = 0.85,
        relevance_threshold: float = 0.3,
    ):
        self.max_examples = max_examples
        self.min_examples = min_examples
        self.diversity_threshold = diversity_threshold
        self.relevance_threshold = relevance_threshold

    def select_examples(
        self,
        candidates: List[RetrievalResult],
        query_features: Optional[np.ndarray] = None,
        query_labels: Optional[np.ndarray] = None,
        n: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Select examples for in-context learning.

        Args:
            candidates: List of candidate retrieval results
            query_features: Optional query visual features
            query_labels: Optional query disease labels
            n: Number of examples to select

        Returns:
            Selected examples
        """
        n = n or self.max_examples

        if len(candidates) <= self.min_examples:
            return candidates

        # Filter by relevance
        relevant = self._filter_by_relevance(candidates)

        # Ensure minimum examples
        if len(relevant) < self.min_examples:
            relevant = candidates[:self.min_examples]

        # Select diverse subset
        selected = self._select_diverse(relevant, n)

        return selected

    def _filter_by_relevance(
        self,
        candidates: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Filter candidates by relevance threshold."""
        return [
            c for c in candidates
            if c.score >= self.relevance_threshold
        ]

    def _select_diverse(
        self,
        candidates: List[RetrievalResult],
        n: int,
    ) -> List[RetrievalResult]:
        """
        Select diverse subset of candidates.

        Uses greedy selection to maximize diversity.
        """
        if len(candidates) <= n:
            return candidates

        selected = [candidates[0]]  # Start with most relevant

        for candidate in candidates[1:]:
            if len(selected) >= n:
                break

            # Check diversity with selected
            is_diverse = True
            for s in selected:
                diversity = self._compute_diversity(s, candidate)
                if diversity < (1 - self.diversity_threshold):
                    is_diverse = False
                    break

            if is_diverse:
                selected.append(candidate)

        return selected

    def _compute_diversity(
        self,
        example1: RetrievalResult,
        example2: RetrievalResult,
    ) -> float:
        """
        Compute diversity between two examples.

        Returns value in [0, 1] where 1 means most diverse.
        """
        # Use labels for diversity if available
        if example1.labels is not None and example2.labels is not None:
            labels1 = np.array(example1.labels).flatten()
            labels2 = np.array(example2.labels).flatten()

            # Jaccard distance
            intersection = np.logical_and(labels1, labels2).sum()
            union = np.logical_or(labels1, labels2).sum()
            similarity = intersection / (union + 1e-8)

            return 1 - similarity

        # Fall back to report similarity
        return self._compute_text_diversity(
            example1.report, example2.report
        )

    def _compute_text_diversity(
        self,
        text1: str,
        text2: str,
    ) -> float:
        """Compute text diversity using simple word overlap."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return 0.5

        intersection = len(words1 & words2)
        union = len(words1 | words2)

        return 1 - (intersection / union)


class AdaptiveICL(ICLModule):
    """
    Adaptive In-Context Learning module.

    Dynamically adjusts example count based on query complexity
    and available context length.

    Args:
        max_examples: Maximum number of examples
        min_examples: Minimum number of examples
        max_context_tokens: Maximum context length in tokens
        diversity_threshold: Threshold for filtering similar examples
        relevance_threshold: Minimum relevance score for examples
    """

    def __init__(
        self,
        max_examples: int = 5,
        min_examples: int = 1,
        max_context_tokens: int = 4096,
        diversity_threshold: float = 0.85,
        relevance_threshold: float = 0.3,
    ):
        super().__init__(
            max_examples=max_examples,
            min_examples=min_examples,
            diversity_threshold=diversity_threshold,
            relevance_threshold=relevance_threshold,
        )
        self.max_context_tokens = max_context_tokens

    def select_examples_adaptive(
        self,
        candidates: List[RetrievalResult],
        query_labels: Optional[np.ndarray] = None,
        reserved_tokens: int = 1024,
        avg_tokens_per_example: int = 300,
    ) -> List[RetrievalResult]:
        """
        Select examples adaptively based on available context.

        Args:
            candidates: List of candidate retrieval results
            query_labels: Optional query disease labels
            reserved_tokens: Tokens reserved for prompt and response
            avg_tokens_per_example: Average tokens per example

        Returns:
            Selected examples
        """
        # Calculate available tokens for examples
        available_tokens = self.max_context_tokens - reserved_tokens
        max_by_tokens = available_tokens // avg_tokens_per_example

        # Estimate query complexity
        complexity = self._estimate_complexity(query_labels, candidates)

        # Adjust example count based on complexity
        if complexity == "high":
            n_examples = min(self.max_examples, max_by_tokens)
        elif complexity == "medium":
            n_examples = min(max(3, self.max_examples - 1), max_by_tokens)
        else:  # low complexity
            n_examples = min(max(2, self.max_examples - 2), max_by_tokens)

        # Ensure minimum
        n_examples = max(n_examples, self.min_examples)

        return self.select_examples(
            candidates,
            query_labels=query_labels,
            n=n_examples,
        )

    def _estimate_complexity(
        self,
        query_labels: Optional[np.ndarray],
        candidates: List[RetrievalResult],
    ) -> str:
        """
        Estimate query complexity.

        Returns 'low', 'medium', or 'high'.
        """
        if query_labels is None:
            return "medium"

        # Count number of positive labels
        if isinstance(query_labels, np.ndarray):
            n_positive = query_labels.sum()
        else:
            n_positive = sum(query_labels)

        # Estimate complexity from number of conditions
        if n_positive >= 4:
            return "high"
        elif n_positive >= 2:
            return "medium"
        else:
            return "low"

    def select_with_fallback(
        self,
        candidates: List[RetrievalResult],
        query_labels: Optional[np.ndarray] = None,
    ) -> Tuple[List[RetrievalResult], str]:
        """
        Select examples with fallback strategy.

        Args:
            candidates: List of candidate retrieval results
            query_labels: Optional query disease labels

        Returns:
            Tuple of (selected examples, selection strategy)
        """
        if not candidates:
            return [], "none"

        # Try adaptive selection
        try:
            selected = self.select_examples_adaptive(
                candidates, query_labels
            )
            return selected, "adaptive"
        except Exception as e:
            logger.warning(f"Adaptive selection failed: {e}")

        # Fallback to basic selection
        return candidates[:self.min_examples], "fallback"


class ExampleFormatter:
    """
    Format examples for prompt construction.
    """

    @staticmethod
    def format_for_generation(
        examples: List[RetrievalResult],
        include_labels: bool = True,
        include_score: bool = False,
        max_report_length: int = 500,
    ) -> List[Dict[str, Any]]:
        """
        Format examples for prompt generation.

        Args:
            examples: List of retrieval results
            include_labels: Whether to include labels
            include_score: Whether to include scores
            max_report_length: Maximum report length

        Returns:
            List of formatted example dictionaries
        """
        formatted = []

        for ex in examples:
            item = {
                "report": ex.report[:max_report_length] if len(ex.report) > max_report_length else ex.report,
                "image_path": ex.image_path,
            }

            if include_labels and ex.labels is not None:
                item["labels"] = labels_to_names(ex.labels, LABEL_NAMES)

            if include_score:
                item["score"] = ex.score

            formatted.append(item)

        return formatted

    @staticmethod
    def format_for_comparison(
        examples: List[RetrievalResult],
        current_labels: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        Format examples highlighting differences from current case.

        Args:
            examples: List of retrieval results
            current_labels: Current query labels

        Returns:
            List of formatted examples with differences
        """
        formatted = []

        for ex in examples:
            item = {
                "report": ex.report,
                "labels": ex.labels.tolist() if isinstance(ex.labels, np.ndarray) else ex.labels,
            }

            # Compute label differences
            if ex.labels is not None:
                current = np.array(current_labels).flatten()
                ref = np.array(ex.labels).flatten()

                added = current & ~ref
                removed = ref & ~current

                item["added_conditions"] = labels_to_names(added, LABEL_NAMES)
                item["removed_conditions"] = labels_to_names(removed, LABEL_NAMES)

            formatted.append(item)

        return formatted


# Alias for compatibility
LABEL_NAMES = CHEXBERT_LABELS


def create_icl_module(
    max_examples: int = 5,
    adaptive: bool = True,
    **kwargs,
) -> Union[ICLModule, AdaptiveICL]:
    """
    Factory function to create ICL module.

    Args:
        max_examples: Maximum examples
        adaptive: Whether to use adaptive selection
        **kwargs: Additional arguments

    Returns:
        ICL module instance
    """
    if adaptive:
        return AdaptiveICL(max_examples=max_examples, **kwargs)
    return ICLModule(max_examples=max_examples, **kwargs)
