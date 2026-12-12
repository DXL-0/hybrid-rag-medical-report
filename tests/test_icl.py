"""
Unit tests for ICL module.

Tests for in-context learning example selection.
"""

import pytest
import numpy as np

from rag.icl_module import (
    ICLModule,
    AdaptiveICL,
    ExampleFormatter,
    create_icl_module,
)
from retrieval.hybrid_retriever import RetrievalResult


@pytest.fixture
def sample_results():
    """Create sample retrieval results for testing."""
    results = []
    for i in range(5):
        result = RetrievalResult(
            id=f"sample_{i}",
            score=0.9 - i * 0.1,
            report=f"Sample report {i} with some findings.",
            image_path=f"/path/to/image_{i}.jpg",
            labels=np.array([1 if j == i % 3 else 0 for j in range(14)]),
        )
        results.append(result)
    return results


class TestICLModule:
    """Tests for ICLModule."""

    def test_select_examples_basic(self, sample_results):
        """Test basic example selection."""
        icl = ICLModule(max_examples=3)

        selected = icl.select_examples(sample_results)

        assert len(selected) <= 3

    def test_min_examples(self, sample_results):
        """Test minimum examples constraint."""
        icl = ICLModule(max_examples=5, min_examples=2)

        # Even with low relevance threshold
        selected = icl.select_examples(sample_results)

        assert len(selected) >= 2

    def test_relevance_filtering(self, sample_results):
        """Test filtering by relevance threshold."""
        icl = ICLModule(
            max_examples=5,
            relevance_threshold=0.85,
        )

        selected = icl.select_examples(sample_results)

        # Only results with score >= 0.85 should be selected
        for s in selected:
            assert s.score >= 0.85


class TestAdaptiveICL:
    """Tests for AdaptiveICL."""

    def test_adaptive_selection(self, sample_results):
        """Test adaptive example selection."""
        icl = AdaptiveICL(
            max_examples=5,
            max_context_tokens=4096,
        )

        query_labels = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        selected = icl.select_examples_adaptive(
            sample_results,
            query_labels=query_labels,
        )

        assert len(selected) >= icl.min_examples

    def test_complexity_estimation(self, sample_results):
        """Test query complexity estimation."""
        icl = AdaptiveICL()

        # High complexity: 4+ positive labels
        high_labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        assert icl._estimate_complexity(high_labels, sample_results) == "high"

        # Medium complexity: 2-3 positive labels
        med_labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        assert icl._estimate_complexity(med_labels, sample_results) == "medium"

        # Low complexity: 0-1 positive labels
        low_labels = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        assert icl._estimate_complexity(low_labels, sample_results) == "low"

    def test_fallback_strategy(self, sample_results):
        """Test fallback selection strategy."""
        icl = AdaptiveICL()

        selected, strategy = icl.select_with_fallback(
            sample_results,
            query_labels=np.zeros(14),
        )

        assert strategy in ["adaptive", "fallback"]
        assert len(selected) >= icl.min_examples


class TestExampleFormatter:
    """Tests for ExampleFormatter."""

    def test_format_for_generation(self, sample_results):
        """Test formatting for generation."""
        formatted = ExampleFormatter.format_for_generation(
            sample_results[:3],
            include_labels=True,
        )

        assert len(formatted) == 3
        assert "report" in formatted[0]
        assert "labels" in formatted[0]

    def test_format_without_labels(self, sample_results):
        """Test formatting without labels."""
        formatted = ExampleFormatter.format_for_generation(
            sample_results[:3],
            include_labels=False,
        )

        assert "labels" not in formatted[0]

    def test_max_report_length(self, sample_results):
        """Test report truncation."""
        long_result = RetrievalResult(
            id="long",
            score=0.9,
            report="x" * 1000,
            image_path="/path.jpg",
            labels=None,
        )

        formatted = ExampleFormatter.format_for_generation(
            [long_result],
            max_report_length=100,
        )

        assert len(formatted[0]["report"]) <= 100


class TestCreateICLModule:
    """Tests for factory function."""

    def test_create_basic(self):
        """Test creating basic ICL module."""
        icl = create_icl_module(adaptive=False)

        assert isinstance(icl, ICLModule)
        assert not isinstance(icl, AdaptiveICL)

    def test_create_adaptive(self):
        """Test creating adaptive ICL module."""
        icl = create_icl_module(adaptive=True)

        assert isinstance(icl, AdaptiveICL)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
