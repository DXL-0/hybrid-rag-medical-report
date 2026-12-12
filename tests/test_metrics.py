"""
Unit tests for evaluation metrics.

Tests BLEU, ROUGE, METEOR, and CIDEr metrics.
"""

import pytest
import numpy as np

from evaluation.metrics import (
    compute_bleu,
    compute_rouge,
    compute_meteor,
    compute_cider,
    compute_all_metrics,
    compute_batch_metrics,
)


class TestBLEU:
    """Tests for BLEU metric."""

    def test_identical_strings(self):
        """Test BLEU score for identical strings."""
        text = "the heart is normal in size"
        scores = compute_bleu(text, text)

        assert scores["bleu1"] == pytest.approx(1.0, abs=0.01)
        assert scores["bleu"] > 0.9

    def test_completely_different(self):
        """Test BLEU score for completely different strings."""
        gen = "the heart is normal"
        ref = "lungs are clear"
        scores = compute_bleu(gen, ref)

        assert scores["bleu1"] < 0.3

    def test_empty_strings(self):
        """Test BLEU score with empty strings."""
        scores = compute_bleu("", "some text")
        assert scores["bleu1"] == 0.0

        scores = compute_bleu("some text", "")
        assert scores["bleu1"] == 0.0

    def test_partial_match(self):
        """Test BLEU score for partial match."""
        gen = "no acute cardiopulmonary abnormality"
        ref = "no acute cardiopulmonary disease"
        scores = compute_bleu(gen, ref)

        assert 0.5 < scores["bleu1"] < 1.0


class TestROUGE:
    """Tests for ROUGE metric."""

    def test_rouge1_identical(self):
        """Test ROUGE-1 for identical strings."""
        text = "cardiomegaly is present"
        scores = compute_rouge(text, text)

        assert scores["rouge1"] == pytest.approx(1.0, abs=0.01)

    def test_rouge_lcs(self):
        """Test ROUGE-L longest common subsequence."""
        gen = "the heart is enlarged"
        ref = "heart is enlarged"
        scores = compute_rouge(gen, ref)

        assert scores["rougeL"] > 0.8

    def test_empty_inputs(self):
        """Test ROUGE with empty inputs."""
        scores = compute_rouge("", "text")
        assert scores["rouge1"] == 0.0


class TestMETEOR:
    """Tests for METEOR metric."""

    def test_perfect_match(self):
        """Test METEOR for perfect match."""
        text = "no findings"
        scores = compute_meteor(text, text)

        assert scores["meteor"] == pytest.approx(1.0, abs=0.01)

    def test_partial_match(self):
        """Test METEOR for partial match."""
        gen = "no acute findings"
        ref = "no acute abnormality"
        scores = compute_meteor(gen, ref)

        assert 0.3 < scores["meteor"] < 1.0

    def test_no_match(self):
        """Test METEOR for no match."""
        scores = compute_meteor("abc", "xyz")
        assert scores["meteor"] == 0.0


class TestCIDEr:
    """Tests for CIDEr metric."""

    def test_single_reference(self):
        """Test CIDEr with single reference."""
        gen = "normal heart size"
        ref = "normal heart size"
        scores = compute_cider(gen, [ref])

        assert scores["cider"] > 0.0

    def test_multiple_references(self):
        """Test CIDEr with multiple references."""
        gen = "heart is normal"
        refs = ["heart is normal", "normal heart", "cardiac silhouette normal"]
        scores = compute_cider(gen, refs)

        assert scores["cider"] >= 0.0

    def test_empty_references(self):
        """Test CIDEr with empty references."""
        scores = compute_cider("text", [])
        assert scores["cider"] == 0.0


class TestComputeAllMetrics:
    """Tests for compute_all_metrics function."""

    def test_returns_all_metrics(self):
        """Test that all metrics are returned."""
        gen = "the heart is normal in size"
        ref = "the heart is normal in size"
        metrics = compute_all_metrics(gen, ref)

        assert "bleu1" in metrics
        assert "rouge1" in metrics
        assert "meteor" in metrics

    def test_batch_metrics(self):
        """Test batch metric computation."""
        generated = ["normal heart", "lungs clear"]
        references = ["normal heart", "lungs are clear"]

        metrics = compute_batch_metrics(generated, references)

        assert "bleu1" in metrics
        assert "bleu1_std" in metrics
        assert metrics["bleu1"] > 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
