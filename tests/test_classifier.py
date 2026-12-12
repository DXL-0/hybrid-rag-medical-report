"""
Unit tests for disease classifier.

Tests for MultiLabelClassifier and DiseaseClassifier classes.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np

from models.disease_classifier import (
    MultiLabelClassifier,
    DiseaseLabelProcessor,
    compute_class_weights,
)


class TestMultiLabelClassifier:
    """Tests for MultiLabelClassifier."""

    def test_forward_shape(self):
        """Test output shape matches input batch size."""
        classifier = MultiLabelClassifier(
            input_dim=512,
            num_classes=14,
        )

        batch_size = 4
        x = torch.randn(batch_size, 512)
        output = classifier(x)

        assert output.shape == (batch_size, 14)

    def test_predict_binary(self):
        """Test binary prediction output."""
        classifier = MultiLabelClassifier(
            input_dim=512,
            num_classes=14,
            threshold=0.5,
        )

        x = torch.randn(2, 512)
        predictions = classifier.predict(x)

        assert predictions.shape == (2, 14)
        assert torch.all((predictions == 0) | (predictions == 1))

    def test_predict_proba_range(self):
        """Test probability predictions in valid range."""
        classifier = MultiLabelClassifier(
            input_dim=512,
            num_classes=14,
        )

        x = torch.randn(2, 512)
        probs = classifier.predict_proba(x)

        assert torch.all(probs >= 0) and torch.all(probs <= 1)


class TestDiseaseLabelProcessor:
    """Tests for DiseaseLabelProcessor."""

    def test_names_to_vector(self):
        """Test conversion from names to binary vector."""
        names = ["Atelectasis", "Cardiomegaly"]
        vector = DiseaseLabelProcessor.names_to_vector(names)

        assert vector.shape == (14,)
        assert vector[0] == 1.0  # Atelectasis is first
        assert vector[2] == 1.0  # Cardiomegaly is third

    def test_vector_to_names(self):
        """Test conversion from vector to names."""
        vector = np.zeros(14)
        vector[0] = 1.0  # Atelectasis
        vector[2] = 1.0  # Cardiomegaly

        names = DiseaseLabelProcessor.vector_to_names(vector)

        assert "Atelectasis" in names
        assert "Cardiomegaly" in names

    def test_roundtrip(self):
        """Test roundtrip conversion."""
        original_names = ["Pneumonia", "Edema"]
        vector = DiseaseLabelProcessor.names_to_vector(original_names)
        recovered_names = DiseaseLabelProcessor.vector_to_names(vector)

        assert set(original_names) == set(recovered_names)

    def test_get_label_distribution(self):
        """Test label distribution calculation."""
        labels = np.array([
            [1, 0, 1, 0],
            [1, 1, 0, 0],
            [0, 0, 0, 0],
        ])

        # Pad to 14 classes
        labels = np.hstack([labels, np.zeros((3, 10))])

        distribution = DiseaseLabelProcessor.get_label_distribution(labels)

        assert distribution["Atelectasis"] == pytest.approx(2/3, abs=0.01)


class TestComputeClassWeights:
    """Tests for compute_class_weights function."""

    def test_inverse_weighting(self):
        """Test inverse frequency weighting."""
        labels = np.array([
            [1, 0],
            [1, 0],
            [1, 1],
        ])

        weights = compute_class_weights(labels, method="inverse")

        # Class 0 has 3 positives, class 1 has 1 positive
        # Weight for class 1 should be higher
        assert weights[1] > weights[0]

    def test_sqrt_inverse_weighting(self):
        """Test sqrt inverse weighting."""
        labels = np.array([
            [1, 0],
            [1, 0],
            [1, 1],
        ])

        weights = compute_class_weights(labels, method="sqrt_inverse")

        assert weights[1] > weights[0]

    def test_output_shape(self):
        """Test output shape matches input."""
        labels = np.array([[1, 0, 1], [0, 1, 0]])
        weights = compute_class_weights(labels)

        assert len(weights) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
