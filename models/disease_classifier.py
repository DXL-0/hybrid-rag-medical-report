"""
Disease Classifier for Hybrid-RAG Medical Report Generation.

Multi-label classifier for predicting CheXbert disease labels
from visual features.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from constants import CHEXBERT_LABELS
from utils.logger import get_logger

logger = get_logger(__name__)


class MultiLabelClassifier(nn.Module):
    """
    Multi-label classification head for disease prediction.

    Args:
        input_dim: Input feature dimension
        num_classes: Number of output classes
        hidden_dim: Hidden layer dimension
        dropout: Dropout probability
        threshold: Threshold for binary prediction
    """

    def __init__(
        self,
        input_dim: int = 512,
        num_classes: int = 14,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        threshold: float = 0.5,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.threshold = threshold

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features (B, D)

        Returns:
            Logits tensor (B, num_classes)
        """
        return self.classifier(x)

    def predict(
        self,
        x: torch.Tensor,
        threshold: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Get binary predictions.

        Args:
            x: Input features (B, D)
            threshold: Classification threshold

        Returns:
            Binary predictions (B, num_classes)
        """
        threshold = threshold or self.threshold
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        return (probs > threshold).float()

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions.

        Args:
            x: Input features (B, D)

        Returns:
            Probability tensor (B, num_classes)
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)


class DiseaseClassifier(nn.Module):
    """
    Disease classifier combining visual encoder and classification head.

    Args:
        visual_encoder: Visual feature encoder
        input_dim: Visual feature dimension
        num_classes: Number of disease classes
        hidden_dim: Hidden layer dimension
        dropout: Dropout probability
        freeze_encoder: Whether to freeze visual encoder
        pretrained_path: Path to pretrained classifier weights
    """

    def __init__(
        self,
        visual_encoder: nn.Module = None,
        input_dim: int = 512,
        num_classes: int = 14,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        freeze_encoder: bool = True,
        pretrained_path: Optional[str] = None,
    ):
        super().__init__()
        self.visual_encoder = visual_encoder
        self.freeze_encoder = freeze_encoder

        # Freeze encoder if specified
        if self.visual_encoder and freeze_encoder:
            for param in self.visual_encoder.parameters():
                param.requires_grad = False

        # Classification head
        self.classifier = MultiLabelClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        # Load pretrained weights if provided
        if pretrained_path:
            self.load_weights(pretrained_path)

        self.num_classes = num_classes
        self.class_names = CHEXBERT_LABELS

    def forward(
        self,
        images: torch.Tensor,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass through encoder and classifier.

        Args:
            images: Input images (B, C, H, W)
            return_features: Whether to return intermediate features

        Returns:
            Logits tensor (B, num_classes) or tuple with features
        """
        # Extract visual features
        if self.visual_encoder:
            features = self.visual_encoder(images)
        else:
            # Assume images are already features
            features = images

        # Classify
        logits = self.classifier(features)

        if return_features:
            return logits, features
        return logits

    def predict_diseases(
        self,
        images: torch.Tensor,
        threshold: float = 0.5,
        return_names: bool = True,
    ) -> Union[List[List[str]], torch.Tensor]:
        """
        Predict disease labels for images.

        Args:
            images: Input images (B, C, H, W)
            threshold: Classification threshold
            return_names: Whether to return disease names

        Returns:
            List of disease names or binary predictions
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(images)
            probs = torch.sigmoid(logits)
            predictions = (probs > threshold).cpu().numpy()

        if return_names:
            results = []
            for pred in predictions:
                diseases = [
                    self.class_names[i]
                    for i, p in enumerate(pred)
                    if p == 1
                ]
                results.append(diseases)
            return results

        return torch.from_numpy(predictions)

    def get_attention_weights(
        self,
        images: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Get attention weights for interpretability.

        Args:
            images: Input images

        Returns:
            Dictionary of attention weights
        """
        # Placeholder for attention visualization
        self.eval()
        with torch.no_grad():
            logits = self.forward(images)
            probs = torch.sigmoid(logits)

        return {
            "probabilities": probs,
            "predictions": (probs > 0.5).float(),
        }

    def load_weights(self, path: str):
        """Load classifier weights from checkpoint."""
        try:
            state_dict = torch.load(path, map_location="cpu")
            if "classifier" in state_dict:
                self.classifier.load_state_dict(state_dict["classifier"])
            else:
                self.classifier.load_state_dict(state_dict)
            logger.info(f"Loaded classifier weights from {path}")
        except Exception as e:
            logger.error(f"Failed to load weights: {e}")

    def save_weights(self, path: str):
        """Save classifier weights to checkpoint."""
        torch.save(self.classifier.state_dict(), path)
        logger.info(f"Saved classifier weights to {path}")


class DiseaseLabelProcessor:
    """
    Utility class for processing disease labels.

    Handles conversion between different label formats:
    - Binary vectors
    - Label names
    - Multi-hot encoding
    """

    LABELS = CHEXBERT_LABELS
    NUM_CLASSES = len(CHEXBERT_LABELS)

    @classmethod
    def names_to_vector(cls, names: List[str]) -> np.ndarray:
        """
        Convert disease names to binary vector.

        Args:
            names: List of disease names

        Returns:
            Binary vector of shape (num_classes,)
        """
        vector = np.zeros(cls.NUM_CLASSES, dtype=np.float32)
        for name in names:
            if name in cls.LABELS:
                idx = cls.LABELS.index(name)
                vector[idx] = 1.0
        return vector

    @classmethod
    def vector_to_names(cls, vector: np.ndarray, threshold: float = 0.5) -> List[str]:
        """
        Convert binary vector to disease names.

        Args:
            vector: Binary or probability vector
            threshold: Threshold for probability vectors

        Returns:
            List of disease names
        """
        if isinstance(vector, torch.Tensor):
            vector = vector.cpu().numpy()

        names = []
        for i, v in enumerate(vector):
            if v > threshold:
                names.append(cls.LABELS[i])
        return names

    @classmethod
    def get_label_distribution(cls, labels: np.ndarray) -> Dict[str, float]:
        """
        Get distribution of labels in dataset.

        Args:
            labels: Array of shape (N, num_classes)

        Returns:
            Dictionary of label frequencies
        """
        if len(labels.shape) == 1:
            labels = labels.reshape(1, -1)

        distribution = {}
        for i, name in enumerate(cls.LABELS):
            distribution[name] = labels[:, i].mean()

        return distribution


def compute_class_weights(
    labels: np.ndarray,
    method: str = "inverse",
) -> torch.Tensor:
    """
    Compute class weights for imbalanced data.

    Args:
        labels: Label array of shape (N, num_classes)
        method: Weighting method ('inverse', 'sqrt_inverse', 'effective')

    Returns:
        Class weights tensor
    """
    if len(labels.shape) == 1:
        labels = labels.reshape(-1, 1)

    num_samples = labels.shape[0]
    num_pos = labels.sum(axis=0)
    num_neg = num_samples - num_pos

    if method == "inverse":
        weights = num_samples / (num_pos + 1e-6)
    elif method == "sqrt_inverse":
        weights = np.sqrt(num_samples / (num_pos + 1e-6))
    elif method == "effective":
        beta = 0.999
        weights = (1 - beta) / (1 - beta ** num_pos)
    else:
        weights = np.ones(labels.shape[1])

    return torch.from_numpy(weights.astype(np.float32))
