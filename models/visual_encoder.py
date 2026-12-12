"""
Visual Encoder for Hybrid-RAG Medical Report Generation.

Provides BioMedCLIP-based visual feature extraction for medical images.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from utils.common import temporary_env_vars
from utils.logger import get_logger

logger = get_logger(__name__)


class BioMedCLIPVisualEncoder(nn.Module):
    """
    BioMedCLIP Visual Encoder for medical image feature extraction.

    Uses the pretrained BiomedCLIP-PubMedBERT model optimized for
    biomedical images and text.

    Args:
        model_name: HuggingFace model identifier or local path
        device: Device to load model on
        freeze: Whether to freeze model weights
        use_cache: Whether to cache model locally
        local_model_path: Local path to pretrained model (for offline use)
    """

    def __init__(
        self,
        model_name: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        device: str = "cuda",
        freeze: bool = True,
        use_cache: bool = True,
        local_model_path: Optional[str] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.device = device
        self.freeze = freeze
        self.local_model_path = local_model_path

        self.model = None
        self.tokenizer = None
        self.preprocess = None
        self._load_model()

    def _load_model(self):
        """Load BioMedCLIP model from OpenCLIP."""
        try:
            import open_clip
            from open_clip.factory import _MODEL_CONFIGS
            import os
            import json

            # Check if using local model path
            if self.local_model_path:
                from pathlib import Path
                local_path = Path(self.local_model_path)

                if not local_path.exists():
                    raise FileNotFoundError(f"Local model path not found: {local_path}")

                # Check for direct model directory format (from official GitHub release)
                # Files: open_clip_config.json, open_clip_pytorch_model.bin, tokenizer files
                config_path = local_path / "open_clip_config.json"
                checkpoint_path = local_path / "open_clip_pytorch_model.bin"

                if config_path.exists() and checkpoint_path.exists():
                    # Load from direct model directory (official GitHub release format)
                    logger.info(f"Loading BioMedCLIP from local directory: {local_path}")

                    # Read config to get model architecture
                    with open(config_path, "r") as f:
                        config = json.load(f)

                    model_cfg = config.get("model_cfg", config)
                    preprocess_cfg = config.get("preprocess_cfg", {})

                    # CRITICAL: Modify hf_model_name to point to local directory
                    # This prevents open_clip from trying to download from HuggingFace
                    if "text_cfg" in model_cfg and "hf_model_name" in model_cfg["text_cfg"]:
                        original_hf_name = model_cfg["text_cfg"]["hf_model_name"]
                        # Point to local directory which contains tokenizer files
                        model_cfg["text_cfg"]["hf_model_name"] = str(local_path)
                        logger.info(f"Redirected hf_model_name from {original_hf_name} to {local_path}")

                        # Create config.json for BERT if missing (required by transformers library)
                        bert_config_path = local_path / "config.json"
                        if not bert_config_path.exists():
                            # BERT base uncased config for PubMedBERT
                            bert_config = {
                                "architectures": ["BertModel"],
                                "attention_probs_dropout_prob": 0.1,
                                "hidden_act": "gelu",
                                "hidden_dropout_prob": 0.1,
                                "hidden_size": 768,
                                "initializer_range": 0.02,
                                "intermediate_size": 3072,
                                "layer_norm_eps": 1e-12,
                                "max_position_embeddings": 512,
                                "model_type": "bert",
                                "num_attention_heads": 12,
                                "num_hidden_layers": 12,
                                "pad_token_id": 0,
                                "type_vocab_size": 2,
                                "vocab_size": 30522
                            }
                            with open(bert_config_path, "w") as f:
                                json.dump(bert_config, f, indent=2)
                            logger.info(f"Created BERT config.json at {bert_config_path}")

                    # Register model config to open_clip
                    # This is the key step - register config so create_model_and_transforms can use it
                    model_name = "biomedclip_local"
                    _MODEL_CONFIGS[model_name] = model_cfg
                    logger.info(f"Registered model config for: {model_name}")

                    # Prepare kwargs for image preprocessing
                    kwargs = {}
                    if preprocess_cfg:
                        for k, v in preprocess_cfg.items():
                            kwargs[f"image_{k}"] = v

                    # Use context manager to temporarily set offline mode for transformers
                    with temporary_env_vars(TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1"):
                        # Create model and transforms using registered config
                        model, _, preprocess_val = open_clip.create_model_and_transforms(
                            model_name=model_name,
                            pretrained=str(checkpoint_path),
                            **kwargs
                        )
                        logger.info("Created model and loaded weights successfully")

                        # Load tokenizer - BioMedCLIP uses BERT tokenizer
                        try:
                            from transformers import BertTokenizer
                            tokenizer = BertTokenizer.from_pretrained(str(local_path))
                            logger.info("Loaded BERT tokenizer from local path")
                        except Exception as e:
                            logger.warning(f"Could not load BERT tokenizer: {e}")
                            # Fallback: create a simple tokenizer using HF tokenizer config
                            try:
                                tokenizer = open_clip.get_tokenizer(model_name)
                            except Exception as e2:
                                logger.warning(f"Could not load tokenizer via open_clip: {e2}")
                                # Last resort: use HF AutoTokenizer
                                from transformers import AutoTokenizer
                                tokenizer = AutoTokenizer.from_pretrained(str(local_path))
                                logger.info("Loaded tokenizer via AutoTokenizer")

                        logger.info(f"Successfully loaded BioMedCLIP from local directory: {local_path}")

                else:
                    # Try HuggingFace cache format
                    model, preprocess_val, tokenizer = self._load_from_hf_cache(local_path, open_clip)

            else:
                # Load model using open_clip from HuggingFace
                model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
                    self.model_name
                )
                tokenizer = open_clip.get_tokenizer(
                    self.model_name
                )

                logger.info(f"Loaded BioMedCLIP model from {self.model_name}")

            self.model = model.to(self.device)
            self.tokenizer = tokenizer
            self.preprocess = preprocess_val

            # Freeze weights if specified
            if self.freeze:
                for param in self.model.parameters():
                    param.requires_grad = False
                self.model.eval()

        except Exception as e:
            logger.error(f"Failed to load BioMedCLIP: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise

    def _load_from_hf_cache(self, local_path, open_clip):
        """Load model from HuggingFace cache format."""
        import os

        # Determine HF cache directory
        if "snapshots" in str(local_path):
            cache_dir = local_path
            while cache_dir.name != "models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224":
                cache_dir = cache_dir.parent
                if cache_dir.parent == cache_dir:
                    break
            hf_cache = cache_dir.parent
        else:
            hf_cache = local_path.parent if local_path.name.startswith("models--") else local_path

        # Use context manager to temporarily set HF cache environment variables
        with temporary_env_vars(
            HF_HOME=str(hf_cache),
            HF_HUB_CACHE=str(hf_cache),
            HF_HUB_OFFLINE="1"
        ):
            model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
                self.model_name
            )
            tokenizer = open_clip.get_tokenizer(self.model_name)
            logger.info(f"Loaded BioMedCLIP from HuggingFace cache: {local_path}")
            return model, preprocess_val, tokenizer

    @property
    def feature_dim(self) -> int:
        """Return feature dimension (512 for BioMedCLIP)."""
        return 512

    def forward(
        self,
        images: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Extract visual features from images.

        Args:
            images: Input images tensor (B, C, H, W)
            normalize: Whether to L2-normalize features

        Returns:
            Image features tensor (B, D)
        """
        if self.freeze:
            with torch.no_grad():
                features = self.model.encode_image(images)
        else:
            features = self.model.encode_image(images)

        if normalize:
            features = F.normalize(features, dim=-1)

        return features

    def encode_image(
        self,
        image: Union[Image.Image, np.ndarray, torch.Tensor],
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Encode a single image to feature vector.

        Args:
            image: Input image (PIL Image, numpy array, or tensor)
            normalize: Whether to L2-normalize features

        Returns:
            Image feature tensor (D,)
        """
        # Convert to PIL Image if needed
        if isinstance(image, torch.Tensor):
            if image.dim() == 4:
                image = image.squeeze(0)

            # Simple normalizer back step to prevent completely destroying tensor pipeline
            # Note: This still converts to PIL to use open_clip transform.
            # A more optimal way would be implementing a pure torchvision transform,
            # but open_clip transforms are complex. We will still avoid unnecessary copies where possible.
            img_np = image.permute(1, 2, 0).cpu().numpy()
            if img_np.max() <= 1.0:
                img_np = (img_np * 255).astype(np.uint8)
            image = Image.fromarray(img_np)
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # Preprocess
        if self.preprocess:
            image = self.preprocess(image)

        # Add batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)

        image = image.to(self.device)

        # Extract features
        features = self.forward(image, normalize=normalize)

        return features.squeeze(0)

    def encode_batch(
        self,
        images: List[Union[Image.Image, np.ndarray]],
        batch_size: int = 32,
        normalize: bool = True,
        show_progress: bool = False,
    ) -> torch.Tensor:
        """
        Encode a batch of images.

        Args:
            images: List of input images
            batch_size: Batch size for processing
            normalize: Whether to L2-normalize features
            show_progress: Whether to show progress bar

        Returns:
            Image features tensor (N, D)
        """
        from tqdm import tqdm

        all_features = []

        iterator = range(0, len(images), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Encoding images")

        for i in iterator:
            batch = images[i:i + batch_size]
            batch_tensors = []

            for img in batch:
                if self.preprocess:
                    if isinstance(img, np.ndarray):
                        img = Image.fromarray(img)
                    img = self.preprocess(img)
                batch_tensors.append(img)

            batch_tensor = torch.stack(batch_tensors).to(self.device)
            features = self.forward(batch_tensor, normalize=normalize)
            all_features.append(features.cpu())

        return torch.cat(all_features, dim=0)

    def get_attention_maps(
        self,
        image: torch.Tensor,
        layer: int = -1,
    ) -> torch.Tensor:
        """
        Extract attention maps for visualization.

        Args:
            image: Input image tensor (B, C, H, W)
            layer: Which layer to extract attention from

        Returns:
            Attention map tensor
        """
        raise NotImplementedError("Attention map extraction is not natively supported by this BioMedCLIP encoder wrapping yet.")


class VisualEncoder(nn.Module):
    """
    Generic Visual Encoder wrapper supporting multiple backbones.

    Args:
        encoder_type: Type of encoder ('biomedclip', 'clip', 'vit')
        pretrained: Whether to use pretrained weights
        freeze: Whether to freeze encoder weights
        device: Device to load model on
        local_model_path: Local path to pretrained model (for offline use)
    """

    SUPPORTED_ENCODERS = {
        "biomedclip": {
            "model_name": "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
            "feature_dim": 512,
        },
        "clip": {
            "model_name": "ViT-B-32",
            "feature_dim": 512,
        },
        "vit": {
            "model_name": "vit_base_patch16_224",
            "feature_dim": 768,
        },
    }

    def __init__(
        self,
        encoder_type: str = "biomedclip",
        pretrained: bool = True,
        freeze: bool = True,
        device: str = "cuda",
        local_model_path: Optional[str] = None,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.pretrained = pretrained
        self.freeze = freeze
        self.device = device
        self.local_model_path = local_model_path

        if encoder_type not in self.SUPPORTED_ENCODERS:
            raise ValueError(f"Unsupported encoder type: {encoder_type}")

        self.config = self.SUPPORTED_ENCODERS[encoder_type]
        self._encoder = None

        self._setup_encoder()

    def _setup_encoder(self):
        """Setup the encoder based on type."""
        if self.encoder_type == "biomedclip":
            self._encoder = BioMedCLIPVisualEncoder(
                model_name=self.config["model_name"],
                device=self.device,
                freeze=self.freeze,
                local_model_path=self.local_model_path,
            )
        else:
            raise NotImplementedError(f"Encoder type {self.encoder_type} not implemented")

    @property
    def feature_dim(self) -> int:
        """Return feature dimension."""
        return self.config["feature_dim"]

    def forward(self, images: torch.Tensor, **kwargs) -> torch.Tensor:
        """Forward pass through encoder."""
        return self._encoder(images, **kwargs)

    def encode_image(self, image, **kwargs) -> torch.Tensor:
        """Encode single image."""
        return self._encoder.encode_image(image, **kwargs)

    def encode_batch(self, images, **kwargs) -> torch.Tensor:
        """Encode batch of images."""
        return self._encoder.encode_batch(images, **kwargs)


def load_visual_encoder(
    encoder_type: str = "biomedclip",
    device: str = "cuda",
    freeze: bool = True,
    local_model_path: Optional[str] = None,
) -> VisualEncoder:
    """
    Factory function to load visual encoder.

    Args:
        encoder_type: Type of encoder to load
        device: Device to load on
        freeze: Whether to freeze weights
        local_model_path: Local path to pretrained model (for offline use)

    Returns:
        VisualEncoder instance
    """
    return VisualEncoder(
        encoder_type=encoder_type,
        device=device,
        freeze=freeze,
        local_model_path=local_model_path,
    )
