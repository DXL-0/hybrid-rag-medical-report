"""
Data preprocessing utilities for Hybrid-RAG Medical Report Generation.

Handles image and text preprocessing:
- Image normalization and augmentation
- Report text cleaning and tokenization
- Dataset splitting and serialization
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from tqdm import tqdm

from utils.logger import get_logger

logger = get_logger(__name__)


class ImagePreprocessor:
    """
    Image preprocessor for medical images.

    Args:
        target_size: Target image size (height, width)
        normalize: Whether to normalize pixel values
        augment: Whether to apply augmentation
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        augment: bool = False,
    ):
        self.target_size = target_size
        self.normalize = normalize
        self.augment = augment

    def __call__(self, image: Image.Image) -> np.ndarray:
        """
        Process single image.

        Args:
            image: PIL Image

        Returns:
            Preprocessed image as numpy array
        """
        # Convert to RGB if needed
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Resize
        image = image.resize(self.target_size, Image.BILINEAR)

        # Convert to numpy
        img_array = np.array(image, dtype=np.float32)

        # Normalize
        if self.normalize:
            img_array = img_array / 255.0
            # ImageNet normalization
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_array = (img_array - mean) / std

        # Transpose to CHW format
        img_array = img_array.transpose(2, 0, 1)

        return img_array

    def process_dicom(self, dicom_path: Union[str, Path]) -> np.ndarray:
        """
        Process DICOM file.

        Args:
            dicom_path: Path to DICOM file

        Returns:
            Preprocessed image as numpy array
        """
        try:
            import pydicom

            ds = pydicom.dcmread(str(dicom_path))
            pixel_array = ds.pixel_array

            # Normalize to 0-255
            pixel_array = ((pixel_array - pixel_array.min()) /
                          (pixel_array.max() - pixel_array.min() + 1e-8) * 255)
            pixel_array = pixel_array.astype(np.uint8)

            # Convert to RGB
            if len(pixel_array.shape) == 2:
                pixel_array = np.stack([pixel_array] * 3, axis=-1)

            image = Image.fromarray(pixel_array)
            return self(image)

        except Exception as e:
            logger.error(f"Error processing DICOM {dicom_path}: {e}")
            # Return blank image
            return np.zeros((3, *self.target_size), dtype=np.float32)


class ReportPreprocessor:
    """
    Report text preprocessor for medical reports.

    Args:
        lowercase: Whether to convert to lowercase
        remove_numbers: Whether to remove numbers
        remove_punctuation: Whether to remove punctuation
        max_length: Maximum sequence length
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_numbers: bool = False,
        remove_punctuation: bool = False,
        max_length: int = 512,
    ):
        self.lowercase = lowercase
        self.remove_numbers = remove_numbers
        self.remove_punctuation = remove_punctuation
        self.max_length = max_length

        # Common medical abbreviations to normalize
        self.abbreviations = {
            "pt": "patient",
            "y/o": "year old",
            "yo": "year old",
            "hx": "history",
            "dx": "diagnosis",
            "tx": "treatment",
            "sx": "symptoms",
            "rx": "prescription",
            "c/o": "complaining of",
            "w/": "with",
            "w/o": "without",
            "r/o": "rule out",
        }

    def __call__(self, text: str) -> str:
        """
        Process report text.

        Args:
            text: Raw report text

        Returns:
            Preprocessed text
        """
        # Basic cleaning
        text = self._clean_text(text)

        # Normalize abbreviations
        text = self._normalize_abbreviations(text)

        # Truncate if needed
        if len(text.split()) > self.max_length:
            text = " ".join(text.split()[:self.max_length])

        return text

    def _clean_text(self, text: str) -> str:
        """Basic text cleaning."""
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text)

        # Remove numbers if specified
        if self.remove_numbers:
            text = re.sub(r"\d+", "", text)

        # Remove punctuation if specified
        if self.remove_punctuation:
            text = re.sub(r"[^\w\s]", "", text)

        # Lowercase if specified
        if self.lowercase:
            text = text.lower()

        return text.strip()

    def _normalize_abbreviations(self, text: str) -> str:
        """Normalize common medical abbreviations."""
        for abbr, full in self.abbreviations.items():
            # Case-insensitive replacement with word boundaries
            pattern = r"\b" + re.escape(abbr) + r"\b"
            text = re.sub(pattern, full, text, flags=re.IGNORECASE)
        return text

    def extract_sections(self, report: str) -> Dict[str, str]:
        """
        Extract structured sections from report.

        Args:
            report: Full report text

        Returns:
            Dictionary with extracted sections
        """
        sections = {
            "findings": "",
            "impression": "",
            "indication": "",
            "comparison": "",
            "technique": "",
        }

        # Common section headers
        patterns = {
            "findings": r"(?:findings?|observation)[s]?\s*:(.*?)(?=\n\s*\n|\n\s*(?:impression|conclusion|$))",
            "impression": r"(?:impression|conclusion|summary)[s]?\s*:(.*?)(?=\n\s*\n|\n\s*(?:findings|$))",
            "indication": r"(?:indication|history|clinical)[s]?\s*:(.*?)(?=\n\s*\n|\n\s*(?:findings|technique|$))",
            "comparison": r"(?:comparison)[s]?\s*:(.*?)(?=\n\s*\n|\n\s*(?:findings|impression|$))",
            "technique": r"(?:technique)[s]?\s*:(.*?)(?=\n\s*\n|\n\s*(?:findings|impression|$))",
        }

        for section, pattern in patterns.items():
            match = re.search(pattern, report, re.IGNORECASE | re.DOTALL)
            if match:
                sections[section] = match.group(1).strip()

        return sections


def preprocess_dataset(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    splits: List[str] = ["train", "valid", "test"],
    image_size: int = 224,
):
    """
    Preprocess entire dataset and save to output directory.

    Args:
        data_dir: Input data directory
        output_dir: Output directory for preprocessed data
        splits: Dataset splits to process
        image_size: Target image size
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_processor = ImagePreprocessor(target_size=(image_size, image_size))
    report_processor = ReportPreprocessor()

    for split in splits:
        logger.info(f"Processing {split} split...")

        split_file = data_dir / f"{split}_data.json"
        if not split_file.exists():
            logger.warning(f"Split file not found: {split_file}")
            continue

        with open(split_file, "r") as f:
            data = json.load(f)

        processed_data = []
        for item in tqdm(data, desc=f"Processing {split}"):
            processed_item = {
                **item,
                "report_processed": report_processor(item.get("report", "")),
            }

            # Process image if path exists
            image_path = item.get("image_path", "")
            if image_path and Path(image_path).exists():
                try:
                    image = Image.open(image_path).convert("RGB")
                    processed_item["image_shape"] = image.size
                except Exception as e:
                    logger.warning(f"Failed to load image {image_path}: {e}")

            processed_data.append(processed_item)

        # Save processed data
        output_file = output_dir / f"{split}_processed.json"
        with open(output_file, "w") as f:
            json.dump(processed_data, f, indent=2)

        logger.info(f"Saved {len(processed_data)} samples to {output_file}")


def create_data_splits(
    data_file: Union[str, Path],
    output_dir: Union[str, Path],
    train_ratio: float = 0.7,
    valid_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
):
    """
    Create train/valid/test splits from a single data file.

    Args:
        data_file: Input JSON file with all samples
        output_dir: Output directory for split files
        train_ratio: Ratio for training set
        valid_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        seed: Random seed
    """
    np.random.seed(seed)

    data_file = Path(data_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(data_file, "r") as f:
        data = json.load(f)

    indices = np.random.permutation(len(data))
    train_end = int(len(data) * train_ratio)
    valid_end = train_end + int(len(data) * valid_ratio)

    splits = {
        "train": [data[i] for i in indices[:train_end]],
        "valid": [data[i] for i in indices[train_end:valid_end]],
        "test": [data[i] for i in indices[valid_end:]],
    }

    for split_name, split_data in splits.items():
        output_file = output_dir / f"{split_name}_data.json"
        with open(output_file, "w") as f:
            json.dump(split_data, f, indent=2)
        logger.info(f"Created {split_name} split with {len(split_data)} samples")
