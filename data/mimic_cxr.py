"""
MIMIC-CXR Dataset Loader for Hybrid-RAG Medical Report Generation.

Handles loading and processing of the MIMIC-CXR dataset including:
- Image loading from DICOM or JPG files
- Report text processing
- CheXbert label extraction
- Train/valid/test split management
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

from constants import CHEXBERT_LABELS
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MIMICCXRSample:
    """Single sample from MIMIC-CXR dataset."""

    dicom_id: str
    subject_id: str
    study_id: str
    image_path: str
    report: str
    findings: str
    impression: str
    labels: np.ndarray  # 14-dim CheXbert labels
    split: str  # train, valid, test
    metadata: Dict[str, Any] = None


class MIMICCXRDataset(Dataset):
    """
    MIMIC-CXR Dataset for medical report generation.

    Args:
        data_dir: Root directory of MIMIC-CXR dataset
        split: Dataset split (train, valid, test)
        transform: Image transforms
        max_samples: Maximum number of samples (-1 for all)
        include_metadata: Whether to include additional metadata
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        split: str = "train",
        transform=None,
        max_samples: int = -1,
        include_metadata: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.max_samples = max_samples
        self.include_metadata = include_metadata

        self.samples: List[MIMICCXRSample] = []
        self._load_data()

        logger.info(
            f"Loaded {len(self.samples)} samples for {split} split"
        )

    def _load_data(self):
        """Load dataset from preprocessed files."""
        # Look for preprocessed data files
        data_file = self.data_dir / f"{self.split}_data.json"

        if data_file.exists():
            self._load_from_json(data_file)
        else:
            # Try loading from raw MIMIC-CXR structure
            self._load_from_raw()

    def _load_from_json(self, data_file: Path):
        """Load from preprocessed JSON file."""
        with open(data_file, "r") as f:
            data = json.load(f)

        for item in data:
            sample = MIMICCXRSample(
                dicom_id=item["dicom_id"],
                subject_id=item["subject_id"],
                study_id=item["study_id"],
                image_path=item["image_path"],
                report=item["report"],
                findings=item.get("findings", ""),
                impression=item.get("impression", ""),
                labels=np.array(item.get("labels", [0] * 14)),
                split=self.split,
                metadata=item.get("metadata") if self.include_metadata else None,
            )
            self.samples.append(sample)

    def _load_from_raw(self):
        """Load from raw MIMIC-CXR directory structure."""
        # Check for reports file
        reports_file = self.data_dir / "mimic_cxr_reports.csv"
        splits_file = self.data_dir / "mimic_cxr_split.csv"
        labels_file = self.data_dir / "chexbert_labels.csv"

        if not all(f.exists() for f in [reports_file, splits_file]):
            logger.warning(
                f"Required data files not found in {self.data_dir}. "
                "Please run preprocessing first or provide mock data."
            )
            return

        # Load data (simplified - actual implementation would parse CSVs)
        import pandas as pd

        try:
            # Load splits
            splits_df = pd.read_csv(splits_file)
            splits_df = splits_df[splits_df["split"] == self.split]

            # Load reports
            reports_df = pd.read_csv(reports_file)

            # Load labels
            labels_df = pd.read_csv(labels_file)

            # Merge data
            merged = splits_df.merge(reports_df, on="study_id", how="left")
            merged = merged.merge(labels_df, on="dicom_id", how="left")

            for _, row in tqdm(merged.iterrows(), total=len(merged)):
                # Construct image path
                subject_id = str(row["subject_id"])
                study_id = str(row["study_id"])
                dicom_id = row["dicom_id"]

                # MIMIC-CXR path structure: files/p10/pXXXXXXXX/sXXXXXXXX/
                patient_folder = f"p{subject_id[:2]}"
                image_path = (
                    self.data_dir / "files" / patient_folder /
                    f"p{subject_id}" / f"s{study_id}" / f"{dicom_id}.jpg"
                )

                # Extract labels
                labels = np.array([
                    row.get(label, 0) for label in CHEXBERT_LABELS
                ])

                sample = MIMICCXRSample(
                    dicom_id=dicom_id,
                    subject_id=subject_id,
                    study_id=study_id,
                    image_path=str(image_path),
                    report=row.get("report", ""),
                    findings=row.get("findings", ""),
                    impression=row.get("impression", ""),
                    labels=labels,
                    split=self.split,
                )
                self.samples.append(sample)

        except Exception as e:
            logger.error(f"Error loading raw data: {e}")

        if self.max_samples > 0:
            self.samples = self.samples[:self.max_samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]

        # Load image
        image = self._load_image(sample.image_path)
        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "report": sample.report,
            "findings": sample.findings,
            "impression": sample.impression,
            "labels": torch.from_numpy(sample.labels).float(),
            "dicom_id": sample.dicom_id,
            "subject_id": sample.subject_id,
            "study_id": sample.study_id,
        }

    def _load_image(self, image_path: str):
        """Load image from file."""
        try:
            from PIL import Image
            # Join with data_dir if image_path is relative
            if not os.path.isabs(image_path):
                full_path = self.data_dir / image_path
            else:
                full_path = Path(image_path)
            return Image.open(full_path).convert("RGB")
        except FileNotFoundError:
            # Return blank image if file not found
            logger.warning(f"Image not found: {full_path}")
            return Image.new("RGB", (224, 224), (0, 0, 0))

    def get_sample_by_id(self, dicom_id: str) -> Optional[MIMICCXRSample]:
        """Get sample by DICOM ID."""
        for sample in self.samples:
            if sample.dicom_id == dicom_id:
                return sample
        return None


class MIMICCXRDataModule:
    """
    Data module for managing MIMIC-CXR dataset splits.

    Provides unified interface for train/valid/test dataloaders.

    Args:
        data_dir: Root directory of MIMIC-CXR dataset
        batch_size: Batch size for dataloaders
        num_workers: Number of data loading workers
        image_size: Target image size
        max_samples: Maximum samples per split (-1 for all)
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        batch_size: int = 8,
        num_workers: int = 4,
        image_size: int = 224,
        max_samples: Dict[str, int] = None,
    ):
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.max_samples = max_samples or {"train": -1, "valid": -1, "test": -1}

        self._setup_transforms()
        self._setup_datasets()

    def _setup_transforms(self):
        """Setup image transforms."""
        from torchvision import transforms

        self.train_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.val_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _setup_datasets(self):
        """Setup train/valid/test datasets."""
        self.train_dataset = MIMICCXRDataset(
            self.data_dir,
            split="train",
            transform=self.train_transform,
            max_samples=self.max_samples["train"],
        )

        self.valid_dataset = MIMICCXRDataset(
            self.data_dir,
            split="valid",
            transform=self.val_transform,
            max_samples=self.max_samples["valid"],
        )

        self.test_dataset = MIMICCXRDataset(
            self.data_dir,
            split="test",
            transform=self.val_transform,
            max_samples=self.max_samples["test"],
        )

    def train_dataloader(self) -> DataLoader:
        """Get training dataloader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Get validation dataloader."""
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        """Get test dataloader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
