"""
Index Builder for Hybrid-RAG Medical Report Generation.

Handles building and updating vector indexes for the retrieval system.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from tqdm import tqdm

from data.mimic_cxr import MIMICCXRDataset
from models.visual_encoder import BioMedCLIPVisualEncoder
from retrieval.vector_db import FAISSVectorDB
from utils.logger import get_logger

logger = get_logger(__name__)


class IndexBuilder:
    """
    Builder for creating vector indexes from medical image datasets.

    Args:
        visual_encoder: Visual feature encoder
        output_dir: Directory to save indexes
        vector_db_config: Configuration for vector database
        batch_size: Batch size for processing
        num_workers: Number of data loading workers
    """

    def __init__(
        self,
        visual_encoder: BioMedCLIPVisualEncoder,
        output_dir: Union[str, Path],
        vector_db_config: Optional[Dict] = None,
        batch_size: int = 32,
        num_workers: int = 4,
    ):
        self.visual_encoder = visual_encoder
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers

        # Default vector database config
        self.vector_db_config = vector_db_config or {
            "dimension": 512,
            "index_type": "IVF-PQ",
            "metric": "cosine",
            "nlist": 100,
            "nprobe": 10,
            "m": 32,
            "nbits": 8,
        }

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def build_from_dataset(
        self,
        dataset: MIMICCXRDataset,
        split_name: str = "train",
        show_progress: bool = True,
    ):
        """
        Build index from dataset.

        Args:
            dataset: MIMIC-CXR dataset
            split_name: Name of the split
            show_progress: Whether to show progress bar
        """
        logger.info(f"Building index from {split_name} split with {len(dataset)} samples")

        # Initialize vector database
        vector_db = FAISSVectorDB(**self.vector_db_config)

        # Process in batches
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

        iterator = tqdm(dataloader, desc="Building index") if show_progress else dataloader

        for batch in iterator:
            images = batch["image"].to(self.visual_encoder.device)

            # Extract features
            with torch.no_grad():
                features = self.visual_encoder(images, normalize=True)
            
            # FAISS add
            batch_vectors = features.cpu().numpy()
            batch_ids = []
            batch_metadata = []

            for i in range(len(batch["dicom_id"])):
                dicom_id = batch["dicom_id"][i]
                batch_ids.append(dicom_id)

                metadata = {
                    "dicom_id": dicom_id,
                    "subject_id": batch["subject_id"][i],
                    "study_id": batch["study_id"][i],
                    "report": batch["report"][i] if isinstance(batch["report"][i], str) else "",
                    "findings": batch["findings"][i] if "findings" in batch else "",
                    "impression": batch["impression"][i] if "impression" in batch else "",
                    "labels": batch["labels"][i].cpu().numpy().tolist(),
                    "image_path": str(batch.get("image_path", [""] * len(batch["dicom_id"]))[i]),
                }
                batch_metadata.append(metadata)

            # Add incremental batch to database
            vector_db.add(batch_vectors, batch_ids, batch_metadata)

        # Save index
        index_path = self.output_dir / split_name
        vector_db.save(str(index_path))

        logger.info(f"Saved index to {index_path}")

        return vector_db

    def build_from_files(
        self,
        data_file: Union[str, Path],
        image_dir: Union[str, Path],
        split_name: str = "train",
        show_progress: bool = True,
    ):
        """
        Build index from data file.

        Args:
            data_file: JSON file containing sample information
            image_dir: Directory containing images
            split_name: Name of the split
            show_progress: Whether to show progress bar
        """
        data_file = Path(data_file)
        image_dir = Path(image_dir)

        with open(data_file, "r") as f:
            data = json.load(f)

        logger.info(f"Building index from {data_file} with {len(data)} samples")

        # Initialize vector database
        vector_db = FAISSVectorDB(**self.vector_db_config)

        iterator = tqdm(data, desc="Building index") if show_progress else data

        batch_vectors = []
        batch_ids = []
        batch_metadata = []

        for item in iterator:
            # Load image
            image_path = image_dir / item.get("image_path", "")
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue

            try:
                from PIL import Image
                image = Image.open(image_path).convert("RGB")

                # Extract features
                features = self.visual_encoder.encode_image(image, normalize=True)
                batch_vectors.append(features.cpu().numpy())

                # Store metadata
                batch_ids.append(item["dicom_id"])
                batch_metadata.append({
                    "dicom_id": item["dicom_id"],
                    "report": item.get("report", ""),
                    "findings": item.get("findings", ""),
                    "impression": item.get("impression", ""),
                    "labels": item.get("labels", []),
                    "image_path": str(image_path),
                })
                
                # Stream into FAISS in chunks of batch_size
                if len(batch_vectors) >= self.batch_size:
                    vector_db.add(np.stack(batch_vectors), batch_ids, batch_metadata)
                    batch_vectors = []
                    batch_ids = []
                    batch_metadata = []

            except Exception as e:
                logger.warning(f"Error processing {image_path}: {e}")
                continue

        # Add remaining to database
        if batch_vectors:
            vector_db.add(np.stack(batch_vectors), batch_ids, batch_metadata)

        # Save index
        index_path = self.output_dir / split_name
        vector_db.save(str(index_path))

        logger.info(f"Saved index with {vector_db.index.ntotal} vectors to {index_path}")

        return vector_db

    def update_index(
        self,
        vector_db: FAISSVectorDB,
        new_samples: List[Dict],
        image_dir: Union[str, Path],
    ):
        """
        Update existing index with new samples.

        Args:
            vector_db: Existing vector database
            new_samples: List of new sample dictionaries
            image_dir: Directory containing images
        """
        image_dir = Path(image_dir)

        batch_vectors = []
        batch_ids = []
        batch_metadata = []
        added_count = 0

        for item in tqdm(new_samples, desc="Updating index"):
            image_path = image_dir / item.get("image_path", "")
            if not image_path.exists():
                continue

            try:
                from PIL import Image
                image = Image.open(image_path).convert("RGB")

                features = self.visual_encoder.encode_image(image, normalize=True)
                batch_vectors.append(features.cpu().numpy())

                batch_ids.append(item["dicom_id"])
                batch_metadata.append({
                    "dicom_id": item["dicom_id"],
                    "report": item.get("report", ""),
                    "labels": item.get("labels", []),
                    "image_path": str(image_path),
                })

                if len(batch_vectors) >= self.batch_size:
                    vector_db.add(np.stack(batch_vectors), batch_ids, batch_metadata)
                    added_count += len(batch_ids)
                    batch_vectors = []
                    batch_ids = []
                    batch_metadata = []

            except Exception as e:
                logger.warning(f"Error processing {image_path}: {e}")

        if batch_vectors:
            vector_db.add(np.stack(batch_vectors), batch_ids, batch_metadata)
            added_count += len(batch_ids)
            
        logger.info(f"Added {added_count} new vectors to index")

        return vector_db

    def merge_indexes(
        self,
        index_paths: List[Union[str, Path]],
        output_name: str = "merged",
    ):
        """
        Merge multiple indexes into one.

        Args:
            index_paths: List of index directory paths
            output_name: Name for merged index
        """
        merged_db = FAISSVectorDB(**self.vector_db_config)

        for path in tqdm(index_paths, desc="Merging indexes"):
            path = Path(path)

            # Load index
            db = FAISSVectorDB(**self.vector_db_config)
            db.load(str(path))

            # Reconstruct vectors and add to merged
            for idx in range(db.ntotal):
                vector = db.index.reconstruct(idx)
                id_ = db.id_map.get(idx)
                metadata = db.metadata_map.get(id_, {})

                if id_:
                    merged_db.add(
                        vector.reshape(1, -1),
                        [id_],
                        [metadata]
                    )

        # Save merged index
        output_path = self.output_dir / output_name
        merged_db.save(str(output_path))

        logger.info(f"Saved merged index with {merged_db.ntotal} vectors to {output_path}")

        return merged_db


def build_all_indexes(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    splits: List[str] = ["train", "valid", "test"],
    visual_encoder_config: Optional[Dict] = None,
    batch_size: int = 32,
):
    """
    Build indexes for all data splits.

    Args:
        data_dir: Data directory
        output_dir: Output directory for indexes
        splits: List of splits to process
        visual_encoder_config: Visual encoder configuration
        batch_size: Batch size for processing
    """
    from data.mimic_cxr import MIMICCXRDataModule

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    # Initialize visual encoder
    encoder_config = visual_encoder_config or {}
    visual_encoder = BioMedCLIPVisualEncoder(**encoder_config)

    # Create index builder
    builder = IndexBuilder(
        visual_encoder=visual_encoder,
        output_dir=output_dir,
        batch_size=batch_size,
    )

    # Build indexes for each split
    for split in splits:
        logger.info(f"Building index for {split} split...")

        dataset = MIMICCXRDataset(
            data_dir=data_dir,
            split=split,
        )

        builder.build_from_dataset(dataset, split_name=split)

    logger.info("Finished building all indexes")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build vector indexes")
    parser.add_argument("--data_dir", type=str, required=True, help="Data directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--splits", type=str, nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    build_all_indexes(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        splits=args.splits,
        batch_size=args.batch_size,
    )
