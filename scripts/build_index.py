#!/usr/bin/env python
"""
Build vector index for Hybrid-RAG Medical Report Generation.

Usage:
    python scripts/build_index.py --data_dir data/mimic_cxr --output_dir indexes/mimic_cxr
"""

import argparse
import os
from pathlib import Path

import torch

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.mimic_cxr import MIMICCXRDataset
from models.visual_encoder import BioMedCLIPVisualEncoder
from retrieval.index_builder import IndexBuilder
from utils.logger import setup_logger
from utils.common import load_config, set_seed

logger = setup_logger("build_index", log_dir="logs")


def parse_args():
    parser = argparse.ArgumentParser(description="Build vector index")
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Data directory containing MIMIC-CXR data",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="indexes/mimic_cxr",
        help="Output directory for indexes",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "valid", "test"],
        help="Data splits to process",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for processing",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers",
    )
    parser.add_argument(
        "--index_type",
        type=str,
        default="IVF-PQ",
        choices=["Flat", "IVF", "IVF-PQ", "HNSW"],
        help="FAISS index type",
    )
    parser.add_argument(
        "--num_clusters",
        type=int,
        default=100,
        help="Number of clusters for IVF index (nlist)",
    )
    parser.add_argument(
        "--nprobe",
        type=int,
        default=10,
        help="Number of clusters to probe during search",
    )
    parser.add_argument(
        "--local_model_path",
        type=str,
        default=None,
        help=(
            "Local path to BioMedCLIP model cache (for offline use). "
            "This should be the HuggingFace cache directory containing the model. "
            "Example: /path/to/huggingface (parent dir of models--microsoft--BiomedCLIP-...)"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Set seed
    set_seed(42)

    # Load config if provided
    config = None
    if args.config:
        config = load_config(args.config)

    # Check data directory
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        return

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize visual encoder
    logger.info("Loading visual encoder...")
    device = args.device if torch.cuda.is_available() else "cpu"

    # Check for local model path
    if args.local_model_path:
        logger.info(f"Using local model from: {args.local_model_path}")
        visual_encoder = BioMedCLIPVisualEncoder(
            device=device,
            freeze=True,
            local_model_path=args.local_model_path,
        )
    else:
        visual_encoder = BioMedCLIPVisualEncoder(device=device, freeze=True)

    # Vector database config
    vector_db_config = {
        "dimension": 512,
        "index_type": args.index_type,
        "metric": "cosine",
        "nlist": args.num_clusters,
        "nprobe": args.nprobe,
        "m": 32,  # PQ subquantizers
        "nbits": 8,  # bits per subquantizer
    }

    # Create index builder
    index_builder = IndexBuilder(
        visual_encoder=visual_encoder,
        output_dir=output_dir,
        vector_db_config=vector_db_config,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    logger.info(f"Index config: type={args.index_type}, nlist={args.num_clusters}, nprobe={args.nprobe}")

    # Build indexes for each split
    for split in args.splits:
        logger.info(f"Processing {split} split...")

        # Check if split data exists
        split_file = data_dir / f"{split}_data.json"
        if not split_file.exists():
            logger.warning(f"Split file not found: {split_file}")
            continue

        # Load dataset with visual encoder's preprocess transform
        dataset = MIMICCXRDataset(
            data_dir=data_dir,
            split=split,
            transform=visual_encoder.preprocess,
        )

        if len(dataset) == 0:
            logger.warning(f"No samples found in {split} split")
            continue

        # Build index
        index_builder.build_from_dataset(
            dataset,
            split_name=split,
            show_progress=True,
        )

    logger.info("Index building complete!")


if __name__ == "__main__":
    main()
