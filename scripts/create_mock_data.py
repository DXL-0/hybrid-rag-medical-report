#!/usr/bin/env python
"""
Create mock data for Hybrid-RAG Medical Report Generation development.

Generates synthetic data for testing the pipeline without MIMIC-CXR access.

Usage:
    python scripts/create_mock_data.py --num_samples 100 --output_dir data/mock
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logger import setup_logger
from utils.common import ensure_dir

logger = setup_logger("create_mock_data", log_dir="logs")


# CheXbert labels
CHEXBERT_LABELS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Airspace Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]


# Sample report templates
REPORT_TEMPLATES = [
    """FINDINGS: The lungs are clear without focal consolidation, pleural effusion, or pneumothorax. The cardiomediastinal silhouette is within normal limits. No acute osseous abnormality.

IMPRESSION: No acute cardiopulmonary abnormality.""",

    """FINDINGS: There is evidence of {finding1} in the {location1}. The cardiomediastinal silhouette is {cardiac_status}. No pleural effusion or pneumothorax identified.

IMPRESSION: 1. {impression1}
2. No acute cardiopulmonary process otherwise identified.""",

    """FINDINGS: The lungs demonstrate {finding1}. {additional_finding} The heart is {cardiac_status}. {pleural_status}.

IMPRESSION: {impression1}. {additional_impression}""",

    """FINDINGS: Comparison is made to prior study. There is {finding1} in the {location1}. {progression}. Cardiomediastinal silhouette is stable.

IMPRESSION: 1. {impression1} {progression_note}
2. Otherwise stable appearance.""",

    """FINDINGS: {finding1} noted. The cardiomediastinal silhouette is {cardiac_status}. The lungs are otherwise clear. No pleural effusion or pneumothorax.

IMPRESSION: {impression1}.""",
]


FINDINGS = [
    "airspace opacity",
    "consolidation",
    "pleural effusion",
    "pulmonary edema",
    "atelectasis",
    "cardiomegaly",
    "pneumothorax",
    "pulmonary nodule",
    "lung mass",
    "interstitial thickening",
]

LOCATIONS = [
    "right lower lobe",
    "left lower lobe",
    "right upper lobe",
    "left upper lobe",
    "right middle lobe",
    "bibasilar regions",
    "left lung base",
    "right lung base",
    "bilateral lungs",
]

CARDIAC_STATUSES = [
    "within normal limits",
    "mildly enlarged",
    "moderately enlarged",
    "at the upper limits of normal",
    "normal in size",
    "stable",
]

PLEURAL_STATUSES = [
    "No pleural effusion or pneumothorax",
    "Small left pleural effusion",
    "Small right pleural effusion",
    "Bilateral pleural effusions",
    "No pneumothorax identified",
]

PROGRESSIONS = [
    "This is improved compared to prior",
    "This is stable compared to prior",
    "This has worsened compared to prior",
    "This is new compared to prior",
]


def generate_sample_report():
    """Generate a random synthetic report."""
    template = random.choice(REPORT_TEMPLATES)

    # Fill in template
    report = template.format(
        finding1=random.choice(FINDINGS),
        location1=random.choice(LOCATIONS),
        cardiac_status=random.choice(CARDIAC_STATUSES),
        pleural_status=random.choice(PLEURAL_STATUSES),
        additional_finding=random.choice(["", "There is also mild vascular congestion.", ""]),
        impression1=f"{random.choice(FINDINGS).capitalize()} identified",
        additional_impression=random.choice(["", "Recommend clinical correlation.", "Follow-up imaging recommended.", ""]),
        progression=random.choice(PROGRESSIONS),
        progression_note=random.choice(["improved", "stable", "worsened", "new"]),
    )

    return report


def generate_labels(report, num_classes=14):
    """Generate disease labels based on report content."""
    labels = [0.0] * num_classes

    # Check for findings in report
    report_lower = report.lower()

    if "consolidation" in report_lower or "opacity" in report_lower:
        labels[2] = 1.0  # Airspace Opacity

    if "cardiomegaly" in report_lower or "enlarged" in report_lower and "heart" in report_lower:
        labels[2] = 1.0  # Cardiomegaly

    if "effusion" in report_lower:
        labels[10] = 1.0  # Pleural Effusion

    if "edema" in report_lower:
        labels[5] = 1.0  # Edema

    if "atelectasis" in report_lower:
        labels[8] = 1.0  # Atelectasis

    if "pneumothorax" in report_lower:
        labels[9] = 1.0  # Pneumothorax

    if "pneumonia" in report_lower:
        labels[7] = 1.0  # Pneumonia

    if "fracture" in report_lower:
        labels[12] = 1.0  # Fracture

    if sum(labels) == 0:
        labels[0] = 1.0  # No Finding

    return labels


def generate_mock_image(output_path, size=(224, 224)):
    """Generate a mock chest X-ray image (grayscale noise)."""
    # Create a grayscale image with some structure
    img_array = np.random.randint(50, 200, size=(size[1], size[0]), dtype=np.uint8)

    # Add some circular gradient to simulate chest
    center_x, center_y = size[0] // 2, size[1] // 2
    y, x = np.ogrid[:size[1], :size[0]]
    mask = (x - center_x) ** 2 + (y - center_y) ** 2 <= (min(size) // 2) ** 2

    img_array[mask] = np.clip(img_array[mask] + 30, 0, 255)

    # Add some random abnormalities (brighter spots)
    for _ in range(random.randint(0, 3)):
        cx = random.randint(50, size[0] - 50)
        cy = random.randint(50, size[1] - 50)
        r = random.randint(5, 20)
        y, x = np.ogrid[:size[1], :size[0]]
        spot_mask = (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
        img_array[spot_mask] = np.clip(img_array[spot_mask] + 50, 0, 255)

    img = Image.fromarray(img_array, mode='L').convert('RGB')
    img.save(output_path)


def create_mock_dataset(
    output_dir: str,
    num_samples: int = 100,
    splits: dict = None,
    image_size: tuple = (224, 224),
):
    """
    Create mock dataset for development.

    Args:
        output_dir: Output directory
        num_samples: Total number of samples
        splits: Dictionary of split ratios
        image_size: Image size
    """
    if splits is None:
        splits = {"train": 0.7, "valid": 0.15, "test": 0.15}

    output_dir = ensure_dir(output_dir)
    images_dir = ensure_dir(output_dir / "images")

    # Generate all samples
    all_samples = []

    for i in range(num_samples):
        dicom_id = f"mock_{i:05d}"
        subject_id = f"p{random.randint(10000, 99999)}"
        study_id = f"s{random.randint(10000000, 99999999)}"

        # Generate report
        report = generate_sample_report()

        # Generate labels
        labels = generate_labels(report)

        # Generate image
        image_path = images_dir / f"{dicom_id}.jpg"
        generate_mock_image(image_path, image_size)

        sample = {
            "dicom_id": dicom_id,
            "subject_id": subject_id,
            "study_id": study_id,
            "image_path": str(image_path.relative_to(output_dir)),
            "report": report,
            "findings": report.split("IMPRESSION:")[0].replace("FINDINGS:", "").strip() if "FINDINGS:" in report else "",
            "impression": report.split("IMPRESSION:")[-1].strip() if "IMPRESSION:" in report else report,
            "labels": labels,
        }

        all_samples.append(sample)

        if (i + 1) % 100 == 0:
            logger.info(f"Generated {i + 1}/{num_samples} samples")

    # Split data
    random.shuffle(all_samples)

    train_end = int(len(all_samples) * splits["train"])
    valid_end = train_end + int(len(all_samples) * splits["valid"])

    split_data = {
        "train": all_samples[:train_end],
        "valid": all_samples[train_end:valid_end],
        "test": all_samples[valid_end:],
    }

    # Save split files
    for split_name, data in split_data.items():
        output_file = output_dir / f"{split_name}_data.json"
        with open(output_file, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved {len(data)} samples to {output_file}")

    # Save metadata
    metadata = {
        "num_samples": num_samples,
        "splits": {k: len(v) for k, v in split_data.items()},
        "labels": CHEXBERT_LABELS,
        "image_size": image_size,
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Mock dataset created in {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Create mock data")
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/mock",
        help="Output directory",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Image size",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    create_mock_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        image_size=(args.image_size, args.image_size),
    )


if __name__ == "__main__":
    main()
