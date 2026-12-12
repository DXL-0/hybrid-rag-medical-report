#!/usr/bin/env python
"""
Retrieval Quality Analysis Script for Hybrid-RAG Medical Report Generation.

Analyzes retrieval performance:
- Visual vs Semantic retrieval comparison
- Retrieval accuracy by disease type
- Retrieval diversity metrics
- t-SNE/UMAP visualization of retrieval space

Usage:
    python scripts/analyze_retrieval.py --index_path indexes/mimic_cxr/train --output_dir results/retrieval_analysis/
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.mimic_cxr import MIMICCXRDataset
from models.visual_encoder import BioMedCLIPVisualEncoder
from models.disease_classifier import DiseaseClassifier
from retrieval.vector_db import FAISSVectorDB
from retrieval.hybrid_retriever import HybridRetriever, create_retriever
from utils.logger import setup_logger
from utils.common import load_config, set_seed, get_device, ensure_dir

logger = setup_logger("analyze_retrieval", log_dir="logs")

# CheXbert label names
LABEL_NAMES = [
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


class RetrievalAnalyzer:
    """Analyzes retrieval quality and characteristics."""

    def __init__(
        self,
        visual_encoder: BioMedCLIPVisualEncoder,
        disease_classifier: DiseaseClassifier,
        retriever: HybridRetriever,
        device: str = "cuda",
    ):
        self.visual_encoder = visual_encoder
        self.disease_classifier = disease_classifier
        self.retriever = retriever
        self.device = device

    def analyze_retrieval_accuracy(
        self,
        dataset: MIMICCXRDataset,
        max_samples: int = 500,
        k_values: List[int] = [1, 5, 10, 20],
    ) -> Dict[str, Any]:
        """
        Analyze retrieval accuracy by disease label matching.

        Computes:
        - Label overlap at different K values
        - Per-disease retrieval accuracy
        - Visual vs Semantic retrieval comparison
        """
        logger.info(f"Analyzing retrieval accuracy on {max_samples} samples...")

        results = {
            "visual": defaultdict(lambda: defaultdict(list)),
            "semantic": defaultdict(lambda: defaultdict(list)),
            "hybrid": defaultdict(lambda: defaultdict(list)),
        }

        for i in tqdm(range(min(max_samples, len(dataset))), desc="Analyzing"):
            sample = dataset[i]

            # Extract features
            image = sample["image"].unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self.visual_encoder(image)
                query_labels = sample["labels"].numpy()

            # Retrieve with different methods
            for method in ["visual", "semantic", "hybrid"]:
                for k in k_values:
                    # Get retrieved labels
                    retrieved = self._retrieve_with_method(
                        features.squeeze().cpu().numpy(),
                        query_labels,
                        method=method,
                        k=k,
                    )

                    # Compute label overlap
                    overlap = self._compute_label_overlap(query_labels, retrieved)
                    results[method][k].append(overlap)

        # Aggregate results
        aggregated = {}
        for method in ["visual", "semantic", "hybrid"]:
            aggregated[method] = {}
            for k in k_values:
                overlaps = results[method][k]
                aggregated[method][k] = {
                    "mean": float(np.mean(overlaps)),
                    "std": float(np.std(overlaps)),
                    "median": float(np.median(overlaps)),
                }

        return aggregated

    def _retrieve_with_method(
        self,
        query_vector: np.ndarray,
        query_labels: np.ndarray,
        method: str,
        k: int,
    ) -> List[np.ndarray]:
        """Retrieve using specified method."""
        # This would use the actual retriever
        # Simplified version for analysis
        if method == "visual":
            # Visual-only retrieval
            results = self.retriever.vector_db.search(query_vector, k=k)
        elif method == "semantic":
            # Semantic-only (label-based) retrieval
            results = self.retriever.retrieve_by_labels(query_labels, k=k)
        else:
            # Hybrid retrieval
            results = self.retriever.retrieve(query_vector, query_labels=query_labels, k=k)

        return [r.labels for r in results if r.labels is not None]

    def _compute_label_overlap(
        self,
        query_labels: np.ndarray,
        retrieved_labels: List[np.ndarray],
    ) -> float:
        """Compute average label overlap between query and retrieved."""
        if not retrieved_labels:
            return 0.0

        query_set = set(np.where(query_labels > 0.5)[0])
        if not query_set:
            return 1.0  # No findings case

        overlaps = []
        for ref_labels in retrieved_labels:
            ref_set = set(np.where(np.array(ref_labels) > 0.5)[0])
            if query_set and ref_set:
                jaccard = len(query_set & ref_set) / len(query_set | ref_set)
                overlaps.append(jaccard)

        return np.mean(overlaps) if overlaps else 0.0

    def analyze_retrieval_diversity(
        self,
        dataset: MIMICCXRDataset,
        max_samples: int = 200,
        k: int = 10,
    ) -> Dict[str, Any]:
        """
        Analyze diversity of retrieved cases.

        Measures:
        - Feature diversity (average pairwise distance)
        - Label diversity (unique label combinations)
        - Report text diversity (unique bigrams)
        """
        logger.info(f"Analyzing retrieval diversity on {max_samples} samples...")

        diversity_metrics = []

        for i in tqdm(range(min(max_samples, len(dataset))), desc="Diversity"):
            sample = dataset[i]

            # Extract features
            image = sample["image"].unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self.visual_encoder(image)
                query_labels = sample["labels"].numpy()

            # Retrieve cases
            retrieved = self.retriever.retrieve(
                features.squeeze().cpu().numpy(),
                query_labels=query_labels,
                k=k,
            )

            # Compute diversity metrics
            metrics = {}

            # Feature diversity
            if len(retrieved) > 1:
                feature_vectors = [r.vector for r in retrieved if r.vector is not None]
                if feature_vectors:
                    feature_diversity = self._compute_average_distance(feature_vectors)
                    metrics["feature_diversity"] = feature_diversity

            # Label diversity
            label_sets = [tuple(r.labels.tolist()) for r in retrieved if r.labels is not None]
            unique_labels = len(set(label_sets))
            metrics["label_diversity"] = unique_labels / k if k > 0 else 0

            diversity_metrics.append(metrics)

        # Aggregate
        return {
            "avg_feature_diversity": float(np.mean([m.get("feature_diversity", 0) for m in diversity_metrics])),
            "avg_label_diversity": float(np.mean([m.get("label_diversity", 0) for m in diversity_metrics])),
        }

    def _compute_average_distance(self, vectors: List[np.ndarray]) -> float:
        """Compute average pairwise distance."""
        if len(vectors) < 2:
            return 0.0

        vectors = np.array(vectors)
        n = len(vectors)

        # Compute pairwise distances
        distances = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(vectors[i] - vectors[j])
                distances.append(dist)

        return float(np.mean(distances))

    def analyze_per_disease_retrieval(
        self,
        dataset: MIMICCXRDataset,
        max_samples: int = 500,
        k: int = 10,
    ) -> Dict[str, Dict[str, float]]:
        """
        Analyze retrieval performance for each disease type.

        Returns:
            Dict mapping disease name to retrieval metrics
        """
        logger.info(f"Analyzing per-disease retrieval on {max_samples} samples...")

        per_disease_results = defaultdict(list)

        for i in tqdm(range(min(max_samples, len(dataset))), desc="Per-disease"):
            sample = dataset[i]

            # Extract features
            image = sample["image"].unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self.visual_encoder(image)
                query_labels = sample["labels"].numpy()

            # Retrieve cases
            retrieved = self.retriever.retrieve(
                features.squeeze().cpu().numpy(),
                query_labels=query_labels,
                k=k,
            )

            # Analyze per disease
            for disease_idx, disease_name in enumerate(LABEL_NAMES):
                if query_labels[disease_idx] > 0.5:
                    # Query has this disease
                    overlap = self._compute_label_overlap_for_disease(
                        retrieved, disease_idx
                    )
                    per_disease_results[disease_name].append(overlap)

        # Aggregate per disease
        aggregated = {}
        for disease_name, overlaps in per_disease_results.items():
            if overlaps:
                aggregated[disease_name] = {
                    "mean_overlap": float(np.mean(overlaps)),
                    "std_overlap": float(np.std(overlaps)),
                    "num_samples": len(overlaps),
                }

        return aggregated

    def _compute_label_overlap_for_disease(
        self,
        retrieved: List,
        disease_idx: int,
    ) -> float:
        """Compute label overlap for specific disease."""
        overlaps = []
        for r in retrieved:
            if r.labels is not None:
                overlaps.append(float(r.labels[disease_idx] > 0.5))

        return np.mean(overlaps) if overlaps else 0.0

    def generate_tsne_visualization(
        self,
        dataset: MIMICCXRDataset,
        max_samples: int = 1000,
        output_path: str = None,
    ):
        """
        Generate t-SNE visualization of retrieval space.

        Shows:
        - Query points colored by disease label
        - Retrieved points
        - Connections showing retrieval relationships
        """
        logger.info(f"Generating t-SNE visualization on {max_samples} samples...")

        try:
            from sklearn.manifold import TSNE
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("sklearn or matplotlib not installed, skipping visualization")
            return None

        # Collect features and labels
        all_features = []
        all_labels = []
        all_dominant_labels = []

        for i in tqdm(range(min(max_samples, len(dataset))), desc="Collecting features"):
            sample = dataset[i]

            image = sample["image"].unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self.visual_encoder(image)

            all_features.append(features.squeeze().cpu().numpy())
            all_labels.append(sample["labels"].numpy())

            # Get dominant label
            labels = sample["labels"].numpy()
            positive_indices = np.where(labels > 0.5)[0]
            if len(positive_indices) > 0:
                dominant = positive_indices[0]
            else:
                dominant = 0  # No Finding
            all_dominant_labels.append(dominant)

        # Convert to arrays
        features_array = np.array(all_features)
        labels_array = np.array(all_dominant_labels)

        # Run t-SNE
        logger.info("Running t-SNE...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        features_2d = tsne.fit_transform(features_array)

        # Plot
        fig, ax = plt.subplots(figsize=(12, 10))

        # Color by dominant label
        scatter = ax.scatter(
            features_2d[:, 0],
            features_2d[:, 1],
            c=labels_array,
            cmap="tab20",
            alpha=0.6,
            s=10,
        )

        # Add legend
        legend_elements = []
        for i, label_name in enumerate(LABEL_NAMES[:5]):  # Top 5 labels
            legend_elements.append(
                plt.Line2D([0], [0], marker='o', color='w',
                          markerfacecolor=scatter.cmap(scatter.norm(i)),
                          markersize=10, label=label_name)
            )
        ax.legend(handles=legend_elements, loc='upper right')

        ax.set_title("t-SNE Visualization of Visual Feature Space")
        ax.set_xlabel("t-SNE Dimension 1")
        ax.set_ylabel("t-SNE Dimension 2")

        # Save
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved t-SNE visualization to {output_path}")

        plt.close()

        return features_2d


def create_retrieval_analysis_report(
    accuracy_results: Dict,
    diversity_results: Dict,
    per_disease_results: Dict,
    output_dir: Path,
):
    """Create comprehensive retrieval analysis report."""
    # Markdown report
    md_lines = [
        "# Retrieval Quality Analysis Report\n",
        "## 1. Retrieval Accuracy by Method\n",
        "| Method | K=1 | K=5 | K=10 | K=20 |",
        "|--------|-----|-----|------|------|",
    ]

    for method in ["visual", "semantic", "hybrid"]:
        row = f"| {method.capitalize()} |"
        for k in [1, 5, 10, 20]:
            if k in accuracy_results.get(method, {}):
                mean = accuracy_results[method][k]["mean"]
                row += f" {mean:.4f} |"
            else:
                row += " N/A |"
        md_lines.append(row)

    md_lines.extend([
        "\n## 2. Retrieval Diversity\n",
        f"- **Average Feature Diversity**: {diversity_results.get('avg_feature_diversity', 0):.4f}",
        f"- **Average Label Diversity**: {diversity_results.get('avg_label_diversity', 0):.4f}",
        "",
        "## 3. Per-Disease Retrieval Accuracy\n",
        "| Disease | Mean Overlap | Std | Samples |",
        "|---------|-------------|-----|---------|",
    ])

    for disease_name, metrics in sorted(per_disease_results.items()):
        md_lines.append(
            f"| {disease_name} | {metrics['mean_overlap']:.4f} | "
            f"{metrics['std_overlap']:.4f} | {metrics['num_samples']} |"
        )

    md_content = "\n".join(md_lines)

    report_file = output_dir / "retrieval_analysis_report.md"
    with open(report_file, "w") as f:
        f.write(md_content)

    logger.info(f"Saved retrieval analysis report to {report_file}")

    # JSON for further processing
    all_results = {
        "accuracy": accuracy_results,
        "diversity": diversity_results,
        "per_disease": per_disease_results,
    }

    json_file = output_dir / "retrieval_analysis_results.json"
    with open(json_file, "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"Saved detailed results to {json_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="Retrieval analysis")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--index_path",
        type=str,
        required=True,
        help="Path to vector index",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/retrieval_analysis",
        help="Output directory",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=500,
        help="Maximum samples to analyze",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU device ID",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Set seed
    set_seed(config.device.get("seed", 42))

    # Setup device
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    # Create output directory
    output_dir = ensure_dir(args.output_dir)

    # Load components
    logger.info("Loading visual encoder...")
    visual_encoder = BioMedCLIPVisualEncoder(device=str(device), freeze=True)

    logger.info("Loading disease classifier...")
    disease_classifier = DiseaseClassifier(
        visual_encoder=visual_encoder,
        input_dim=config.model.visual_encoder.feature_dim,
        num_classes=config.model.disease_classifier.num_classes,
    ).to(str(device))

    logger.info("Loading retriever...")
    retriever = create_retriever(
        vector_db_path=args.index_path,
        visual_weight=0.6,
        semantic_weight=0.4,
        top_k=20,
    )

    # Load dataset
    logger.info("Loading test dataset...")
    dataset = MIMICCXRDataset(
        data_dir=config.data.data_dir,
        split="test",
    )

    # Initialize analyzer
    analyzer = RetrievalAnalyzer(
        visual_encoder=visual_encoder,
        disease_classifier=disease_classifier,
        retriever=retriever,
        device=str(device),
    )

    # Run analyses
    accuracy_results = analyzer.analyze_retrieval_accuracy(
        dataset, max_samples=args.max_samples
    )

    diversity_results = analyzer.analyze_retrieval_diversity(
        dataset, max_samples=min(200, args.max_samples)
    )

    per_disease_results = analyzer.analyze_per_disease_retrieval(
        dataset, max_samples=args.max_samples
    )

    # Generate visualization
    analyzer.generate_tsne_visualization(
        dataset,
        max_samples=min(1000, args.max_samples),
        output_path=str(output_dir / "tsne_visualization.png"),
    )

    # Create report
    create_retrieval_analysis_report(
        accuracy_results,
        diversity_results,
        per_disease_results,
        output_dir,
    )

    logger.info("Retrieval analysis complete!")


if __name__ == "__main__":
    main()
