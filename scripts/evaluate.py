#!/usr/bin/env python
"""
Evaluation script for Hybrid-RAG Medical Report Generation.

Usage:
    python scripts/evaluate.py --predictions results/predictions.json --output_dir evaluation_results/
"""

import argparse
import json
from pathlib import Path

import numpy as np

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.radgraph_f1 import RadGraphEvaluator
from evaluation.radcliq import RadCliQ, compute_radcliq
from evaluation.metrics import compute_all_metrics, compute_batch_metrics
from utils.logger import setup_logger
from utils.common import ensure_dir

logger = setup_logger("evaluate", log_dir="logs")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate predictions")
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="Path to predictions JSON file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation_results",
        help="Output directory for evaluation results",
    )
    parser.add_argument(
        "--use_radgraph",
        action="store_true",
        help="Whether to use RadGraph model",
    )
    return parser.parse_args()


def evaluate_reports(predictions_file, output_dir, use_radgraph=False):
    """
    Evaluate generated reports.

    Args:
        predictions_file: Path to predictions JSON
        output_dir: Output directory
        use_radgraph: Whether to use RadGraph model
    """
    # Load predictions
    with open(predictions_file, "r") as f:
        predictions = json.load(f)

    logger.info(f"Loaded {len(predictions)} predictions")

    # Extract generated and reference reports
    generated = [p["generated_report"] for p in predictions]
    references = [p["reference_report"] for p in predictions]

    # Compute standard metrics
    logger.info("Computing BLEU, ROUGE, METEOR...")
    standard_metrics = compute_batch_metrics(generated, references)

    # Compute RadGraph F1
    logger.info("Computing RadGraph F1...")
    radgraph_evaluator = RadGraphEvaluator(use_radgraph=use_radgraph)
    radgraph_metrics = radgraph_evaluator.evaluate_batch(generated, references)

    # Compute RadCliQ
    logger.info("Computing RadCliQ...")
    radcliq_evaluator = RadCliQ(use_radgraph=use_radgraph)

    # Get labels if available
    generated_labels = None
    reference_labels = None
    if "predicted_labels" in predictions[0]:
        generated_labels = [p["predicted_labels"] for p in predictions]
    if "ground_truth_labels" in predictions[0]:
        reference_labels = [p["ground_truth_labels"] for p in predictions]

    radcliq_metrics = radcliq_evaluator.compute_batch(
        generated, references,
        generated_labels, reference_labels,
    )

    # Combine all metrics
    all_metrics = {
        **standard_metrics,
        **radgraph_metrics,
        **radcliq_metrics,
    }

    # Print summary
    logger.info("\n" + "=" * 50)
    logger.info("Evaluation Results")
    logger.info("=" * 50)

    for metric_name in ["bleu4", "rougeL", "meteor", "f1_exact", "radcliq"]:
        if metric_name in all_metrics:
            logger.info(f"{metric_name}: {all_metrics[metric_name]:.4f}")

    # Compute label accuracy if available
    if generated_labels and reference_labels:
        label_accuracy = compute_label_accuracy(predictions)
        all_metrics["label_accuracy"] = label_accuracy
        logger.info(f"label_accuracy: {label_accuracy:.4f}")

    # Save results
    output_dir = ensure_dir(output_dir)

    results_file = output_dir / "evaluation_results.json"
    with open(results_file, "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info(f"\nSaved results to {results_file}")

    # Save detailed per-sample results
    detailed_results = []
    for i, pred in enumerate(predictions):
        sample_result = {
            "dicom_id": pred["dicom_id"],
            "generated_report": pred["generated_report"],
            "reference_report": pred["reference_report"],
        }

        # Add individual metrics
        sample_metrics = compute_all_metrics(
            pred["generated_report"],
            pred["reference_report"],
        )
        sample_result.update(sample_metrics)

        detailed_results.append(sample_result)

    detailed_file = output_dir / "detailed_results.json"
    with open(detailed_file, "w") as f:
        json.dump(detailed_results, f, indent=2)
    logger.info(f"Saved detailed results to {detailed_file}")

    return all_metrics


def compute_label_accuracy(predictions):
    """Compute label prediction accuracy."""
    correct = 0
    total = 0

    for pred in predictions:
        if "predicted_labels" not in pred or "ground_truth_labels" not in pred:
            continue

        pred_labels = set(pred["predicted_labels"])
        gt_labels = set(pred["ground_truth_labels"])

        # Exact match
        if pred_labels == gt_labels:
            correct += 1
        total += 1

    return correct / total if total > 0 else 0.0


def create_comparison_report(predictions, output_dir, n_samples=10):
    """Create HTML comparison report for qualitative analysis."""
    # Select samples with best and worst scores
    from evaluation.metrics import compute_bleu

    scores = []
    for pred in predictions:
        bleu = compute_bleu(pred["generated_report"], pred["reference_report"])
        scores.append(bleu.get("bleu4", 0.0))

    # Best samples
    best_indices = np.argsort(scores)[-n_samples:][::-1]
    worst_indices = np.argsort(scores)[:n_samples]

    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Evaluation Report</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            .sample { border: 1px solid #ccc; margin: 10px 0; padding: 10px; }
            .best { background-color: #e6ffe6; }
            .worst { background-color: #ffe6e6; }
            .report { margin: 10px 0; padding: 10px; background-color: #f5f5f5; }
            .generated { border-left: 3px solid blue; }
            .reference { border-left: 3px solid green; }
        </style>
    </head>
    <body>
        <h1>Evaluation Report</h1>
        <h2>Best Examples</h2>
    """

    for idx in best_indices:
        pred = predictions[idx]
        html += f"""
        <div class="sample best">
            <h3>DICOM ID: {pred['dicom_id']} (BLEU-4: {scores[idx]:.4f})</h3>
            <div class="report generated">
                <strong>Generated:</strong><br>
                {pred['generated_report']}
            </div>
            <div class="report reference">
                <strong>Reference:</strong><br>
                {pred['reference_report']}
            </div>
        </div>
        """

    html += "<h2>Worst Examples</h2>"

    for idx in worst_indices:
        pred = predictions[idx]
        html += f"""
        <div class="sample worst">
            <h3>DICOM ID: {pred['dicom_id']} (BLEU-4: {scores[idx]:.4f})</h3>
            <div class="report generated">
                <strong>Generated:</strong><br>
                {pred['generated_report']}
            </div>
            <div class="report reference">
                <strong>Reference:</strong><br>
                {pred['reference_report']}
            </div>
        </div>
        """

    html += """
    </body>
    </html>
    """

    report_file = Path(output_dir) / "comparison_report.html"
    with open(report_file, "w") as f:
        f.write(html)
    logger.info(f"Saved comparison report to {report_file}")


def main():
    args = parse_args()

    # Run evaluation
    metrics = evaluate_reports(
        args.predictions,
        args.output_dir,
        use_radgraph=args.use_radgraph,
    )

    # Create comparison report
    with open(args.predictions, "r") as f:
        predictions = json.load(f)

    create_comparison_report(predictions, args.output_dir)

    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
