#!/usr/bin/env python
"""
Ablation Study Script for Hybrid-RAG Medical Report Generation.

Supports systematic evaluation of different components:
- Visual-only retrieval vs Semantic-only vs Hybrid
- With/without Difference-Aware Prompting
- With/without Adaptive ICL
- Different LLM backends (Llama3, Qwen2.5, Qwen3)

Usage:
    python scripts/ablation_study.py --config configs/default.yaml --output_dir results/ablation/
"""

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torchvision import transforms
from tqdm import tqdm

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.mimic_cxr import MIMICCXRDataset
from models.visual_encoder import BioMedCLIPVisualEncoder
from models.disease_classifier import DiseaseClassifier
from models.report_generator import ReportGenerator
from retrieval.hybrid_retriever import HybridRetriever, create_retriever
from rag.prompt_builder import PromptBuilder
from rag.icl_module import AdaptiveICL
from rag.difference_aware import DifferenceAwarePrompt
from evaluation.metrics import compute_all_metrics, compute_batch_metrics
from evaluation.radgraph_f1 import RadGraphEvaluator
from utils.logger import setup_logger
from utils.common import load_config, set_seed, get_device, ensure_dir

logger = setup_logger("ablation_study", log_dir="logs")


ABLATION_CONFIGS = {
    "baseline": {
        "use_rag": False,
        "use_hybrid_retrieval": False,
        "use_difference_aware": False,
        "use_adaptive_icl": False,
        "visual_weight": 1.0,
        "semantic_weight": 0.0,
    },
    "visual_only": {
        "use_rag": True,
        "use_hybrid_retrieval": False,
        "use_difference_aware": False,
        "use_adaptive_icl": False,
        "visual_weight": 1.0,
        "semantic_weight": 0.0,
    },
    "semantic_only": {
        "use_rag": True,
        "use_hybrid_retrieval": False,
        "use_difference_aware": False,
        "use_adaptive_icl": False,
        "visual_weight": 0.0,
        "semantic_weight": 1.0,
    },
    "hybrid_no_diff": {
        "use_rag": True,
        "use_hybrid_retrieval": True,
        "use_difference_aware": False,
        "use_adaptive_icl": False,
        "visual_weight": 0.6,
        "semantic_weight": 0.4,
    },
    "hybrid_no_icl": {
        "use_rag": True,
        "use_hybrid_retrieval": True,
        "use_difference_aware": True,
        "use_adaptive_icl": False,
        "visual_weight": 0.6,
        "semantic_weight": 0.4,
    },
    "hybrid_full": {
        "use_rag": True,
        "use_hybrid_retrieval": True,
        "use_difference_aware": True,
        "use_adaptive_icl": True,
        "visual_weight": 0.6,
        "semantic_weight": 0.4,
    },
}

LLM_CONFIGS = {
    "llama3-8b-instruct": {"quantize": True, "max_length": 512},
    "qwen2.5-7b-instruct": {"quantize": True, "max_length": 512},
    "qwen3-8b-instruct": {"quantize": True, "max_length": 512},
}


class AblationExperiment:
    """Ablation experiment runner."""

    def __init__(
        self,
        config,
        device: str = "cuda",
        index_path: str = None,
        local_model_path: str = None,
    ):
        self.config = config
        self.device = device
        self.index_path = index_path
        self.local_model_path = local_model_path

        # Core components (shared across experiments)
        self._load_visual_encoder()
        self._load_disease_classifier()

    def _load_visual_encoder(self):
        """Load visual encoder."""
        logger.info("Loading visual encoder...")
        self.visual_encoder = BioMedCLIPVisualEncoder(
            device=self.device,
            freeze=True,
            local_model_path=self.local_model_path,
        )

    def _load_disease_classifier(self):
        """Load disease classifier."""
        logger.info("Loading disease classifier...")
        self.disease_classifier = DiseaseClassifier(
            visual_encoder=self.visual_encoder,
            input_dim=self.config.model.visual_encoder.feature_dim,
            num_classes=self.config.model.disease_classifier.num_classes,
            hidden_dim=self.config.model.disease_classifier.hidden_dim,
        ).to(self.device)
        self.disease_classifier.eval()

    def load_retriever(self, ablation_config: Dict) -> Optional[HybridRetriever]:
        """Load retriever based on ablation config."""
        if not ablation_config.get("use_rag", False):
            return None

        if self.index_path is None:
            logger.warning("No index path provided, retrieval disabled")
            return None

        return create_retriever(
            vector_db_path=self.index_path,
            visual_weight=ablation_config.get("visual_weight", 0.6),
            semantic_weight=ablation_config.get("semantic_weight", 0.4),
            top_k=self.config.retrieval.hybrid.top_k,
        )

    def load_llm(self, model_name: str) -> ReportGenerator:
        """Load LLM for report generation."""
        llm_config = LLM_CONFIGS.get(model_name, {"quantize": True, "max_length": 512})

        return ReportGenerator(
            model_name=model_name,
            quantize=llm_config["quantize"],
            max_length=llm_config["max_length"],
            device=self.device,
        )

    def run_single_experiment(
        self,
        dataset: MIMICCXRDataset,
        ablation_name: str,
        ablation_config: Dict,
        llm_name: str,
        max_samples: int = 100,
    ) -> Dict[str, Any]:
        """
        Run a single ablation experiment.

        Args:
            dataset: Test dataset
            ablation_name: Name of ablation configuration
            ablation_config: Ablation configuration dict
            llm_name: LLM model name
            max_samples: Maximum samples to evaluate

        Returns:
            Experiment results dict
        """
        logger.info(f"Running ablation: {ablation_name} with {llm_name}")

        # Load components for this configuration
        retriever = self.load_retriever(ablation_config)
        report_generator = self.load_llm(llm_name)

        # RAG components
        prompt_builder = PromptBuilder(
            template="difference_aware" if ablation_config.get("use_difference_aware") else "naive"
        )
        icl_module = AdaptiveICL() if ablation_config.get("use_adaptive_icl") else None
        diff_aware = DifferenceAwarePrompt() if ablation_config.get("use_difference_aware") else None

        # Run inference
        results = []

        for i in tqdm(range(min(max_samples, len(dataset))), desc=f"{ablation_name}/{llm_name}"):
            sample = dataset[i]

            # Generate report
            output = self._generate_report(
                sample=sample,
                retriever=retriever,
                report_generator=report_generator,
                prompt_builder=prompt_builder,
                icl_module=icl_module,
                diff_aware=diff_aware,
                ablation_config=ablation_config,
            )

            results.append({
                "dicom_id": sample["dicom_id"],
                "reference_report": sample["report"],
                "generated_report": output["report"],
                "predicted_labels": output["predicted_labels"],
                "ground_truth_labels": sample["labels"].tolist(),
            })

        # Compute metrics
        metrics = self._compute_metrics(results)

        return {
            "ablation_name": ablation_name,
            "llm_name": llm_name,
            "ablation_config": ablation_config,
            "num_samples": len(results),
            "metrics": metrics,
            "results": results,
        }

    def _generate_report(
        self,
        sample: Dict,
        retriever: Optional[HybridRetriever],
        report_generator: ReportGenerator,
        prompt_builder: PromptBuilder,
        icl_module: Optional[AdaptiveICL],
        diff_aware: Optional[DifferenceAwarePrompt],
        ablation_config: Dict,
    ) -> Dict:
        """Generate report for a single sample."""
        with torch.no_grad():
            image = sample["image"].unsqueeze(0).to(self.device)

            # Extract visual features
            features = self.visual_encoder(image)

            # Predict disease labels
            labels = self.disease_classifier.predict_diseases(
                image, return_names=True
            )[0]

            # Build prompt
            if ablation_config.get("use_rag", False) and retriever is not None:
                # Retrieve similar cases
                retrieved = retriever.retrieve(
                    features.squeeze().cpu().numpy(),
                    query_labels=sample["labels"].numpy() if "labels" in sample else None,
                )

                # Select examples
                if icl_module is not None:
                    examples = icl_module.select_examples(retrieved)
                else:
                    examples = retrieved[:5]  # Use top 5 by default

                # Build prompt
                if diff_aware is not None:
                    prompt = diff_aware.build_prompt(
                        query_labels=sample["labels"].numpy(),
                        reference_results=examples,
                    )
                else:
                    examples_data = [{"report": e.report} for e in examples]
                    prompt = prompt_builder.build(examples_data)
            else:
                prompt = "Generate a radiology report for the following chest X-ray image:\n\nFINDINGS:"

            # Generate report
            report = report_generator.generate(prompt)

        return {
            "report": report,
            "predicted_labels": labels,
        }

    def _compute_metrics(self, results: List[Dict]) -> Dict[str, float]:
        """Compute evaluation metrics."""
        generated = [r["generated_report"] for r in results]
        references = [r["reference_report"] for r in results]

        # Standard metrics
        standard_metrics = compute_batch_metrics(generated, references)

        # RadGraph F1
        radgraph_evaluator = RadGraphEvaluator(use_radgraph=False)
        radgraph_metrics = radgraph_evaluator.evaluate_batch(generated, references)

        # Combine
        all_metrics = {
            **standard_metrics,
            **radgraph_metrics,
        }

        return all_metrics


def run_ablation_study(
    config,
    output_dir: str,
    index_path: str = None,
    max_samples: int = 100,
    llm_models: List[str] = None,
    ablation_configs: List[str] = None,
    device: str = "cuda",
    local_model_path: str = None,
):
    """
    Run comprehensive ablation study.

    Args:
        config: Configuration object
        output_dir: Output directory
        index_path: Path to vector index
        max_samples: Maximum samples per experiment
        llm_models: List of LLM models to test
        ablation_configs: List of ablation configurations
        device: Device to use
        local_model_path: Local path to BioMedCLIP model (for offline use)
    """
    output_dir = ensure_dir(output_dir)

    # Default models and configs
    if llm_models is None:
        llm_models = ["llama3-8b-instruct", "qwen2.5-7b-instruct", "qwen3-8b-instruct"]

    if ablation_configs is None:
        ablation_configs = list(ABLATION_CONFIGS.keys())

    # Setup image transforms for inference
    image_size = config.data.get("image_size", 224)
    inference_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # Load dataset
    logger.info("Loading test dataset...")
    dataset = MIMICCXRDataset(
        data_dir=config.data.data_dir,
        split="test",
        transform=inference_transform,
    )

    # Initialize experiment runner
    experiment = AblationExperiment(
        config=config,
        device=device,
        index_path=index_path,
        local_model_path=local_model_path,
    )

    # Run experiments
    all_results = []

    for llm_name in llm_models:
        for ablation_name in ablation_configs:
            ablation_config = ABLATION_CONFIGS[ablation_name]

            result = experiment.run_single_experiment(
                dataset=dataset,
                ablation_name=ablation_name,
                ablation_config=ablation_config,
                llm_name=llm_name,
                max_samples=max_samples,
            )

            all_results.append(result)

            # Save intermediate results
            results_file = output_dir / f"{ablation_name}_{llm_name}.json"
            with open(results_file, "w") as f:
                json.dump(result, f, indent=2)

            logger.info(f"Saved results to {results_file}")

    # Create summary table
    summary = create_summary_table(all_results)

    # Save summary
    summary_file = output_dir / "ablation_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved ablation summary to {summary_file}")

    # Create comparison visualization
    create_comparison_table(summary, output_dir)

    return summary


def create_summary_table(results: List[Dict]) -> Dict:
    """Create summary table from results."""
    summary = {}

    for result in results:
        key = f"{result['ablation_name']}_{result['llm_name']}"
        summary[key] = {
            "ablation": result["ablation_name"],
            "llm": result["llm_name"],
            "num_samples": result["num_samples"],
            **result["metrics"],
        }

    return summary


def create_comparison_table(summary: Dict, output_dir: Path):
    """Create LaTeX/Markdown comparison table."""
    # Markdown table
    md_lines = [
        "# Ablation Study Results\n",
        "## Retrieval Strategy Ablation\n",
        "| Configuration | LLM | BLEU-4 | ROUGE-L | METEOR | RadGraph F1 |",
        "|--------------|-----|--------|---------|--------|-------------|",
    ]

    for key, data in summary.items():
        md_lines.append(
            f"| {data['ablation']} | {data['llm']} | "
            f"{data.get('bleu4', 0):.4f} | {data.get('rougeL', 0):.4f} | "
            f"{data.get('meteor', 0):.4f} | {data.get('f1_exact', 0):.4f} |"
        )

    md_content = "\n".join(md_lines)

    md_file = output_dir / "ablation_results.md"
    with open(md_file, "w") as f:
        f.write(md_content)

    logger.info(f"Saved comparison table to {md_file}")

    # LaTeX table
    latex_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Ablation Study Results}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Configuration & LLM & BLEU-4 & ROUGE-L & METEOR & RadGraph F1 \\\\",
        "\\midrule",
    ]

    for key, data in summary.items():
        latex_lines.append(
            f"{data['ablation']} & {data['llm'].replace('-', ' ')} & "
            f"{data.get('bleu4', 0):.4f} & {data.get('rougeL', 0):.4f} & "
            f"{data.get('meteor', 0):.4f} & {data.get('f1_exact', 0):.4f} \\\\"
        )

    latex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    latex_content = "\n".join(latex_lines)

    latex_file = output_dir / "ablation_results.tex"
    with open(latex_file, "w") as f:
        f.write(latex_content)

    logger.info(f"Saved LaTeX table to {latex_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="Ablation study")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/ablation",
        help="Output directory",
    )
    parser.add_argument(
        "--index_path",
        type=str,
        default=None,
        help="Path to vector index",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=100,
        help="Maximum samples per experiment",
    )
    parser.add_argument(
        "--llm_models",
        type=str,
        nargs="+",
        default=["llama3-8b-instruct", "qwen2.5-7b-instruct", "qwen3-8b-instruct"],
        help="LLM models to test",
    )
    parser.add_argument(
        "--ablation_configs",
        type=str,
        nargs="+",
        default=None,
        help="Ablation configurations to run",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU device ID",
    )
    parser.add_argument(
        "--local_model_path",
        type=str,
        default=None,
        help="Local path to BioMedCLIP model (for offline use)",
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

    # Get local model path for BioMedCLIP (offline mode)
    # Priority: command line arg > config file
    local_model_path = args.local_model_path
    if local_model_path is None:
        local_model_path = config.model.visual_encoder.get("local_path", None)

    # Run ablation study
    summary = run_ablation_study(
        config=config,
        output_dir=args.output_dir,
        index_path=args.index_path,
        max_samples=args.max_samples,
        llm_models=args.llm_models,
        ablation_configs=args.ablation_configs,
        device=str(device),
        local_model_path=local_model_path,
    )

    logger.info("Ablation study complete!")


if __name__ == "__main__":
    main()
