#!/usr/bin/env python
"""
Inference script for Hybrid-RAG Medical Report Generation.

Usage:
    python scripts/inference.py --config configs/default.yaml --output_dir results/
"""

import argparse
import json
from pathlib import Path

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
from utils.logger import setup_logger
from utils.common import load_config, set_seed, get_device, ensure_dir

logger = setup_logger("inference", log_dir="logs")


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Data split to use",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--index_path",
        type=str,
        default=None,
        help="Path to vector index",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU device ID",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=-1,
        help="Maximum samples to process (-1 for all)",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default=None,
        help="LLM model name (e.g., llama3-8b-instruct, qwen2.5-7b-instruct)",
    )
    parser.add_argument(
        "--local_model_path",
        type=str,
        default=None,
        help="Local path to BioMedCLIP model (for offline use)",
    )
    return parser.parse_args()


class HybridRAGInference:
    """Hybrid-RAG inference pipeline."""

    def __init__(
        self,
        config,
        device: str = "cuda",
        index_path: str = None,
        checkpoint_path: str = None,
        local_model_path: str = None,
    ):
        self.config = config
        self.device = device
        self.local_model_path = local_model_path

        # Load components
        self._load_visual_encoder()
        self._load_disease_classifier(checkpoint_path)
        self._load_retriever(index_path)
        self._load_report_generator()
        self._load_rag_components()

    def _load_visual_encoder(self):
        """Load visual encoder."""
        logger.info("Loading visual encoder...")
        self.visual_encoder = BioMedCLIPVisualEncoder(
            device=self.device,
            freeze=True,
            local_model_path=self.local_model_path,
        )

    def _load_disease_classifier(self, checkpoint_path):
        """Load disease classifier."""
        logger.info("Loading disease classifier...")
        self.disease_classifier = DiseaseClassifier(
            visual_encoder=self.visual_encoder,
            input_dim=self.config.model.visual_encoder.feature_dim,
            num_classes=self.config.model.disease_classifier.num_classes,
            hidden_dim=self.config.model.disease_classifier.hidden_dim,
        ).to(self.device)

        if checkpoint_path:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.disease_classifier.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Loaded checkpoint from {checkpoint_path}")

        self.disease_classifier.eval()

    def _load_retriever(self, index_path):
        """Load hybrid retriever."""
        logger.info("Loading retriever...")

        if index_path is None:
            index_path = f"indexes/{self.config.data.data_dir.split('/')[-1]}/train"

        if not Path(index_path).exists():
            logger.warning(f"Index not found at {index_path}, retrieval disabled")
            self.retriever = None
            return

        self.retriever = create_retriever(
            vector_db_path=index_path,
            visual_weight=self.config.retrieval.hybrid.visual_weight,
            semantic_weight=self.config.retrieval.hybrid.semantic_weight,
            top_k=self.config.retrieval.hybrid.top_k,
        )

    def _load_report_generator(self):
        """Load report generator (LLM)."""
        logger.info("Loading report generator...")

        self.report_generator = ReportGenerator(
            model_name=self.config.model.llm.name,
            quantize=self.config.model.llm.quantize,
            max_length=self.config.evaluation.get("max_generation_length", 512),
            device=self.device,
        )

    def _load_rag_components(self):
        """Load RAG components."""
        logger.info("Loading RAG components...")

        self.prompt_builder = PromptBuilder(
            template=self.config.rag.prompt.template,
        )

        self.icl_module = AdaptiveICL(
            max_examples=self.config.rag.prompt.max_examples,
        )

    def generate_report(
        self,
        image,
        use_rag: bool = True,
    ):
        """
        Generate report for a single image.

        Args:
            image: Input image tensor
            use_rag: Whether to use RAG

        Returns:
            Generated report and metadata
        """
        with torch.no_grad():
            # Extract visual features
            features = self.visual_encoder(image.unsqueeze(0).to(self.device))

            # Predict disease labels
            labels = self.disease_classifier.predict_diseases(
                image.unsqueeze(0).to(self.device),
                return_names=True,
            )[0]

            # Initialize examples list
            examples = []

            # Build prompt
            if use_rag and self.retriever is not None:
                # Retrieve similar cases
                retrieved = self.retriever.retrieve(
                    features.squeeze().cpu().numpy(),
                    query_labels=None,  # Could use predicted labels
                )

                # Select examples for ICL
                examples = self.icl_module.select_examples(retrieved)

                # Build prompt with examples
                prompt = self.prompt_builder.build(
                    examples=[{
                        "report": e.report,
                        "labels": e.labels.tolist() if e.labels is not None else [],
                    } for e in examples],
                )
            else:
                prompt = "Generate a radiology report for the following chest X-ray image:"

        # Generate report
        report = self.report_generator.generate(prompt)

        return {
            "report": report,
            "predicted_labels": labels,
            "retrieved_examples": len(examples),
        }


def main():
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Override config with command line args
    if args.llm_model:
        config.model.llm.name = args.llm_model

    # Get local model path for BioMedCLIP (offline mode)
    # Priority: command line arg > config file
    local_model_path = args.local_model_path
    if local_model_path is None:
        local_model_path = config.model.visual_encoder.get("local_path", None)

    # Set seed
    set_seed(config.device.get("seed", 42))

    # Setup device
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    # Create output directory
    output_dir = ensure_dir(args.output_dir)

    # Load dataset
    logger.info(f"Loading {args.split} dataset...")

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

    dataset = MIMICCXRDataset(
        data_dir=config.data.data_dir,
        split=args.split,
        transform=inference_transform,
    )

    max_samples = args.max_samples if args.max_samples > 0 else len(dataset)
    logger.info(f"Processing {max_samples} samples")

    # Initialize inference pipeline
    pipeline = HybridRAGInference(
        config=config,
        device=str(device),
        index_path=args.index_path,
        checkpoint_path=args.checkpoint,
        local_model_path=local_model_path,
    )

    # Run inference
    results = []

    for i in tqdm(range(min(max_samples, len(dataset))), desc="Generating reports"):
        sample = dataset[i]

        # Generate report
        output = pipeline.generate_report(
            image=sample["image"],
            use_rag=True,
        )

        results.append({
            "dicom_id": sample["dicom_id"],
            "reference_report": sample["report"],
            "generated_report": output["report"],
            "predicted_labels": output["predicted_labels"],
            "ground_truth_labels": sample["labels"].tolist(),
        })

    # Save results
    results_file = output_dir / "predictions.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Saved {len(results)} predictions to {results_file}")


if __name__ == "__main__":
    main()
