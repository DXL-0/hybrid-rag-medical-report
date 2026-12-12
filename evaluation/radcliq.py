"""
RadCliQ Evaluation for Hybrid-RAG Medical Report Generation.

Implements RadCliQ (Radiology Clinical Quality) metric:
- Composite metric combining multiple evaluation dimensions
- Weights for different aspects of report quality
- Supports both automatic and human evaluation alignment
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from evaluation.radgraph_f1 import RadGraphF1
from evaluation.metrics import compute_bleu, compute_rouge, compute_meteor

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RadCliQWeights:
    """Weights for RadCliQ components."""

    bleu: float = 0.15
    rouge_l: float = 0.15
    meteor: float = 0.10
    radgraph_f1: float = 0.35
    clinical_accuracy: float = 0.15
    completeness: float = 0.10

    def validate(self):
        """Ensure weights sum to 1."""
        total = self.bleu + self.rouge_l + self.meteor + self.radgraph_f1 + self.clinical_accuracy + self.completeness
        if abs(total - 1.0) > 0.01:
            logger.warning(f"Weights sum to {total}, normalizing to 1.0")
            self.bleu /= total
            self.rouge_l /= total
            self.meteor /= total
            self.radgraph_f1 /= total
            self.clinical_accuracy /= total
            self.completeness /= total


class RadCliQ:
    """
    RadCliQ: Comprehensive radiology report quality metric.

    Combines multiple evaluation dimensions:
    - BLEU: N-gram overlap
    - ROUGE-L: Longest common subsequence
    - METEOR: Semantic similarity
    - RadGraph F1: Clinical entity accuracy
    - Clinical accuracy: Label-based accuracy
    - Completeness: Coverage of reference content

    Args:
        weights: Custom weights for components
        use_radgraph: Whether to use RadGraph model
    """

    def __init__(
        self,
        weights: Optional[RadCliQWeights] = None,
        use_radgraph: bool = True,
    ):
        self.weights = weights or RadCliQWeights()
        self.weights.validate()

        self.radgraph_f1 = RadGraphF1(use_radgraph=use_radgraph)

    def compute(
        self,
        generated: str,
        reference: str,
        generated_labels: Optional[List[str]] = None,
        reference_labels: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Compute RadCliQ score.

        Args:
            generated: Generated report
            reference: Reference report
            generated_labels: Optional predicted disease labels
            reference_labels: Optional ground truth disease labels

        Returns:
            Dictionary with RadCliQ score and component scores
        """
        # Compute component scores
        scores = {}

        # N-gram metrics
        bleu_scores = compute_bleu(generated, reference)
        scores["bleu"] = bleu_scores.get("bleu4", 0.0)
        scores["bleu1"] = bleu_scores.get("bleu1", 0.0)
        scores["bleu2"] = bleu_scores.get("bleu2", 0.0)
        scores["bleu3"] = bleu_scores.get("bleu3", 0.0)
        scores["bleu4"] = bleu_scores.get("bleu4", 0.0)

        # ROUGE scores
        rouge_scores = compute_rouge(generated, reference)
        scores["rouge_l"] = rouge_scores.get("rougeL", 0.0)
        scores["rouge_1"] = rouge_scores.get("rouge1", 0.0)
        scores["rouge_2"] = rouge_scores.get("rouge2", 0.0)

        # METEOR score
        meteor_scores = compute_meteor(generated, reference)
        scores["meteor"] = meteor_scores.get("meteor", 0.0)

        # RadGraph F1
        radgraph_scores = self.radgraph_f1.compute(generated, reference)
        scores["radgraph_f1"] = radgraph_scores["f1"]
        scores["radgraph_precision"] = radgraph_scores["precision"]
        scores["radgraph_recall"] = radgraph_scores["recall"]

        # Clinical accuracy (if labels provided)
        if generated_labels is not None and reference_labels is not None:
            scores["clinical_accuracy"] = self._compute_clinical_accuracy(
                generated_labels, reference_labels
            )
        else:
            scores["clinical_accuracy"] = scores["radgraph_f1"]  # Use RadGraph as proxy

        # Completeness score
        scores["completeness"] = self._compute_completeness(generated, reference)

        # Compute weighted RadCliQ
        radcliq = (
            self.weights.bleu * scores["bleu4"] +
            self.weights.rouge_l * scores["rouge_l"] +
            self.weights.meteor * scores["meteor"] +
            self.weights.radgraph_f1 * scores["radgraph_f1"] +
            self.weights.clinical_accuracy * scores["clinical_accuracy"] +
            self.weights.completeness * scores["completeness"]
        )

        scores["radcliq"] = radcliq

        return scores

    def _compute_clinical_accuracy(
        self,
        generated_labels: List[str],
        reference_labels: List[str],
    ) -> float:
        """Compute label-based clinical accuracy."""
        gen_set = set(generated_labels)
        ref_set = set(reference_labels)

        if not ref_set:
            return 1.0 if not gen_set else 0.0

        intersection = len(gen_set & ref_set)
        union = len(gen_set | ref_set)

        return intersection / union if union > 0 else 0.0

    def _compute_completeness(
        self,
        generated: str,
        reference: str,
    ) -> float:
        """
        Compute completeness score.

        Measures how well the generated report covers
        key findings from the reference.
        """
        # Simple word overlap-based completeness
        gen_words = set(generated.lower().split())
        ref_words = set(reference.lower().split())

        # Filter out common stop words
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
                      "being", "have", "has", "had", "do", "does", "did", "will",
                      "would", "could", "should", "may", "might", "must", "shall",
                      "can", "need", "dare", "ought", "used", "to", "of", "in",
                      "for", "on", "with", "at", "by", "from", "as", "into",
                      "through", "during", "before", "after", "above", "below",
                      "between", "under", "again", "further", "then", "once"}

        ref_words = ref_words - stop_words
        gen_words = gen_words - stop_words

        if not ref_words:
            return 1.0

        overlap = len(gen_words & ref_words)
        return overlap / len(ref_words)

    def compute_batch(
        self,
        generated: List[str],
        references: List[str],
        generated_labels: Optional[List[List[str]]] = None,
        reference_labels: Optional[List[List[str]]] = None,
    ) -> Dict[str, float]:
        """
        Compute average RadCliQ for batch.

        Args:
            generated: List of generated reports
            references: List of reference reports
            generated_labels: Optional predicted labels per report
            reference_labels: Optional ground truth labels per report

        Returns:
            Dictionary with average scores
        """
        all_scores = []

        for i, (gen, ref) in enumerate(zip(generated, references)):
            gen_labels = generated_labels[i] if generated_labels else None
            ref_labels = reference_labels[i] if reference_labels else None

            scores = self.compute(gen, ref, gen_labels, ref_labels)
            all_scores.append(scores)

        # Average scores
        avg_scores = {}
        for key in all_scores[0].keys():
            avg_scores[key] = np.mean([s[key] for s in all_scores])

        # Add standard deviations
        for key in all_scores[0].keys():
            avg_scores[f"{key}_std"] = np.std([s[key] for s in all_scores])

        return avg_scores


def compute_radcliq(
    generated: Union[str, List[str]],
    references: Union[str, List[str]],
    generated_labels: Optional[List] = None,
    reference_labels: Optional[List] = None,
    **kwargs,
) -> Dict[str, float]:
    """
    Convenience function to compute RadCliQ.

    Args:
        generated: Generated report(s)
        references: Reference report(s)
        generated_labels: Optional predicted labels
        reference_labels: Optional ground truth labels
        **kwargs: Additional arguments for RadCliQ

    Returns:
        RadCliQ scores
    """
    evaluator = RadCliQ(**kwargs)

    if isinstance(generated, str):
        return evaluator.compute(
            generated, references,
            generated_labels, reference_labels
        )
    else:
        return evaluator.compute_batch(
            generated, references,
            generated_labels, reference_labels
        )


class ClinicalAccuracyEvaluator:
    """
    Evaluates clinical accuracy of generated reports.

    Specifically designed for medical report evaluation with
    focus on clinical correctness.
    """

    # Critical findings that must be detected
    CRITICAL_FINDINGS = [
        "pneumothorax",
        "pneumonia",
        "effusion",
        "consolidation",
        "edema",
        "cardiomegaly",
        "fracture",
        "nodule",
        "mass",
    ]

    def __init__(
        self,
        critical_findings: List[str] = None,
        use_radgraph: bool = True,
    ):
        self.critical_findings = critical_findings or self.CRITICAL_FINDINGS
        self.radgraph_f1 = RadGraphF1(use_radgraph=use_radgraph)

    def evaluate_critical_findings(
        self,
        generated: str,
        reference: str,
    ) -> Dict[str, Any]:
        """
        Evaluate detection of critical findings.

        Args:
            generated: Generated report
            reference: Reference report

        Returns:
            Dictionary with per-finding accuracy
        """
        results = {}

        for finding in self.critical_findings:
            in_ref = finding.lower() in reference.lower()
            in_gen = finding.lower() in generated.lower()

            if in_ref:
                # True positive or false negative
                results[finding] = {
                    "detected": in_gen,
                    "expected": True,
                    "correct": in_gen,
                }
            elif in_gen:
                # False positive
                results[finding] = {
                    "detected": True,
                    "expected": False,
                    "correct": False,
                }
            else:
                # True negative
                results[finding] = {
                    "detected": False,
                    "expected": False,
                    "correct": True,
                }

        # Overall accuracy
        correct_count = sum(1 for r in results.values() if r["correct"])
        results["overall_accuracy"] = correct_count / len(self.critical_findings)

        return results
