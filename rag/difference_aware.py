"""
Difference-Aware Prompt Module for Hybrid-RAG Medical Report Generation.

Detects and describes differences between the current case and
retrieved reference cases to improve report generation accuracy.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from constants import CHEXBERT_LABELS
from retrieval.hybrid_retriever import RetrievalResult
from utils.common import labels_to_names
from utils.logger import get_logger

logger = get_logger(__name__)


# Alias for compatibility
LABEL_NAMES = CHEXBERT_LABELS


@dataclass
class Difference:
    """Represents a detected difference between cases."""

    type: str  # 'label_added', 'label_removed', 'finding', 'severity'
    description: str
    reference_case_id: Optional[str] = None
    confidence: float = 1.0


class DifferenceDetector:
    """
    Detects differences between current case and reference cases.

    Args:
        label_names: List of label names for interpretation
        min_confidence: Minimum confidence for reporting differences
    """

    def __init__(
        self,
        label_names: List[str] = None,
        min_confidence: float = 0.5,
    ):
        self.label_names = label_names or LABEL_NAMES
        self.min_confidence = min_confidence

    def detect_differences(
        self,
        query_labels: np.ndarray,
        reference_results: List[RetrievalResult],
        query_report: Optional[str] = None,
    ) -> List[Difference]:
        """
        Detect differences between query and references.

        Args:
            query_labels: Query disease labels
            reference_results: List of reference retrieval results
            query_report: Optional query report for text comparison

        Returns:
            List of detected differences
        """
        differences = []

        # Detect label differences
        label_diffs = self._detect_label_differences(
            query_labels, reference_results
        )
        differences.extend(label_diffs)

        # Detect text differences if reports available
        if query_report:
            text_diffs = self._detect_text_differences(
                query_report, reference_results
            )
            differences.extend(text_diffs)

        # Filter by confidence
        differences = [
            d for d in differences
            if d.confidence >= self.min_confidence
        ]

        return differences

    def _detect_label_differences(
        self,
        query_labels: np.ndarray,
        reference_results: List[RetrievalResult],
    ) -> List[Difference]:
        """Detect differences in disease labels."""
        differences = []

        if isinstance(query_labels, list):
            query_labels = np.array(query_labels)

        query_labels = query_labels.flatten()

        for ref in reference_results:
            if ref.labels is None or len(ref.labels) == 0:
                continue

            ref_labels = np.array(ref.labels).flatten()

            # Find added conditions (present in query but not in reference)
            added = query_labels.astype(bool) & ~ref_labels.astype(bool)
            for i, is_added in enumerate(added):
                if is_added and i < len(self.label_names):
                    differences.append(Difference(
                        type="label_added",
                        description=f"Additional finding: {self.label_names[i]}",
                        reference_case_id=ref.id,
                        confidence=min(query_labels[i], 1.0),
                    ))

            # Find removed conditions (present in reference but not in query)
            removed = ref_labels.astype(bool) & ~query_labels.astype(bool)
            for i, is_removed in enumerate(removed):
                if is_removed and i < len(self.label_names):
                    differences.append(Difference(
                        type="label_removed",
                        description=f"Missing finding compared to reference: {self.label_names[i]}",
                        reference_case_id=ref.id,
                        confidence=min(ref_labels[i], 1.0),
                    ))

        return differences

    def _detect_text_differences(
        self,
        query_report: str,
        reference_results: List[RetrievalResult],
    ) -> List[Difference]:
        """Detect differences in report text."""
        differences = []

        # Extract key findings from query report
        query_findings = self._extract_key_findings(query_report)

        for ref in reference_results:
            if not ref.report:
                continue

            ref_findings = self._extract_key_findings(ref.report)

            # Find unique findings
            unique_to_query = query_findings - ref_findings
            unique_to_ref = ref_findings - query_findings

            for finding in unique_to_query:
                differences.append(Difference(
                    type="finding",
                    description=f"Unique finding in current case: {finding}",
                    reference_case_id=ref.id,
                    confidence=0.7,
                ))

        return differences

    def _extract_key_findings(self, report: str) -> set:
        """Extract key findings from report text."""
        findings = set()

        # Common finding patterns
        patterns = [
            r"(?:no|without|absent)\s+(\w+)",
            r"(?:present|seen|noted|identified)\s+(\w+)",
            r"(\w+)\s+(?:is|are)\s+(?:present|seen|noted)",
            r"(?:cardiomegaly|effusion|pneumothorax|consolidation|edema|opacity)",
        ]

        for pattern in patterns:
            for match in re.finditer(pattern, report, re.IGNORECASE):
                finding = match.group(0).lower().strip()
                if len(finding) > 3:  # Filter out short matches
                    findings.add(finding)

        return findings


class DifferenceAwarePrompt:
    """
    Constructs difference-aware prompts for report generation.

    Args:
        detector: Difference detector instance
        max_differences: Maximum differences to include
        include_summary: Whether to include summary of differences
    """

    def __init__(
        self,
        detector: Optional[DifferenceDetector] = None,
        max_differences: int = 10,
        include_summary: bool = True,
    ):
        self.detector = detector or DifferenceDetector()
        self.max_differences = max_differences
        self.include_summary = include_summary

    def build_prompt(
        self,
        query_labels: np.ndarray,
        reference_results: List[RetrievalResult],
        query_report: Optional[str] = None,
        base_prompt: Optional[str] = None,
    ) -> str:
        """
        Build difference-aware prompt.

        Args:
            query_labels: Query disease labels
            reference_results: List of reference results
            query_report: Optional query report
            base_prompt: Optional base prompt to extend

        Returns:
            Difference-aware prompt string
        """
        # Detect differences
        differences = self.detector.detect_differences(
            query_labels, reference_results, query_report
        )

        # Group differences by type
        grouped = self._group_differences(differences)

        # Build difference description
        diff_text = self._format_differences(grouped)

        # Format reference cases
        ref_text = self._format_references(reference_results)

        # Build final prompt
        if base_prompt:
            prompt = base_prompt.replace("{differences}", diff_text)
            prompt = prompt.replace("{examples}", ref_text)
        else:
            prompt = self._build_default_prompt(ref_text, diff_text)

        return prompt

    def _group_differences(
        self,
        differences: List[Difference],
    ) -> Dict[str, List[Difference]]:
        """Group differences by type."""
        grouped = {
            "label_added": [],
            "label_removed": [],
            "finding": [],
            "severity": [],
        }

        for diff in differences:
            if diff.type in grouped:
                grouped[diff.type].append(diff)

        # Limit per category
        for key in grouped:
            grouped[key] = grouped[key][:self.max_differences // len(grouped)]

        return grouped

    def _format_differences(
        self,
        grouped_differences: Dict[str, List[Difference]],
    ) -> str:
        """Format differences for prompt."""
        lines = []

        # Format added conditions
        if grouped_differences["label_added"]:
            added = [d.description for d in grouped_differences["label_added"]]
            lines.append(f"Additional findings in current case: {', '.join(added)}")

        # Format removed conditions
        if grouped_differences["label_removed"]:
            removed = [d.description for d in grouped_differences["label_removed"]]
            lines.append(f"Findings absent compared to references: {', '.join(removed)}")

        # Format unique findings
        if grouped_differences["finding"]:
            findings = [d.description for d in grouped_differences["finding"][:3]]
            lines.extend(findings)

        if not lines:
            return "The current case is similar to the reference cases with no significant differences identified."

        return "\n".join(lines)

    def _format_references(
        self,
        reference_results: List[RetrievalResult],
        max_length: int = 400,
    ) -> str:
        """Format reference cases for prompt."""
        formatted = []

        for i, ref in enumerate(reference_results):
            text = f"\n--- Reference Case {i + 1} ---\n"

            report = ref.report[:max_length] if len(ref.report) > max_length else ref.report
            text += f"Report: {report}\n"

            # Add labels
            if ref.labels is not None:
                label_names = labels_to_names(ref.labels, LABEL_NAMES)
                if label_names:
                    text += f"Labels: {', '.join(label_names)}\n"

            formatted.append(text)

        return "".join(formatted)

    def _build_default_prompt(
        self,
        ref_text: str,
        diff_text: str,
    ) -> str:
        """Build default prompt template."""
        return f"""You are an expert radiologist. Generate a radiology report by comparing the current image with similar reference cases.

Reference cases:
{ref_text}

Key differences from reference cases:
{diff_text}

Based on the reference cases and identified differences, generate a radiology report for the current image:

FINDINGS:"""

    def build_comparison_summary(
        self,
        query_labels: np.ndarray,
        reference_results: List[RetrievalResult],
    ) -> str:
        """
        Build a brief summary of comparison with references.

        Args:
            query_labels: Query disease labels
            reference_results: List of reference results

        Returns:
            Comparison summary string
        """
        differences = self.detector.detect_differences(
            query_labels, reference_results
        )

        # Count difference types
        n_added = sum(1 for d in differences if d.type == "label_added")
        n_removed = sum(1 for d in differences if d.type == "label_removed")

        summary_parts = []

        if n_added > 0:
            summary_parts.append(f"{n_added} additional finding(s)")
        if n_removed > 0:
            summary_parts.append(f"{n_removed} finding(s) absent")

        if summary_parts:
            return f"Compared to {len(reference_results)} reference cases: " + ", ".join(summary_parts) + "."
        else:
            return f"The current case is similar to the {len(reference_results)} reference cases."


def create_difference_aware_prompt(
    max_differences: int = 10,
    **kwargs,
) -> DifferenceAwarePrompt:
    """
    Factory function to create difference-aware prompt builder.

    Args:
        max_differences: Maximum differences to include
        **kwargs: Additional arguments

    Returns:
        DifferenceAwarePrompt instance
    """
    detector = DifferenceDetector()
    return DifferenceAwarePrompt(
        detector=detector,
        max_differences=max_differences,
        **kwargs,
    )
