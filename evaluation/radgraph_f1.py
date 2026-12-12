"""
RadGraph F1 Evaluation for Hybrid-RAG Medical Report Generation.

Implements entity-level F1 score evaluation based on RadGraph:
- Extracts clinical entities from reports
- Computes precision, recall, F1 for entity matching
- Supports exact and partial matching modes
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Entity:
    """Represents a clinical entity extracted from a report."""

    text: str
    label: str  # 'ANAT-DP', 'OBS-DP', 'OBS-U', 'OBS-DA'
    start_idx: int
    end_idx: int
    relations: List[Tuple[str, str]] = None  # (relation_type, target_entity)

    def to_dict(self) -> Dict:
        return {
            "text": self.text,
            "label": self.label,
            "start_idx": self.start_idx,
            "end_idx": self.end_idx,
            "relations": self.relations or [],
        }


class RadGraphExtractor:
    """
    Extracts clinical entities using RadGraph model.

    Uses pretrained RadGraph for entity extraction.
    Falls back to rule-based extraction if RadGraph unavailable.
    """

    # RadGraph entity types
    ENTITY_TYPES = {
        "ANAT-DP": "Anatomical location - definitely present",
        "OBS-DP": "Observation - definitely present",
        "OBS-U": "Observation - uncertain",
        "OBS-DA": "Observation - definitely absent",
    }

    def __init__(
        self,
        model_type: str = "radgraph",
        use_pretrained: bool = True,
        device: str = "cuda",
    ):
        self.model_type = model_type
        self.use_pretrained = use_pretrained
        self.device = device
        self.model = None
        self.tokenizer = None

        if use_pretrained:
            self._load_model()

    def _load_model(self):
        """Load RadGraph model."""
        try:
            # Try to import radgraph library
            from radgraph import RadGraph
            self.model = RadGraph(model_type=self.model_type)
            logger.info(f"Loaded RadGraph model: {self.model_type}")
        except ImportError:
            logger.warning(
                "RadGraph library not installed. Using rule-based extraction. "
                "Install with: pip install radgraph"
            )
            self.model = None

    def extract(self, text: str) -> List[Entity]:
        """
        Extract entities from text.

        Args:
            text: Report text

        Returns:
            List of extracted entities
        """
        if self.model is not None:
            return self._extract_with_model(text)
        return self._extract_with_rules(text)

    def _extract_with_model(self, text: str) -> List[Entity]:
        """Extract entities using RadGraph model."""
        try:
            result = self.model([text])[0]

            entities = []
            for entity_data in result.get("entities", []):
                entity = Entity(
                    text=entity_data.get("text", ""),
                    label=entity_data.get("label", "OBS-DP"),
                    start_idx=entity_data.get("start_ix", 0),
                    end_idx=entity_data.get("end_ix", 0),
                    relations=entity_data.get("relations", []),
                )
                entities.append(entity)

            return entities
        except Exception as e:
            logger.warning(f"RadGraph extraction failed: {e}")
            return self._extract_with_rules(text)

    def _extract_with_rules(self, text: str) -> List[Entity]:
        """Rule-based entity extraction fallback."""
        entities = []

        # Anatomical patterns
        anatomy_patterns = [
            r"\b(right|left|bilateral)\s+(lung|pleural|cardiac)\b",
            r"\b(lung|heart|mediastinum|diaphragm|spine|ribs?|chest wall)\b",
            r"\b(upper|lower|middle)\s+(lobe|zone)\b",
        ]

        # Observation patterns
        observation_patterns = [
            r"\b(cardiomegaly|pneumothorax|effusion|edema|consolidation)\b",
            r"\b(opacity|infiltrate|mass|nodule|atelectasis)\b",
            r"\b(fracture|pneumonia|pneumoperitoneum)\b",
        ]

        # Uncertainty markers
        uncertainty_markers = [
            "possible", "probable", "likely", "may", "might",
            "cannot exclude", "suggestive", "suspicious"
        ]

        # Negation markers
        negation_markers = [
            "no", "without", "absent", "negative for", "cleared"
        ]

        # Extract anatomical entities
        for pattern in anatomy_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entity = Entity(
                    text=match.group(),
                    label="ANAT-DP",
                    start_idx=match.start(),
                    end_idx=match.end(),
                )
                entities.append(entity)

        # Extract observations with context
        for pattern in observation_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                # Determine label based on context
                context_start = max(0, match.start() - 50)
                context = text[context_start:match.start()].lower()

                if any(neg in context for neg in negation_markers):
                    label = "OBS-DA"  # Definitely absent
                elif any(unc in context for unc in uncertainty_markers):
                    label = "OBS-U"  # Uncertain
                else:
                    label = "OBS-DP"  # Definitely present

                entity = Entity(
                    text=match.group(),
                    label=label,
                    start_idx=match.start(),
                    end_idx=match.end(),
                )
                entities.append(entity)

        return entities

    def extract_batch(self, texts: List[str]) -> List[List[Entity]]:
        """Extract entities from multiple texts."""
        if self.model is not None:
            try:
                results = self.model(texts)
                all_entities = []
                for result in results:
                    entities = [
                        Entity(
                            text=e.get("text", ""),
                            label=e.get("label", "OBS-DP"),
                            start_idx=e.get("start_ix", 0),
                            end_idx=e.get("end_ix", 0),
                            relations=e.get("relations", []),
                        )
                        for e in result.get("entities", [])
                    ]
                    all_entities.append(entities)
                return all_entities
            except Exception as e:
                logger.warning(f"Batch extraction failed: {e}")

        return [self._extract_with_rules(text) for text in texts]


class RadGraphF1:
    """
    Computes RadGraph F1 score for report evaluation.

    Args:
        match_mode: Entity matching mode ('exact', 'partial', 'relaxed')
        use_radgraph: Whether to use RadGraph model
        normalize: Whether to normalize entity text
    """

    def __init__(
        self,
        match_mode: str = "exact",
        use_radgraph: bool = True,
        normalize: bool = True,
    ):
        self.match_mode = match_mode
        self.normalize = normalize
        self.extractor = RadGraphExtractor(use_pretrained=use_radgraph)

    def compute(
        self,
        generated: str,
        reference: str,
    ) -> Dict[str, float]:
        """
        Compute F1 score between generated and reference reports.

        Args:
            generated: Generated report text
            reference: Reference report text

        Returns:
            Dictionary with precision, recall, F1 scores
        """
        # Extract entities
        gen_entities = self.extractor.extract(generated)
        ref_entities = self.extractor.extract(reference)

        # Compute matches
        matches = self._count_matches(gen_entities, ref_entities)

        # Compute metrics
        precision = matches["true_positives"] / (matches["generated"] + 1e-8)
        recall = matches["true_positives"] / (matches["reference"] + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "generated_count": matches["generated"],
            "reference_count": matches["reference"],
            "true_positives": matches["true_positives"],
        }

    def _count_matches(
        self,
        gen_entities: List[Entity],
        ref_entities: List[Entity],
    ) -> Dict[str, int]:
        """Count entity matches."""
        if self.normalize:
            gen_set = set((self._normalize(e.text), e.label) for e in gen_entities)
            ref_set = set((self._normalize(e.text), e.label) for e in ref_entities)
        else:
            gen_set = set((e.text.lower(), e.label) for e in gen_entities)
            ref_set = set((e.text.lower(), e.label) for e in ref_entities)

        if self.match_mode == "exact":
            true_positives = len(gen_set & ref_set)
        elif self.match_mode == "partial":
            true_positives = self._count_partial_matches(gen_set, ref_set)
        elif self.match_mode == "relaxed":
            true_positives = self._count_relaxed_matches(gen_entities, ref_entities)
        else:
            true_positives = len(gen_set & ref_set)

        return {
            "generated": len(gen_set),
            "reference": len(ref_set),
            "true_positives": true_positives,
        }

    def _normalize(self, text: str) -> str:
        """Normalize entity text."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _count_partial_matches(
        self,
        gen_set: set,
        ref_set: set,
    ) -> int:
        """Count partial matches (text overlap)."""
        count = 0
        matched_ref = set()

        for gen_text, gen_label in gen_set:
            for ref_text, ref_label in ref_set:
                if (ref_text, ref_label) in matched_ref:
                    continue

                # Same label and text overlap
                if gen_label == ref_label:
                    if gen_text in ref_text or ref_text in gen_text:
                        count += 1
                        matched_ref.add((ref_text, ref_label))
                        break

        return count

    def _count_relaxed_matches(
        self,
        gen_entities: List[Entity],
        ref_entities: List[Entity],
    ) -> int:
        """Count relaxed matches (label only)."""
        gen_labels = [e.label for e in gen_entities]
        ref_labels = [e.label for e in ref_entities]

        gen_counter = defaultdict(int)
        ref_counter = defaultdict(int)

        for label in gen_labels:
            gen_counter[label] += 1
        for label in ref_labels:
            ref_counter[label] += 1

        true_positives = 0
        for label in set(gen_labels) | set(ref_labels):
            true_positives += min(gen_counter[label], ref_counter[label])

        return true_positives

    def compute_batch(
        self,
        generated: List[str],
        references: List[str],
    ) -> Dict[str, float]:
        """
        Compute average F1 scores for batch.

        Args:
            generated: List of generated reports
            references: List of reference reports

        Returns:
            Dictionary with average scores
        """
        all_scores = []

        for gen, ref in zip(generated, references):
            score = self.compute(gen, ref)
            all_scores.append(score)

        # Average scores
        avg_scores = {
            "precision": np.mean([s["precision"] for s in all_scores]),
            "recall": np.mean([s["recall"] for s in all_scores]),
            "f1": np.mean([s["f1"] for s in all_scores]),
        }

        return avg_scores


class RadGraphEvaluator:
    """
    Comprehensive RadGraph-based evaluator.

    Provides detailed evaluation with:
    - Entity-level metrics
    - Label-specific metrics
    - Relation extraction metrics
    """

    def __init__(
        self,
        use_radgraph: bool = True,
        match_modes: List[str] = None,
    ):
        self.match_modes = match_modes or ["exact", "partial"]
        self.extractor = RadGraphExtractor(use_pretrained=use_radgraph)

        # Create F1 computer for each match mode
        self.f1_computers = {
            mode: RadGraphF1(match_mode=mode, use_radgraph=use_radgraph)
            for mode in self.match_modes
        }

    def evaluate(
        self,
        generated: str,
        reference: str,
    ) -> Dict[str, Any]:
        """
        Evaluate generated report.

        Args:
            generated: Generated report
            reference: Reference report

        Returns:
            Comprehensive evaluation results
        """
        results = {}

        # Compute F1 for each match mode
        for mode in self.match_modes:
            scores = self.f1_computers[mode].compute(generated, reference)
            results[f"f1_{mode}"] = scores["f1"]
            results[f"precision_{mode}"] = scores["precision"]
            results[f"recall_{mode}"] = scores["recall"]

        # Entity analysis
        gen_entities = self.extractor.extract(generated)
        ref_entities = self.extractor.extract(reference)

        results["entity_analysis"] = {
            "generated_count": len(gen_entities),
            "reference_count": len(ref_entities),
            "generated_labels": self._count_labels(gen_entities),
            "reference_labels": self._count_labels(ref_entities),
        }

        return results

    def _count_labels(self, entities: List[Entity]) -> Dict[str, int]:
        """Count entities by label."""
        counts = defaultdict(int)
        for e in entities:
            counts[e.label] += 1
        return dict(counts)

    def evaluate_batch(
        self,
        generated: List[str],
        references: List[str],
    ) -> Dict[str, Any]:
        """Evaluate batch of reports."""
        all_results = []

        for gen, ref in zip(generated, references):
            result = self.evaluate(gen, ref)
            all_results.append(result)

        # Aggregate results
        aggregated = {}
        for mode in self.match_modes:
            aggregated[f"f1_{mode}"] = np.mean([r[f"f1_{mode}"] for r in all_results])
            aggregated[f"precision_{mode}"] = np.mean([r[f"precision_{mode}"] for r in all_results])
            aggregated[f"recall_{mode}"] = np.mean([r[f"recall_{mode}"] for r in all_results])

        return aggregated
