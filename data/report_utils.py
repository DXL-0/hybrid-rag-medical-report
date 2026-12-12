"""
Report text utilities for Hybrid-RAG Medical Report Generation.

Provides functions for:
- Report cleaning and normalization
- Section extraction (findings, impression)
- Tokenization and detokenization
"""

import re
from typing import Dict, List, Optional, Tuple


def clean_report(text: str) -> str:
    """
    Clean and normalize radiology report text.

    Args:
        text: Raw report text

    Returns:
        Cleaned report text
    """
    if not text:
        return ""

    # Remove common header patterns
    patterns_to_remove = [
        r"FINAL REPORT\s*",
        r" dictated by:.*",
        r" electronically signed by:.*",
        r" approved by:.*",
    ]

    for pattern in patterns_to_remove:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Fix common typos
    typo_corrections = {
        "w/no": "with no",
        "w/": "with ",
        "w/o": "without",
        "r/o": "rule out",
        "c/w": "consistent with",
    }
    for typo, correction in typo_corrections.items():
        text = text.replace(typo, correction)

    # Remove excessive punctuation
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\*{2,}", "", text)

    return text.strip()


def extract_findings(report: str) -> str:
    """
    Extract findings section from radiology report.

    Args:
        report: Full report text

    Returns:
        Findings section text
    """
    # Common patterns for findings section
    patterns = [
        r"(?:^|\n)\s*(?:FINDINGS?|OBSERVATION)\s*:?\s*(.*?)(?=\n\s*(?:IMPRESSION|CONCLUSION|SUMMARY|COMPARISON|$))",
        r"(?:^|\n)\s*(?:FINDINGS?|OBSERVATION)\s*:?\s*(.*)",
    ]

    for pattern in patterns:
        match = re.search(pattern, report, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()

    # If no findings section found, return the first paragraph
    paragraphs = report.split("\n\n")
    if paragraphs:
        return paragraphs[0].strip()

    return report


def extract_impression(report: str) -> str:
    """
    Extract impression/conclusion section from radiology report.

    Args:
        report: Full report text

    Returns:
        Impression section text
    """
    # Common patterns for impression section
    patterns = [
        r"(?:^|\n)\s*(?:IMPRESSION|CONCLUSION|SUMMARY|DIAGNOSIS)\s*:?\s*(.*?)(?=\n\s*(?:RECOMMENDATION|FINDINGS|$))",
        r"(?:^|\n)\s*(?:IMPRESSION|CONCLUSION|SUMMARY|DIAGNOSIS)\s*:?\s*(.*)",
    ]

    for pattern in patterns:
        match = re.search(pattern, report, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()

    return ""


def extract_all_sections(report: str) -> Dict[str, str]:
    """
    Extract all structured sections from radiology report.

    Args:
        report: Full report text

    Returns:
        Dictionary with section names as keys
    """
    sections = {}

    section_patterns = {
        "indication": [
            r"(?:INDICATION|CLINICAL INFORMATION|HISTORY|REASON)\s*:?\s*(.*?)(?=\n\s*(?:FINDINGS|IMPRESSION|COMPARISON|$))"
        ],
        "comparison": [
            r"(?:COMPARISON|PRIOR)\s*:?\s*(.*?)(?=\n\s*(?:FINDINGS|IMPRESSION|INDICATION|$))"
        ],
        "technique": [
            r"(?:TECHNIQUE|PROCEDURE)\s*:?\s*(.*?)(?=\n\s*(?:FINDINGS|IMPRESSION|COMPARISON|$))"
        ],
        "findings": [
            r"(?:FINDINGS?|OBSERVATION)\s*:?\s*(.*?)(?=\n\s*(?:IMPRESSION|CONCLUSION|COMPARISON|$))"
        ],
        "impression": [
            r"(?:IMPRESSION|CONCLUSION|SUMMARY|DIAGNOSIS)\s*:?\s*(.*?)(?=\n\s*(?:RECOMMENDATION|ADVICE|$))"
        ],
        "recommendation": [
            r"(?:RECOMMENDATION|ADVICE|SUGGESTION)\s*:?\s*(.*)"
        ],
    }

    for section, patterns in section_patterns.items():
        for pattern in patterns:
            match = re.search(pattern, report, re.IGNORECASE | re.DOTALL)
            if match:
                sections[section] = match.group(1).strip()
                break
        else:
            sections[section] = ""

    return sections


def tokenize_report(
    text: str,
    lowercase: bool = True,
    remove_punctuation: bool = False,
) -> List[str]:
    """
    Tokenize radiology report into words.

    Args:
        text: Report text
        lowercase: Whether to lowercase tokens
        remove_punctuation: Whether to remove punctuation

    Returns:
        List of tokens
    """
    if not text:
        return []

    # Lowercase if needed
    if lowercase:
        text = text.lower()

    # Remove punctuation if needed
    if remove_punctuation:
        text = re.sub(r"[^\w\s]", " ", text)

    # Tokenize
    tokens = text.split()

    # Remove empty tokens
    tokens = [t for t in tokens if t.strip()]

    return tokens


def detokenize_report(tokens: List[str]) -> str:
    """
    Convert tokens back to text.

    Args:
        tokens: List of tokens

    Returns:
        Detokenized text
    """
    if not tokens:
        return ""

    text = " ".join(tokens)

    # Fix spacing around punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"([.,!?;:])([A-Za-z])", r"\1 \2", text)

    # Fix spacing around parentheses
    text = re.sub(r"\s*\(\s*", " (", text)
    text = re.sub(r"\s*\)\s*", ") ", text)

    # Fix spacing around quotes
    text = re.sub(r'"\s+', '"', text)
    text = re.sub(r'\s+"', '"', text)

    return text.strip()


def extract_entities(text: str) -> List[Dict[str, str]]:
    """
    Extract medical entities from report text.

    This is a simple pattern-based extraction.
    For better results, use RadGraph or other NER tools.

    Args:
        text: Report text

    Returns:
        List of entity dictionaries
    """
    entities = []

    # Common medical entity patterns
    patterns = {
        "anatomy": [
            r"\b(?:right|left|bilateral)\s+(?:lung|cardiac|pleural|heart|chest)\b",
            r"\b(?:lung|heart|spine|rib|diaphragm|mediastinum)\b",
        ],
        "finding": [
            r"\b(?:opacity|effusion|consolidation|infiltrate|mass|nodule|cardiomegaly)\b",
            r"\b(?:pneumothorax|edema|atelectasis|fracture|pneumonia)\b",
        ],
        "severity": [
            r"\b(?:mild|moderate|severe|minimal|significant)\b",
        ],
        "location": [
            r"\b(?:right|left|bilateral|upper|lower|middle|anterior|posterior)\b",
        ],
    }

    for entity_type, type_patterns in patterns.items():
        for pattern in type_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append({
                    "text": match.group(),
                    "type": entity_type,
                    "start": match.start(),
                    "end": match.end(),
                })

    # Remove duplicates and sort by position
    seen = set()
    unique_entities = []
    for entity in sorted(entities, key=lambda x: x["start"]):
        key = (entity["text"], entity["type"])
        if key not in seen:
            seen.add(key)
            unique_entities.append(entity)

    return unique_entities


def normalize_report_length(
    text: str,
    max_words: int = 200,
    min_words: int = 20,
) -> str:
    """
    Normalize report length to a target range.

    Args:
        text: Report text
        max_words: Maximum number of words
        min_words: Minimum number of words

    Returns:
        Normalized report text
    """
    words = text.split()

    if len(words) > max_words:
        # Truncate to max_words
        return " ".join(words[:max_words])

    if len(words) < min_words:
        # Pad with placeholder (not recommended for production)
        logger = get_logger(__name__)
        logger.warning(f"Report too short ({len(words)} words): {text}")

    return text


# Sentence splitting utilities
def split_sentences(text: str) -> List[str]:
    """
    Split report into sentences.

    Args:
        text: Report text

    Returns:
        List of sentences
    """
    # Split on sentence-ending punctuation
    sentences = re.split(r"(?<=[.!?])\s+", text)

    # Filter empty sentences
    sentences = [s.strip() for s in sentences if s.strip()]

    return sentences


def merge_short_sentences(
    sentences: List[str],
    min_words: int = 5,
) -> List[str]:
    """
    Merge sentences that are too short.

    Args:
        sentences: List of sentences
        min_words: Minimum words per sentence

    Returns:
        Merged sentences
    """
    if not sentences:
        return []

    merged = []
    current = sentences[0]

    for sentence in sentences[1:]:
        current_words = len(current.split())
        sentence_words = len(sentence.split())

        if current_words < min_words:
            current = current + " " + sentence
        else:
            merged.append(current)
            current = sentence

    # Add last sentence
    if current:
        merged.append(current)

    return merged
