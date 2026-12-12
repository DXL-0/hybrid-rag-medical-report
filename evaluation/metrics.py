"""
Evaluation Metrics for Hybrid-RAG Medical Report Generation.

Provides standard NLP metrics for report evaluation:
- BLEU: N-gram precision
- ROUGE: Recall-oriented metrics
- METEOR: Semantic similarity
- CIDEr: Consensus-based evaluation
"""

import math
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)


def compute_bleu(
    generated: str,
    reference: str,
    n_grams: Tuple[int] = (1, 2, 3, 4),
    smooth: bool = True,
) -> Dict[str, float]:
    """
    Compute BLEU scores.

    Args:
        generated: Generated text
        reference: Reference text
        n_grams: Tuple of n-gram sizes to compute
        smooth: Whether to apply smoothing

    Returns:
        Dictionary with BLEU scores
    """
    gen_tokens = generated.lower().split()
    ref_tokens = reference.lower().split()

    if not gen_tokens or not ref_tokens:
        return {f"bleu{n}": 0.0 for n in n_grams}

    scores = {}

    for n in n_grams:
        gen_ngrams = _get_ngrams(gen_tokens, n)
        ref_ngrams = _get_ngrams(ref_tokens, n)

        if not gen_ngrams or not ref_ngrams:
            scores[f"bleu{n}"] = 0.0
            continue

        # Count matches
        matches = 0
        for ngram, count in gen_ngrams.items():
            matches += min(count, ref_ngrams.get(ngram, 0))

        # Precision
        total_gen = sum(gen_ngrams.values())
        precision = matches / total_gen if total_gen > 0 else 0.0

        # Brevity penalty
        bp = 1.0
        if len(gen_tokens) < len(ref_tokens):
            bp = math.exp(1 - len(ref_tokens) / len(gen_tokens))

        scores[f"bleu{n}"] = bp * precision

    # Compute combined BLEU
    if len(n_grams) > 0:
        # Geometric mean of precisions
        precisions = [scores[f"bleu{n}"] for n in n_grams]
        if all(p > 0 for p in precisions):
            bp = 1.0
            if len(gen_tokens) < len(ref_tokens):
                bp = math.exp(1 - len(ref_tokens) / len(gen_tokens))
            scores["bleu"] = bp * math.exp(sum(math.log(p) for p in precisions) / len(precisions))
        else:
            scores["bleu"] = 0.0

    return scores


def _get_ngrams(tokens: List[str], n: int) -> Counter:
    """Get n-grams from token list."""
    ngrams = Counter()
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i + n])
        ngrams[ngram] += 1
    return ngrams


def compute_rouge(
    generated: str,
    reference: str,
    metrics: Tuple[str] = ("rouge1", "rouge2", "rougeL"),
) -> Dict[str, float]:
    """
    Compute ROUGE scores.

    Args:
        generated: Generated text
        reference: Reference text
        metrics: ROUGE variants to compute

    Returns:
        Dictionary with ROUGE scores
    """
    gen_tokens = generated.lower().split()
    ref_tokens = reference.lower().split()

    if not gen_tokens or not ref_tokens:
        return {m: 0.0 for m in metrics}

    scores = {}

    # ROUGE-1 (unigrams)
    if "rouge1" in metrics:
        gen_unigrams = set(gen_tokens)
        ref_unigrams = set(ref_tokens)
        overlap = len(gen_unigrams & ref_unigrams)

        precision = overlap / len(gen_unigrams) if gen_unigrams else 0.0
        recall = overlap / len(ref_unigrams) if ref_unigrams else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        scores["rouge1"] = f1
        scores["rouge1_precision"] = precision
        scores["rouge1_recall"] = recall

    # ROUGE-2 (bigrams)
    if "rouge2" in metrics:
        gen_bigrams = set(_get_ngrams(gen_tokens, 2).keys())
        ref_bigrams = set(_get_ngrams(ref_tokens, 2).keys())
        overlap = len(gen_bigrams & ref_bigrams)

        precision = overlap / len(gen_bigrams) if gen_bigrams else 0.0
        recall = overlap / len(ref_bigrams) if ref_bigrams else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        scores["rouge2"] = f1
        scores["rouge2_precision"] = precision
        scores["rouge2_recall"] = recall

    # ROUGE-L (longest common subsequence)
    if "rougeL" in metrics:
        lcs_len = _lcs_length(gen_tokens, ref_tokens)

        precision = lcs_len / len(gen_tokens) if gen_tokens else 0.0
        recall = lcs_len / len(ref_tokens) if ref_tokens else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        scores["rougeL"] = f1
        scores["rougeL_precision"] = precision
        scores["rougeL_recall"] = recall

    return scores


def _lcs_length(seq1: List, seq2: List) -> int:
    """Compute length of longest common subsequence."""
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    return dp[m][n]


def compute_meteor(
    generated: str,
    reference: str,
    alpha: float = 0.9,
    beta: float = 3.0,
    gamma: float = 0.5,
) -> Dict[str, float]:
    """
    Compute METEOR score.

    Args:
        generated: Generated text
        reference: Reference text
        alpha: Parameter for harmonic mean
        beta: Parameter for fragmentation penalty
        gamma: Parameter for penalty weight

    Returns:
        Dictionary with METEOR score
    """
    gen_tokens = generated.lower().split()
    ref_tokens = reference.lower().split()

    if not gen_tokens or not ref_tokens:
        return {"meteor": 0.0}

    # Find alignments (exact matches)
    matches = 0
    gen_matched = [False] * len(gen_tokens)
    ref_matched = [False] * len(ref_tokens)

    for i, gen_token in enumerate(gen_tokens):
        if gen_matched[i]:
            continue
        for j, ref_token in enumerate(ref_tokens):
            if ref_matched[j]:
                continue
            if gen_token == ref_token:
                matches += 1
                gen_matched[i] = True
                ref_matched[j] = True
                break

    if matches == 0:
        return {"meteor": 0.0}

    # Precision and recall
    precision = matches / len(gen_tokens)
    recall = matches / len(ref_tokens)

    # F-mean
    f_mean = precision * recall / (alpha * precision + (1 - alpha) * recall)

    # Fragmentation penalty
    chunks = _count_chunks(gen_matched, ref_matched)
    penalty = gamma * (chunks / matches) ** beta

    # METEOR score
    meteor = f_mean * (1 - penalty)

    return {
        "meteor": meteor,
        "precision": precision,
        "recall": recall,
        "matches": matches,
        "chunks": chunks,
    }


def _count_chunks(gen_matched: List[bool], ref_matched: List[bool]) -> int:
    """Count number of chunks (consecutive matches)."""
    chunks = 0
    prev_matched = False

    for matched in gen_matched:
        if matched and not prev_matched:
            chunks += 1
        prev_matched = matched

    return max(chunks, 1)


def compute_cider(
    generated: str,
    references: List[str],
    n_grams: int = 4,
) -> Dict[str, float]:
    """
    Compute CIDEr score (Consensus-based Image Description Evaluation).

    Args:
        generated: Generated text
        references: List of reference texts
        n_grams: Maximum n-gram size

    Returns:
        Dictionary with CIDEr score
    """
    if not references:
        return {"cider": 0.0}

    gen_tokens = generated.lower().split()

    if not gen_tokens:
        return {"cider": 0.0}

    # Compute n-gram TF-IDF scores
    scores = []

    for n in range(1, n_grams + 1):
        gen_ngrams = _get_ngrams(gen_tokens, n)

        # Document frequency for n-grams
        df = Counter()
        for ref in references:
            ref_tokens = ref.lower().split()
            ref_ngrams = set(_get_ngrams(ref_tokens, n).keys())
            for ngram in ref_ngrams:
                df[ngram] += 1

        # TF-IDF for generated
        gen_tfidf = {}
        for ngram, count in gen_ngrams.items():
            tf = count
            idf = math.log((len(references) + 1) / (df.get(ngram, 0) + 1))
            gen_tfidf[ngram] = tf * idf

        # Average TF-IDF similarity with references
        n_scores = []
        for ref in references:
            ref_tokens = ref.lower().split()
            ref_ngrams = _get_ngrams(ref_tokens, n)

            ref_tfidf = {}
            for ngram, count in ref_ngrams.items():
                tf = count
                idf = math.log((len(references) + 1) / (df.get(ngram, 0) + 1))
                ref_tfidf[ngram] = tf * idf

            # Cosine similarity
            all_ngrams = set(gen_tfidf.keys()) | set(ref_tfidf.keys())
            dot_product = sum(gen_tfidf.get(ng, 0) * ref_tfidf.get(ng, 0) for ng in all_ngrams)
            gen_norm = math.sqrt(sum(v ** 2 for v in gen_tfidf.values()))
            ref_norm = math.sqrt(sum(v ** 2 for v in ref_tfidf.values()))

            if gen_norm > 0 and ref_norm > 0:
                similarity = dot_product / (gen_norm * ref_norm)
            else:
                similarity = 0.0

            n_scores.append(similarity)

        scores.append(np.mean(n_scores))

    # Average across n-gram sizes
    cider = np.mean(scores) * 10  # Scale factor

    return {"cider": cider}


def compute_all_metrics(
    generated: str,
    reference: str,
    include_cider: bool = False,
) -> Dict[str, float]:
    """
    Compute all available metrics.

    Args:
        generated: Generated text
        reference: Reference text
        include_cider: Whether to compute CIDEr

    Returns:
        Dictionary with all metric scores
    """
    metrics = {}

    # BLEU
    bleu = compute_bleu(generated, reference)
    metrics.update(bleu)

    # ROUGE
    rouge = compute_rouge(generated, reference)
    metrics.update(rouge)

    # METEOR
    meteor = compute_meteor(generated, reference)
    metrics.update(meteor)

    # CIDEr (optional)
    if include_cider:
        cider = compute_cider(generated, [reference])
        metrics.update(cider)

    return metrics


def compute_batch_metrics(
    generated: List[str],
    references: List[str],
    include_cider: bool = False,
) -> Dict[str, float]:
    """
    Compute metrics for a batch of reports.

    Args:
        generated: List of generated reports
        references: List of reference reports
        include_cider: Whether to compute CIDEr

    Returns:
        Dictionary with average metric scores
    """
    all_metrics = []

    for gen, ref in zip(generated, references):
        metrics = compute_all_metrics(gen, ref, include_cider)
        all_metrics.append(metrics)

    # Average metrics
    avg_metrics = {}
    if not all_metrics:
        return avg_metrics

    # Collect all possible keys from all metrics
    all_keys = set()
    for m in all_metrics:
        all_keys.update(m.keys())

    for key in all_keys:
        # Get values for this key, skip None/missing values
        values = [m.get(key) for m in all_metrics if m.get(key) is not None]
        if values:
            avg_metrics[key] = np.mean(values)
            avg_metrics[f"{key}_std"] = np.std(values)

    return avg_metrics
