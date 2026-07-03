# cici_compute.py - Cognitive Interaction Conflict Index computation
# Conceptual demo: formula adapted, not the exact implementation.

import math
from typing import List, Optional


def compute_cici(prior_dist: List[float],
                 posterior_dist: Optional[List[float]] = None,
                 method: str = "competitive_ratio") -> float:
    """
    Compute the Cognitive Interaction Conflict Index (CICI).

    CICI estimates posterior cognitive conflict: the degree to which
    multiple plausible mental-state explanations compete for support.
    It is NOT a measure of intrinsic task complexity, but rather an
    operational indicator of required reasoning effort.

    Args:
        prior_dist: diagnostic prior over candidate answers.
        posterior_dist: posterior after lightweight BIP (if available).
        method: "competitive_ratio" (default) or "entropy_gap".

    Returns:
        float in [0, 1]; higher values indicate greater conflict.
    """
    n = len(prior_dist)
    if n < 2:
        return 0.0

    if method == "competitive_ratio":
        return _competitive_ratio(prior_dist, posterior_dist)
    elif method == "entropy_gap":
        return _entropy_gap(prior_dist, posterior_dist)
    else:
        raise ValueError(f"Unknown CICI method: {method}")


def _competitive_ratio(prior: List[float],
                       posterior: Optional[List[float]] = None) -> float:
    """
    Competitive ratio: 1 - (p1/p2) where p1, p2 are the top two values.
    When the top two hypotheses are nearly tied, CICI is high.
    This isolates the conflict between the two most plausible beliefs,
    which is the signature of recursive ambiguity.
    """
    dist = posterior if posterior is not None else prior
    sorted_probs = sorted(dist, reverse=True)
    p1, p2 = sorted_probs[0], sorted_probs[1] if len(sorted_probs) > 1 else 0.0
    if p1 < 1e-8:
        return 0.0
    ratio = p2 / p1
    return 1.0 - ratio


def _entropy_gap(prior: List[float],
                 posterior: Optional[List[float]] = None) -> float:
    """
    Entropy gap: normalised difference between uniform entropy and
    actual entropy. Lower entropy after BIP means less conflict.
    """
    dist = posterior if posterior is not None else prior
    n = len(dist)
    max_entropy = math.log(n)
    if max_entropy < 1e-8:
        return 0.0
    eps = 1e-10
    actual_entropy = -sum(p * math.log(p + eps) for p in dist if p > 0)
    return actual_entropy / max_entropy


def classify_conflict(cici_value: float, threshold: float = 0.45) -> str:
    """Classify an instance as low-conflict or high-conflict based on CICI."""
    return "high_conflict" if cici_value > threshold else "low_conflict"


def routing_decision(cici_value: float, threshold: float = 0.45) -> str:
    """Determine routing: 'deconstruct' (low CICI) or 'debate' (high CICI)."""
    return "debate" if cici_value > threshold else "deconstruct"
