"""RACC and Pearson correlation for five-trait LRGPR evaluation."""

from collections.abc import Mapping
from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike

TRAITS = ("O", "C", "E", "A", "N")
METRIC_NAMES = ("RACC", "PCC")

TraitMetrics = dict[str, dict[str, float]]


class SeedStatistics(TypedDict):
    mean: float
    sample_sd: float


def calculate_metrics(predictions: ArrayLike, targets: ArrayLike) -> TraitMetrics:
    """Return per-trait and macro RACC and PCC for aligned (N, 5) arrays.

    Rows must refer to the same samples in both arrays. Columns must be in
    OCEAN order. RACC is one minus mean absolute error, and macro metrics
    give each of the five traits equal weight.
    """
    scores = np.asarray(predictions, dtype=np.float64)
    labels = np.asarray(targets, dtype=np.float64)
    if (
        scores.ndim != 2
        or scores.shape[1] != len(TRAITS)
        or scores.shape != labels.shape
    ):
        raise ValueError("Predictions and targets must have matching (N, 5) shapes.")
    if scores.shape[0] < 2:
        raise ValueError("PCC requires at least two samples.")
    if not np.isfinite(scores).all() or not np.isfinite(labels).all():
        raise ValueError("Predictions and targets must contain finite values.")

    metrics: TraitMetrics = {}
    for index, trait in enumerate(TRAITS):
        trait_scores = scores[:, index]
        trait_labels = labels[:, index]
        if np.all(trait_scores == trait_scores[0]) or np.all(
            trait_labels == trait_labels[0]
        ):
            raise ValueError(
                f"PCC is undefined for trait {trait} with constant scores or labels."
            )

        racc = float(1.0 - np.mean(np.abs(trait_scores - trait_labels)))
        pcc = float(np.corrcoef(trait_scores, trait_labels)[0, 1])
        if not np.isfinite(racc) or not np.isfinite(pcc):
            raise ValueError(f"Non-finite metric for trait {trait}.")
        metrics[trait] = {"RACC": racc, "PCC": pcc}

    metrics["Macro"] = {
        name: float(np.mean([metrics[trait][name] for trait in TRAITS]))
        for name in METRIC_NAMES
    }
    return metrics


def summarize_seeds(
    metrics_by_seed: Mapping[int, TraitMetrics],
) -> dict[str, dict[str, SeedStatistics]]:
    """Summarize per-run metrics with equal seed weights and sample SD.

    Pass the output of calculate_metrics for each seed. Macro statistics
    are computed from the per-seed macro values. Sample SD uses the number
    of seeds minus one.
    """
    if len(metrics_by_seed) < 2:
        raise ValueError("Sample standard deviation requires at least two seeds.")

    summary: dict[str, dict[str, SeedStatistics]] = {}
    for trait in (*TRAITS, "Macro"):
        summary[trait] = {}
        for name in METRIC_NAMES:
            values = [metrics[trait][name] for metrics in metrics_by_seed.values()]
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {name} across seeds for {trait}.")
            summary[trait][name] = {
                "mean": float(np.mean(values)),
                "sample_sd": float(np.std(values, ddof=1)),
            }
    return summary
