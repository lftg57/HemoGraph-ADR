from collections import Counter
from math import fsum, isclose
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from protocol import BAND, THRESHOLD

Vector = NDArray[np.float64]


def concordance(labels: Vector, probabilities: Vector) -> float | None:
    positive = sorted(float(p) for y, p in zip(labels, probabilities, strict=True) if y == 1)
    negative = sorted(float(p) for y, p in zip(labels, probabilities, strict=True) if y == 0)
    if not positive or not negative:
        return None
    wins = 0
    ties = 0
    start = end = 0
    for score in positive:
        while start < len(negative) and negative[start] < score:
            start += 1
        end = max(start, end)
        while end < len(negative) and negative[end] == score:
            end += 1
        wins += start
        ties += end - start
    return (2 * wins + ties) / (2 * len(positive) * len(negative))


def close(observed: float | None, expected: float | None, field: str) -> None:
    if expected is None or observed is None:
        if expected is not observed:
            raise ArithmeticError(f"Undefined denominator for {field}")
    elif not isclose(observed, expected, abs_tol=1e-10, rel_tol=1e-9):
        raise ArithmeticError(f"Inconsistent aggregate for {field}")


def reconcile_rates(labels: Vector, probabilities: Vector, report: dict[str, Any]) -> None:
    decisions = Counter(
        (bool(y), bool(score > THRESHOLD)) for y, score in zip(labels, probabilities, strict=True)
    )
    hits = decisions[True, True]
    misses = decisions[True, False]
    negatives = decisions[False, False]
    false = decisions[False, True]
    n = len(labels)
    checks = {"tp": hits, "fp": false, "tn": negatives, "fn": misses}
    for field, expected in checks.items():
        if report[field] != expected:
            raise ArithmeticError("Discordant event table")
    ratios = {
        "ppv": (hits, hits + false),
        "npv": (negatives, negatives + misses),
        "sensitivity": (hits, hits + misses),
        "specificity": (negatives, negatives + false),
        "prevalence": (hits + misses, n),
        "alerts_per_100": (100 * (hits + false), n),
    }
    for metric, (numerator, denominator) in ratios.items():
        close(report[metric], numerator / denominator if denominator else None, metric)
    net = (hits * (1 - THRESHOLD) - false * THRESHOLD) / (n * (1 - THRESHOLD))
    close(report["net_benefit"], net, "net benefit")
    abstentions = sum(1 for score in probabilities if BAND[0] <= score <= BAND[1])
    if report["abstentions"] != abstentions:
        raise ArithmeticError("Indeterminate band count differs")


def reconcile_bins(
    labels: Vector, probabilities: Vector, report: dict[str, Any], bins: int
) -> None:
    points = report["points"]
    if sum(point["n"] for point in points) != len(labels):
        raise ArithmeticError("Missing calibration mass")
    keyed = {point["bin"]: point for point in points}
    if len(keyed) != len(points):
        raise ArithmeticError("Repeated calibration point")
    counts = [0] * bins
    positive = [0] * bins
    sums = [0.0] * bins
    errors = []
    for label, score in zip(labels, probabilities, strict=True):
        j = min(int(float(score) * bins), bins - 1)
        counts[j] += 1
        positive[j] += int(label)
        sums[j] += float(score)
        errors.append((float(label) - float(score)) ** 2)
    deviation = 0.0
    for i, count in enumerate(counts):
        if not count:
            if i in keyed:
                raise ArithmeticError("Empty bin appears in calibration table")
            continue
        point = keyed[i]
        if point["n"] != count:
            raise ArithmeticError("Bin membership mismatch")
        close(point["mean"], sums[i] / count, "mean score")
        close(point["observed"], positive[i] / count, "observed prevalence")
        deviation += abs(positive[i] - sums[i])
    close(report["ece"], deviation / len(labels), "calibration error")
    close(report["brier"], fsum(errors) / len(labels), "Brier score")


def verify_summary(
    labels: Vector,
    probabilities: Vector,
    clusters: Sequence[int],
    report: dict[str, Any],
    bins: int,
) -> None:
    if len(labels) != len(clusters) or report["n"] != len(labels):
        raise ArithmeticError("Unexpected limb count")
    if report["patients"] != len(set(clusters)):
        raise ArithmeticError("Unexpected patient count")
    reconcile_rates(labels, probabilities, report)
    reconcile_bins(labels, probabilities, report, bins)
    expected = concordance(labels, probabilities)
    interval = report["auroc"]
    if interval is None:
        close(None, expected, "AUROC")
        return
    close(interval["estimate"], expected, "AUROC")
    if not 0 <= interval["lower"] <= interval["upper"] <= 1:
        raise ArithmeticError("Invalid AUROC limits")
    if not 0 < interval["usable"] <= interval["requested"]:
        raise ArithmeticError("Invalid bootstrap denominator")
