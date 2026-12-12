from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Sequence

import numpy as np
from scipy.stats import wilcoxon

from duplex import ZONES, Group, quantity
from evidence import ClusterPlan, Vector, auc, ratio
from protocol import RESAMPLES


class Arm(StrEnum):
    REPORT = "report"
    MAP = "map"
    DIAGRAM = "diagram"
    MODEL = "model"


class Profession(StrEnum):
    SCIENTIST = "scientist"
    SURGEON = "surgeon"


@dataclass(frozen=True)
class Reading:
    case: int
    patient: int
    reader: int
    role: Profession
    arm: Arm
    day: int
    involved: frozenset[Group]
    selection: Group | None
    probability: float
    minutes: float
    confidence: float

    def __post_init__(self) -> None:
        if not self.involved.issubset(ZONES):
            raise ValueError("Unexpected reference territory")
        if self.selection is not None and self.selection not in ZONES:
            raise ValueError("Unexpected reader territory")
        quantity(self.probability, 1)
        quantity(self.confidence, 1)
        if not quantity(self.minutes):
            raise ValueError("Positive reading time required")
        if min(self.day, self.case, self.patient, self.reader) < 0:
            raise ValueError("Negative study index")

    @property
    def correct(self) -> bool:
        if not self.involved:
            return self.selection is None
        return self.selection in self.involved

    @property
    def category(self) -> int:
        return 0 if self.selection is None else ZONES.index(self.selection) + 1


def fleiss(ratings: Vector) -> float | None:
    if ratings.ndim != 2 or ratings.shape[1] < 2 or not ratings.size:
        raise ValueError("Need crossed ratings")
    if np.any(ratings < 0) or not np.equal(ratings, ratings.astype(int)).all():
        raise ValueError("Rating categories must be nonnegative integers")
    n, k = ratings.shape
    categories = np.unique(ratings)
    counts = np.stack([(ratings == value).sum(1) for value in categories], axis=1)
    observed = float((counts * (counts - 1)).sum() / (n * k * (k - 1)))
    expected = float(((counts.sum(0) / (n * k)) ** 2).sum())
    return ratio(observed - expected, 1 - expected)


def cohen(first: Vector, second: Vector) -> float | None:
    if first.shape != second.shape or first.ndim != 1 or not first.size:
        raise ValueError("Two matched sets of ratings required")
    levels = np.union1d(first, second)
    observed = float(np.mean(first == second))
    expected = sum(float(np.mean(first == k) * np.mean(second == k)) for k in levels)
    return ratio(observed - expected, 1 - expected)


@dataclass(frozen=True)
class Panel:
    cases: tuple[int, ...]
    patients: tuple[int, ...]
    readers: tuple[int, ...]
    labels: Vector
    arms: dict[Arm, list[list[Reading]]]
    order_counts: dict[str, int]


def panel(records: Sequence[Reading], strict: bool = True) -> Panel:
    truth: dict[int, tuple[int, frozenset[Group]]] = {}
    roles: dict[int, Profession] = {}
    grouped: dict[tuple[int, int], dict[Arm, Reading]] = defaultdict(dict)
    arms = set()
    for r in records:
        info = r.patient, r.involved
        if truth.setdefault(r.case, info) != info:
            raise ValueError("Reference changed across readings")
        if roles.setdefault(r.reader, r.role) != r.role:
            raise ValueError("Reader profession changed")
        by_arm = grouped[r.case, r.reader]
        if r.arm in by_arm:
            raise ValueError("Repeated assessment")
        by_arm[r.arm] = r
        arms.add(r.arm)
    if not {Arm.REPORT, Arm.MAP} <= arms:
        raise ValueError("Report and assisted arms required")
    cases = tuple(sorted(truth))
    readers = tuple(sorted(roles))
    patients = tuple(truth[i][0] for i in cases)
    y = np.asarray([bool(truth[i][1]) for i in cases], dtype=float)
    if strict:
        if len(cases) != 240 or y.sum() != 120:
            raise ValueError("Reading sample differs from planned balance")
        if Counter(roles.values()) != {Profession.SCIENTIST: 6, Profession.SURGEON: 6}:
            raise ValueError("Professional composition differs from plan")
        if Arm.DIAGRAM not in arms:
            raise ValueError("Missing diagram condition in section 4.7")
    order: Counter[str] = Counter()
    for case in cases:
        for reader in readers:
            assessments = grouped[case, reader]
            if set(assessments) != arms:
                raise ValueError("Incomplete crossed design")
            timed = sorted((r.day, r.arm.value) for r in assessments.values() if r.arm != Arm.MODEL)
            for a, b in zip(timed, timed[1:]):
                if b[0] - a[0] < 14:
                    raise ValueError("Insufficient washout")
            order["-".join(name for _, name in timed)] += 1
    matrix = {arm: [[grouped[c, r][arm] for r in readers] for c in cases] for arm in sorted(arms)}
    return Panel(cases, patients, readers, y, matrix, dict(order))


def extract(matrix: list[list[Reading]], feature: str) -> Vector:
    return np.asarray([[getattr(r, feature) for r in row] for row in matrix], dtype=float)


def reading_summary(design: Panel, seed: int, repeats: int = RESAMPLES) -> dict[str, Any]:
    plan = ClusterPlan(design.patients, seed, repeats)
    metrics: dict[str, Any] = {}
    y = design.labels
    scores = {}
    times = {}
    for arm, grid in design.arms.items():
        probs = extract(grid, "probability")
        selections = extract(grid, "category")
        times[arm] = extract(grid, "minutes")
        scores[arm] = probs.mean(1)
        correct = extract(grid, "correct")
        accuracy = correct.mean(0)
        interval = plan.discrimination(y, scores[arm])
        per_reader = [auc(y, col) for col in probs.T]
        misses: Counter[str] = Counter()
        for row in grid:
            for read in row:
                if not read.correct:
                    misses.update(z.name for z in read.involved)
        metrics[arm.value] = {
            "auroc": asdict(interval),
            "mean_reader_auc": float(np.mean(per_reader)),
            "minutes": float(times[arm].mean()),
            "agreement": fleiss(selections),
            "binary_agreement": fleiss((selections > 0).astype(float)),
            "group_accuracy": float(accuracy.mean()),
            "confidence": float(extract(grid, "confidence").mean()),
            "missed_territories": dict(misses),
        }
    difference = plan.change(y, scores[Arm.MAP], scores[Arm.REPORT])
    time_delta = (times[Arm.MAP] - times[Arm.REPORT]).mean(1)
    p = float(wilcoxon(time_delta).pvalue) if np.any(time_delta) else 1.0
    baseline = metrics["report"]["agreement"]
    assisted = metrics["map"]["agreement"]
    agreement = None if baseline is None or assisted is None else assisted - baseline
    return {
        "arms": metrics,
        "orders": design.order_counts,
        "assisted_gain_pp": asdict(difference),
        "minutes_change": float(time_delta.mean()),
        "time_p": p,
        "kappa_change": agreement,
    }
