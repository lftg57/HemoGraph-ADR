from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterator, Sequence

from sklearn.model_selection import StratifiedGroupKFold

from duplex import Anatomy, Reference, fields, flag, integer, rows


class Cohort(StrEnum):
    DEVELOPMENT = "development"
    TEMPORAL = "temporal"
    EXTERNAL = "external"
    SILENT = "silent"
    LOCAL = "calibration"


SITES = frozenset("ABCDE")
SEVERITY = ("C4a", "C4b", "C5", "C6")
EXCLUSIONS = ("prior_operation", "acute_dvt", "nonvenous", "incomplete_calf")


@dataclass(frozen=True)
class Case:
    cluster: int
    limb: int
    site: str
    year: int
    month: int
    cohort: Cohort
    severity: str
    graph: Anatomy
    target: Reference
    tokens: tuple[int, ...]
    consensus: float | None

    @property
    def key(self) -> tuple[int, int]:
        return self.cluster, self.limb

    def check_period(self) -> None:
        if not 1 <= self.month <= 12 or not 1 <= self.year <= 9999:
            raise ValueError("Invalid duplex period")
        if self.severity not in SEVERITY:
            raise ValueError("Ineligible severity")
        if self.site not in SITES | {"F"}:
            raise ValueError("Unknown laboratory")
        if self.cohort == Cohort.EXTERNAL and self.site != "F":
            raise ValueError("External cohort reserved for F")
        if self.cohort == Cohort.DEVELOPMENT:
            if self.site not in SITES or not 2017 <= self.year <= 2025 or self.year == 2024:
                raise ValueError("Development site or period mismatch")
        if self.cohort == Cohort.TEMPORAL and (self.year != 2024 or self.site not in SITES):
            raise ValueError("Invalid temporal holdout")
        if self.cohort == Cohort.SILENT:
            if self.site not in ("A", "C", "F") or self.year != 2026 or not 3 <= self.month <= 9:
                raise ValueError("Outside silent window")

    @classmethod
    def parse(cls, row: dict[str, Any]) -> "Case":
        fields(
            row,
            "cluster limb site year month cohort severity anatomy reference",
            "tokens consensus exclusions",
        )
        if exclusions(row.get("exclusions", {})):
            raise ValueError("Excluded record in analytical input")
        month = integer(row["month"], 12)
        tokens = tuple(integer(t, 2**31 - 1) for t in row.get("tokens", []))
        if 0 in tokens:
            raise ValueError("Zero reserved for padding")
        from duplex import quantity

        consensus = quantity(row["consensus"], 1) if "consensus" in row else None
        result = cls(
            integer(row["cluster"], 2**63 - 1),
            integer(row["limb"], 1),
            row["site"],
            integer(row["year"], 9999),
            month,
            Cohort(row["cohort"]),
            row["severity"],
            Anatomy.parse(row["anatomy"]),
            Reference.parse(row["reference"]),
            tokens,
            consensus,
        )
        result.check_period()
        return result


def exclusions(row: dict[str, Any]) -> tuple[str, ...]:
    if set(row) - set(EXCLUSIONS):
        raise ValueError("Unexpected screening reason")
    return tuple(k for k in EXCLUSIONS if flag(row.get(k, False)))


def screening(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in records:
        reasons = exclusions(row)
        counts["screened"] += 1
        if not reasons:
            counts["eligible"] += 1
        else:
            counts[reasons[0]] += 1
            counts["overlap"] += int(len(reasons) > 1)
    return dict(counts)


def validate(cases: Sequence[Case]) -> None:
    seen = set()
    allocation: dict[int, tuple[Cohort, str]] = {}
    for case in cases:
        case.check_period()
        if case.key in seen:
            raise ValueError("Repeated limb")
        seen.add(case.key)
        group = case.cohort, case.site
        if allocation.setdefault(case.cluster, group) != group:
            raise ValueError("Cluster crosses site or cohort")
    if not seen:
        raise ValueError("No records")


def archive(path: Path) -> list[Case]:
    records = []
    for index, row in enumerate(rows(path), 1):
        try:
            records.append(Case.parse(row))
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError(f"Invalid analytical study {index}") from None
    validate(records)
    return records


def by_cohort(cases: Sequence[Case]) -> dict[Cohort, list[Case]]:
    validate(cases)
    grouped: dict[Cohort, list[Case]] = defaultdict(list)
    for case in cases:
        grouped[case.cohort].append(case)
    return dict(grouped)


def disjoint(train: Sequence[Case], test: Sequence[Case]) -> None:
    overlap = {c.cluster for c in train}.intersection(c.cluster for c in test)
    if overlap:
        raise ValueError("Shared patient across training and assessment")


def trainable(cases: Sequence[Case]) -> None:
    validate(cases)
    if any(c.cohort != Cohort.DEVELOPMENT for c in cases):
        raise ValueError("Only development studies may update model parameters")


def folds(cases: Sequence[Case], count: int, seed: int) -> Iterator[tuple[list[Case], list[Case]]]:
    trainable(cases)
    labels = [int(c.target.involved) for c in cases]
    groups = [c.cluster for c in cases]
    if len(set(groups)) < count or min(labels) == max(labels):
        raise ValueError("Insufficient independent cases or classes")
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    covered: set[int] = set()
    for fit, test in splitter.split(labels, labels, groups):
        left = [cases[i] for i in fit]
        right = [cases[i] for i in test]
        disjoint(left, right)
        if not right or len({c.target.involved for c in left}) != 2:
            raise ValueError("Unusable fold")
        if covered.intersection(test):
            raise ValueError("Repeated held-out index")
        covered.update(test)
        yield left, right
    if len(covered) != len(cases):
        raise ValueError("Incomplete out-of-fold coverage")
