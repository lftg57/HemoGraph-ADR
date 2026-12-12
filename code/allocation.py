from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from disclosure import Minimum
from partition import Case, Cohort, by_cohort, folds
from protocol import Settings


@dataclass(frozen=True)
class Population:
    limbs: frozenset[tuple[int, int]]
    patients: frozenset[int]
    laboratories: frozenset[str]
    years: frozenset[int]

    @classmethod
    def collect(cls, cases: Sequence[Case]) -> "Population":
        limbs = frozenset(c.key for c in cases)
        patients = frozenset(c.cluster for c in cases)
        sites = frozenset(c.site for c in cases)
        years = frozenset(c.year for c in cases)
        if len(limbs) != len(cases):
            raise ValueError("Repeated limb in allocation")
        return cls(limbs, patients, sites, years)

    def compare(self, other: "Population") -> dict[str, int]:
        return {
            "shared_limbs": len(self.limbs & other.limbs),
            "shared_patients": len(self.patients & other.patients),
            "shared_sites": len(self.laboratories & other.laboratories),
            "shared_years": len(self.years & other.years),
        }

    def partitioned(self, left: "Population", right: "Population") -> None:
        if left.limbs & right.limbs or left.patients & right.patients:
            raise ValueError("Partitions share records")
        if (left.limbs | right.limbs) != self.limbs:
            raise ValueError("Partial limb assignment")
        if (left.patients | right.patients) != self.patients:
            raise ValueError("Partial patient assignment")


def label_balance(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any] | None:
    if not minimum.disclose(cases):
        return None
    counts = minimum.binary(cases, (c.target.involved for c in cases))
    patients: dict[int, bool] = defaultdict(bool)
    first: dict[int, Case] = {}
    for case in cases:
        patients[case.cluster] |= case.target.involved
        first.setdefault(case.cluster, case)
    patient_counts = minimum.binary(list(first.values()), patients.values())
    preliminary = [case for case in cases if case.target.preliminary is not None]
    raw = None
    if len(preliminary) == len(cases):
        raw = minimum.binary(cases, (bool(max(c.target.preliminary or (0,))) for c in cases))
    return {
        "limbs": len(cases),
        "patients": len(patients),
        "by_limb": counts,
        "by_patient": patient_counts,
        "preliminary": raw,
    }


def contrast_balance(
    left: Sequence[Case], right: Sequence[Case], minimum: Minimum
) -> dict[str, Any]:
    training = label_balance(left, minimum)
    held = label_balance(right, minimum)
    change = None
    if training and held and training["by_limb"] and held["by_limb"]:
        reference = training["by_limb"]["yes"] / len(left)
        target = held["by_limb"]["yes"] / len(right)
        change = 100 * (target - reference)
    return {"training": training, "held": held, "prevalence_change_pp": change}


def fold_plan(cases: Sequence[Case], cfg: Settings, minimum: Minimum) -> list[dict[str, Any]]:
    population = Population.collect(cases)
    validation: Counter[int] = Counter()
    training: Counter[int] = Counter()
    result = []
    for index, (train, held) in enumerate(folds(cases, cfg.folds, cfg.seed), 1):
        left = Population.collect(train)
        right = Population.collect(held)
        population.partitioned(left, right)
        validation.update(right.patients)
        training.update(left.patients)
        data = contrast_balance(train, held, minimum)
        data["fold"] = index
        data["sites_in_both"] = len(left.laboratories & right.laboratories)
        data["held_only_sites"] = len(right.laboratories - left.laboratories)
        data["training_only_sites"] = len(left.laboratories - right.laboratories)
        result.append(data)
    for patient in population.patients:
        if validation[patient] != 1:
            raise ArithmeticError("Patient does not have exactly one held-out assignment")
        if training[patient] != cfg.folds - 1:
            raise ArithmeticError("Patient training assignment count differs")
    return result


def split_review(groups: dict[Cohort, list[Case]]) -> dict[str, Any]:
    samples = {name: Population.collect(cases) for name, cases in groups.items()}
    keys = sorted(samples)
    result = {}
    for index, key in enumerate(keys):
        for other in keys[index + 1 :]:
            common = samples[key].compare(samples[other])
            if common["shared_patients"] or common["shared_limbs"]:
                raise ValueError("Overlap between reserved populations")
            if {key, other} == {Cohort.DEVELOPMENT, Cohort.EXTERNAL} and common["shared_sites"]:
                raise ValueError("External site present in development")
            if {key, other} == {Cohort.DEVELOPMENT, Cohort.TEMPORAL} and common["shared_years"]:
                raise ValueError("Temporal overlap with development")
            result[f"{key.value}_{other.value}"] = common
    return result


def calibration_coverage(groups: dict[Cohort, list[Case]], minimum: Minimum) -> dict[str, Any]:
    local = groups.get(Cohort.LOCAL, [])
    populations: dict[str, list[Case]] = defaultdict(list)
    for case in local:
        populations[case.site].append(case)
    sites = {case.site for key, rows in groups.items() if key != Cohort.LOCAL for case in rows}
    result: dict[str, Any] = {}
    for site in sorted(sites):
        reserved = populations[site]
        if not reserved:
            result[site] = {"reserved": False}
            continue
        if not minimum.disclose(reserved):
            result[site] = None
            continue
        result[site] = {
            "reserved": True,
            "balance": label_balance(reserved, minimum),
            "both_classes": len({c.target.involved for c in reserved}) == 2,
        }
    return result


def allocation_review(cases: Sequence[Case], cfg: Settings, minimum: Minimum) -> dict[str, Any]:
    groups = by_cohort(cases)
    overlap = split_review(groups)
    development = groups.get(Cohort.DEVELOPMENT, [])
    assignments = None
    if minimum.disclose(development):
        assignments = fold_plan(development, cfg, minimum)
    return {
        "overlap": overlap,
        "folds": assignments,
        "calibration": calibration_coverage(groups, minimum),
        "balance": {k.value: label_balance(group, minimum) for k, group in groups.items()},
    }
