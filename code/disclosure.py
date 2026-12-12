from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from duplex import ZONES, Group, Relation
from partition import SEVERITY, Case, Cohort, by_cohort
from protocol import Settings


@dataclass(frozen=True)
class Minimum:
    patients: int

    def __post_init__(self) -> None:
        if type(self.patients) is not int or self.patients < 2:
            raise ValueError("Minimum patient count must exceed one")

    def support(self, cases: Sequence[Case]) -> int:
        return len({c.cluster for c in cases})

    def disclose(self, cases: Sequence[Case]) -> bool:
        return self.support(cases) >= self.patients

    def distribution(
        self, cases: Sequence[Case], categories: Sequence[str], levels: Sequence[str]
    ) -> dict[str, int] | None:
        if len(cases) != len(categories):
            raise ValueError("Observation and category counts differ")
        if len(set(levels)) != len(levels):
            raise ValueError("Duplicate category label")
        membership: dict[str, set[int]] = defaultdict(set)
        for case, category in zip(cases, categories, strict=True):
            if category not in levels:
                raise ValueError("Category outside the reporting vocabulary")
            membership[category].add(case.cluster)
        if any(len(group) < self.patients for group in membership.values()):
            return None
        counts = Counter(categories)
        return {level: counts[level] for level in levels}

    def binary(self, cases: Sequence[Case], flags: Iterable[bool]) -> dict[str, int] | None:
        labels = ["yes" if value else "no" for value in flags]
        return self.distribution(cases, labels, ("yes", "no"))

    def strata(self, cases: Sequence[Case], names: Sequence[str]) -> dict[str, Any] | None:
        if not self.disclose(cases):
            return None
        subsets: dict[str, list[Case]] = defaultdict(list)
        for case, name in zip(cases, names, strict=True):
            subsets[name].append(case)
        if any(not self.disclose(subset) for subset in subsets.values()):
            return None
        output = {}
        for key, subset in sorted(subsets.items()):
            output[key] = {"patients": self.support(subset), "limbs": len(subset)}
        return output


def patterns(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any]:
    patients: dict[int, list[Case]] = defaultdict(list)
    for case in cases:
        patients[case.cluster].append(case)
    resolution = ("laboratory", "year", "month", "severity", "laterality", "coverage")
    histograms: dict[str, Counter[tuple[Any, ...]]] = {name: Counter() for name in resolution}
    for group in patients.values():
        signatures = []
        for case in group:
            observed = sum(n.observed for n in case.graph.nodes)
            signatures.append(
                (case.site, case.year, case.month, case.severity, case.limb, observed)
            )
        for depth, name in enumerate(resolution, 1):
            signature = tuple(sorted({s[:depth] for s in signatures}))
            histograms[name][signature] += 1
    result = {}
    for name, histogram in histograms.items():
        counts = list(histogram.values())
        if sum(counts) != len(patients):
            raise ArithmeticError("Patient counts changed during grouping")
        risk = sum(n for n in counts if n < minimum.patients)
        result[name] = {
            "groups": len(counts),
            "singletons": counts.count(1),
            "patients_in_small_groups": risk,
            "fraction": risk / len(patients),
        }
    return result


def zone_status(case: Case, zone: Group) -> str:
    nodes = [node for node in case.graph.nodes if node.group == zone]
    if not nodes:
        return "absent"
    if not any(n.observed for n in nodes):
        return "unmeasured"
    if not any(n.reflux is not None and n.diameter is not None for n in nodes):
        return "partial"
    return "paired"


def availability(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any]:
    result = {}
    for zone in ZONES:
        labels = [zone_status(case, zone) for case in cases]
        result[zone.name] = minimum.distribution(
            cases, labels, ("absent", "unmeasured", "partial", "paired")
        )
    return result


def connectivity(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any]:
    output = {}
    for relation in Relation:
        values = []
        for case in cases:
            states = [edge.observed for edge in case.graph.links if edge.kind == relation]
            if not states:
                values.append("absent")
            elif all(states):
                values.append("observed")
            elif any(states):
                values.append("partial")
            else:
                values.append("unobserved")
        output[relation.name] = minimum.distribution(
            cases, values, ("absent", "observed", "partial", "unobserved")
        )
    return output


def input_fields(cases: Sequence[Case], minimum: Minimum, cfg: Settings) -> dict[str, Any]:
    return {
        "tokens_present": minimum.binary(cases, (bool(c.tokens) for c in cases)),
        "token_truncation": minimum.binary(cases, (len(c.tokens) > cfg.text_length for c in cases)),
        "token_out_of_range": minimum.binary(
            cases, (max(c.tokens, default=0) >= cfg.vocabulary for c in cases)
        ),
        "consensus": minimum.binary(cases, (c.consensus is not None for c in cases)),
        "preliminary": minimum.binary(cases, (c.target.preliminary is not None for c in cases)),
        "review_count": minimum.distribution(
            cases, [str(len(c.target.readers)) for c in cases], ("0", "2", "3")
        ),
        "no_observed_nodes": minimum.binary(
            cases, (not any(n.observed for n in c.graph.nodes) for c in cases)
        ),
        "no_observed_links": minimum.binary(
            cases, (not any(e.observed for e in c.graph.links) for c in cases)
        ),
    }


def patient_balance(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any]:
    grouped: dict[int, list[Case]] = defaultdict(list)
    for case in cases:
        grouped[case.cluster].append(case)
    first = []
    laterality = []
    discrepancy = []
    for pair in grouped.values():
        first.append(pair[0])
        laterality.append("bilateral" if len(pair) == 2 else "single")
        if len(pair) == 1:
            discrepancy.append("single")
        elif pair[0].target.involved == pair[1].target.involved:
            discrepancy.append("same")
        else:
            discrepancy.append("different")
    return {
        "limbs_per_patient": minimum.distribution(first, laterality, ("single", "bilateral")),
        "bilateral_involvement": minimum.distribution(
            first, discrepancy, ("single", "same", "different")
        ),
    }


def intake_summary(cases: Sequence[Case], minimum: Minimum, cfg: Settings) -> dict[str, Any]:
    if not minimum.disclose(cases):
        raise ValueError("Insufficient independent records for intake review")
    sites = [c.site for c in cases]
    severity = [c.severity for c in cases]
    years = [str(c.year) for c in cases]
    return {
        "patients": minimum.support(cases),
        "limbs": len(cases),
        "sites": minimum.strata(cases, sites),
        "severity": minimum.distribution(cases, severity, SEVERITY),
        "years": minimum.strata(cases, years),
        "laterality": patient_balance(cases, minimum),
        "measurements": availability(cases, minimum),
        "relations": connectivity(cases, minimum),
        "fields": input_fields(cases, minimum, cfg),
        "grouping_risk": patterns(cases, minimum),
    }


def intake_report(cases: Sequence[Case], threshold: int, cfg: Settings) -> dict[str, Any]:
    groups = by_cohort(cases)
    minimum = Minimum(threshold)
    output: dict[str, Any] = {}
    for group in Cohort:
        if group not in groups:
            continue
        selected = groups[group]
        if not minimum.disclose(selected):
            output[group.value] = None
            continue
        output[group.value] = intake_summary(selected, minimum, cfg)
    return {"minimum_patients": threshold, "cohorts": output}
