from collections import defaultdict
from typing import Any, Sequence

from agreement import reference_review
from alignment import alignment
from allocation import allocation_review
from disclosure import Minimum, intake_report
from fit import batches
from flow import pack
from partition import Case, by_cohort
from protocol import Settings, Variant
from topology import topology_summary


def structural_duplicates(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any]:
    signatures: dict[tuple[Any, ...], list[Case]] = defaultdict(list)
    for case in cases:
        nodes = case.graph.nodes
        links = tuple(sorted(case.graph.links))
        if not any(node.observed for node in nodes):
            continue
        signatures[nodes, links].append(case)
    repeated = set()
    across_sites = set()
    across_cohorts = set()
    conflicting = set()
    for group in signatures.values():
        if len(group) < 2:
            continue
        keys = {case.key for case in group}
        repeated.update(keys)
        if len({case.site for case in group}) > 1:
            across_sites.update(keys)
        if len({case.cohort for case in group}) > 1:
            across_cohorts.update(keys)
        if len({case.target.final for case in group}) > 1:
            conflicting.update(keys)
    output = {}
    for name, items in (
        ("same_measurements", repeated),
        ("across_sites", across_sites),
        ("across_cohorts", across_cohorts),
        ("different_grades", conflicting),
    ):
        output[name] = minimum.binary(cases, (c.key in items for c in cases))
    return output


def check_output(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Unexpected report key type")
            if key in {
                "cluster",
                "patient",
                "encounter",
                "study",
                "reader",
                "tokens",
                "limb",
                "day",
                "node",
            }:
                raise ValueError("Unexpected record field in aggregate output")
            check_output(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            check_output(item)
    elif value is not None and type(value) not in (bool, int, float):
        raise ValueError("Unexpected aggregate field type")


def review_archive(cases: Sequence[Case], threshold: int, cfg: Settings) -> dict[str, Any]:
    minimum = Minimum(threshold)
    if not minimum.disclose(cases):
        raise ValueError("Archive is below the requested minimum")
    report = intake_report(cases, threshold, cfg)
    report["allocation"] = allocation_review(cases, cfg, minimum)
    report["repeated_graphs"] = structural_duplicates(cases, minimum)
    for name, group in by_cohort(cases).items():
        for chunk in batches(group, cfg.batch):
            batch = pack(chunk)
            alignment(chunk, batch, variant=Variant.FULL)
        section = report["cohorts"][name.value]
        if section is None:
            continue
        section["connections"] = topology_summary(group, minimum)
        section["adjudication"] = reference_review(group, minimum)
    check_output(report)
    return report
