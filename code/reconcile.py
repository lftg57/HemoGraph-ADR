from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import yaml

from duplex import rows
from intake import indicator, table
from partition import EXCLUSIONS, Case, Cohort, by_cohort, screening
from registers import log


def totals(cases: Sequence[Case]) -> dict[str, int]:
    return {
        "limbs": len(cases),
        "patients": len({case.cluster for case in cases}),
        "involved": sum(case.target.involved for case in cases),
        "missing_links": sum(not case.graph.complete for case in cases),
    }


def observed(cases: Sequence[Case], folder: Path) -> dict[str, dict[str, int]]:
    groups = by_cohort(cases)
    values = {}
    for key, group in groups.items():
        values[key.value] = totals(group)
        if key == Cohort.DEVELOPMENT:
            values["development_ceap"] = dict(Counter(c.severity for c in group))
        for site in sorted({c.site for c in group}):
            values[f"{key.value}_{site}"] = totals([c for c in group if c.site == site])
    if (folder / "studies.csv").is_file():
        flags = [
            {k: indicator(row[k]) for k in EXCLUSIONS}
            for _, row in table(folder, "studies")
            if row["cohort"] == Cohort.DEVELOPMENT.value
        ]
        if flags:
            values["development_screening"] = screening(flags)
    elif (folder / "screening.jsonl").is_file():
        values["development_screening"] = screening(list(rows(folder / "screening.jsonl")))
    register = folder / "silent.jsonl"
    if register.is_file():
        eligible = scored = involved = 0
        for row in rows(register):
            record = log(row)
            eligible += 1
            if record.scores:
                scored += 1
                involved += bool(record.reference)
        values["silent_register"] = {"eligible": eligible, "scored": scored, "involved": involved}
    return values


def reconciliation(cases: Sequence[Case], folder: Path) -> dict[str, Any]:
    reference = yaml.safe_load(Path(__file__).with_name("cohorts.yaml").read_text())
    counts = observed(cases, folder)
    checks = []
    for group, spec in reference.items():
        for field, target in spec["reported"].items():
            actual = counts[group].get(field, 0) if group in counts else None
            if actual is None:
                status = "NOT_RUN"
            elif actual == target:
                status = "PASS"
            else:
                status = "FAIL"
            checks.append(
                {
                    "group": group,
                    "source": spec["source"],
                    "measure": field,
                    "reported": target,
                    "observed": actual,
                    "status": status,
                }
            )
    return {
        "counts": counts,
        "checks": checks,
        "summary": dict(Counter(c["status"] for c in checks)),
    }
