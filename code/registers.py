from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from duplex import Group, fields, flag, integer, quantity, rows
from encounter import (
    Baseline,
    Clinical,
    Documentation,
    Entry,
    Stream,
    Visit,
    baseline_table,
    documentation,
    linkage,
)
from experiment import Scores, describe, subset
from followup import LimbOutcome, Review, Source, ascertain, followup_table
from intake import load_cases
from partition import Case, Cohort, screening, validate
from protocol import Settings
from readers import Arm, Profession, Reading, cohen, panel, reading_summary
from review import (
    Action,
    Costs,
    Extension,
    Harm,
    Logged,
    Mechanism,
    Miss,
    Monthly,
    Response,
    drift_audit,
    extension,
    silent,
)


def optional(row: dict[str, Any], name: str) -> float | None:
    value = row.get(name)
    return None if value is None else quantity(value)


def calendar(value: str | None) -> date | None:
    return date.fromisoformat(value) if value is not None else None


def groups(values: list[str]) -> frozenset[Group]:
    unique = frozenset(Group[value] for value in values)
    if len(unique) != len(values):
        raise ValueError("Repeated reference zone")
    return unique


def parse_miss(row: dict[str, Any]) -> Miss:
    fields(
        row,
        "reason harm complication",
        "diameter reflux debridement_hours delay_hours healing_weeks",
    )
    return Miss(
        Mechanism(row["reason"]),
        Harm(row["harm"]),
        flag(row["complication"]),
        optional(row, "diameter"),
        optional(row, "reflux"),
        optional(row, "debridement_hours"),
        optional(row, "delay_hours"),
        optional(row, "healing_weeks"),
    )


def log(row: dict[str, Any]) -> Logged:
    fields(
        row,
        "cluster site day reference documented scores repeated",
        "latency decision_hours missing_reason miss",
    )
    return Logged(
        integer(row["cluster"], 2**63 - 1),
        row["site"],
        date.fromisoformat(row["day"]),
        groups(row["reference"]),
        flag(row["documented"]),
        tuple(quantity(p, 1) for p in row["scores"]),
        optional(row, "latency"),
        optional(row, "decision_hours"),
        row.get("missing_reason"),
        parse_miss(row["miss"]) if row.get("miss") is not None else None,
        flag(row["repeated"]),
    )


def open_period(row: dict[str, Any]) -> Extension:
    fields(row, "week score decision_hours changed actions", "response minutes")
    actions = frozenset(Action(a) for a in row["actions"])
    if len(actions) != len(row["actions"]):
        raise ValueError("Repeated response action")
    return Extension(
        integer(row["week"], 5),
        quantity(row["score"], 1),
        Response(row["response"]) if row.get("response") else None,
        optional(row, "minutes"),
        quantity(row["decision_hours"]),
        flag(row["changed"]),
        actions,
    )


def read(row: dict[str, Any]) -> Reading:
    fields(
        row, "case patient reader role arm day involved selection probability minutes confidence"
    )
    return Reading(
        integer(row["case"], 2**31 - 1),
        integer(row["patient"], 2**63 - 1),
        integer(row["reader"], 2**31 - 1),
        Profession(row["role"]),
        Arm(row["arm"]),
        integer(row["day"], 2**31 - 1),
        groups(row["involved"]),
        Group[row["selection"]] if row["selection"] is not None else None,
        quantity(row["probability"], 1),
        quantity(row["minutes"]),
        quantity(row["confidence"], 1),
    )


def adjudication(cases: Sequence[Case]) -> dict[str, Any]:
    paired = [case.target.readers for case in cases if case.target.readers]
    first = np.asarray([max(votes[0]) > 0 for votes in paired], dtype=float)
    second = np.asarray([max(votes[1]) > 0 for votes in paired], dtype=float)
    mismatch = 0
    unmeasured = 0
    negative = 0
    for case in cases:
        criteria = case.graph.zone_criteria()
        for grade, criterion in zip(case.target.final, criteria, strict=True):
            if criterion is None:
                unmeasured += 1
            elif grade > 0 and not criterion:
                mismatch += 1
            elif not grade and criterion:
                negative += 1
    return {
        "paired": len(paired),
        "initial_kappa": cohen(first, second) if paired else None,
        "third_reads": sum(len(item) == 3 for item in paired),
        "criterion_unknown_zones": unmeasured,
        "positive_below_criterion": mismatch,
        "criterion_met_without_involvement": negative,
    }


Key = tuple[int, int]


def matching(cases: Sequence[Case], path: Path) -> Iterator[tuple[Case, dict[str, Any]]]:
    validate(cases)
    joined: dict[Key, dict[str, Any]] = {}
    for row in rows(path):
        key = integer(row.pop("cluster"), 2**63 - 1), integer(row.pop("limb"), 1)
        if key in joined:
            raise ValueError("Nonunique clinical record")
        joined[key] = row
    if joined.keys() != {case.key for case in cases}:
        raise ValueError("Clinical rows and analytical cases differ")
    for case in cases:
        yield case, joined[case.key]


def clinical(cases: Sequence[Case], path: Path) -> list[Clinical]:
    result = []
    for case, row in matching(cases, path):
        result.append(Clinical(case, Baseline.parse(row)))
    return result


def clinical_subsets(
    items: Sequence[Clinical], scores: Scores, cfg: Settings, repeats: int
) -> dict[str, Any]:
    if len(scores.limb) != len(items):
        raise ValueError("Subgroup score count mismatch")
    subsets: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        for name in item.baseline.subgroups():
            subsets[name].append(index)
    output = {}
    for name, indices in subsets.items():
        cases = [items[i].case for i in indices]
        output[name] = describe(cases, subset(scores, indices), cfg, repeats)
    return output


def follow_record(row: dict[str, Any]) -> Review:
    fields(row, "source assessed healed breakdown treated")
    return Review(
        Source[row["source"]],
        date.fromisoformat(row["assessed"]),
        calendar(row["healed"]),
        calendar(row["breakdown"]),
        flag(row["treated"]),
    )


def outcomes(items: Sequence[Clinical], path: Path) -> list[LimbOutcome]:
    results = []
    if any(item.case.cohort != Cohort.DEVELOPMENT for item in items):
        raise ValueError("Recurrence analysis restricted to development")
    linked = matching([item.case for item in items], path)
    for item, (case, row) in zip(items, linked, strict=True):
        fields(row, "index short reviews")
        start = date.fromisoformat(row["index"])
        if (start.year, start.month) != (case.year, case.month):
            raise ValueError("Follow-up anchor differs from duplex period")
        records = [follow_record(r) for r in row["reviews"]]
        result = ascertain(start, records)
        results.append(LimbOutcome(item, flag(row["short"]), result))
    return results


def visit_record(row: dict[str, Any]) -> dict[str, Any]:
    fields(row, "encounter admission signed entries")
    visit = Visit(
        integer(row["encounter"], 2**63 - 1),
        datetime.fromisoformat(row["admission"]),
        datetime.fromisoformat(row["signed"]),
    )
    entries = []
    for event in row["entries"]:
        fields(event, "encounter when stream category")
        stamp = event["when"]
        moment = date.fromisoformat(stamp) if len(stamp) == 10 else datetime.fromisoformat(stamp)
        entries.append(
            Entry(
                integer(event["encounter"], 2**63 - 1),
                moment,
                Stream(event["stream"]),
                event["category"],
            )
        )
    decision = linkage(visit, entries)
    return {
        "counts": decision.counts,
        "imaging": decision.imaging,
        "exposure_eligible": decision.exposure_eligible,
        "therapy_count": len(decision.therapies),
        "intervals": decision.intervals,
    }


def visits(path: Path) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for row in rows(path):
        result = visit_record(row)
        totals["visits"] += 1
        reasons.update(result.pop("counts"))
        totals.update(result)
    return {"totals": dict(totals), "linkage": dict(reasons)}


def drift(path: Path, cfg: Settings) -> dict[str, Any]:
    records = rows(path)
    reference = next(records, None)
    if reference is None:
        raise ValueError("Missing stability baseline")
    fields(reference, "features auc")
    months = []
    for row in records:
        fields(row, "month sensitivity auc features")
        months.append(
            Monthly(
                integer(row["month"], 12),
                quantity(row["sensitivity"], 1),
                quantity(row["auc"], 1),
                np.asarray(row["features"], dtype=float),
            )
        )
    output = drift_audit(
        np.asarray(reference["features"], dtype=float),
        quantity(reference["auc"], 1),
        months,
        cfg.bins,
    )
    return {"monthly": output}


def omissions(path: Path) -> dict[str, Any]:
    records = []
    for row in rows(path):
        fields(row, "involved reported stage list_size same_operator plans")
        records.append(
            Documentation(
                flag(row["involved"]),
                flag(row["reported"]),
                row["stage"],
                integer(row["list_size"], 2**31 - 1),
                flag(row["same_operator"]),
                tuple(flag(p) for p in row["plans"]),
            )
        )
    return documentation(records)


def open_study(path: Path) -> dict[str, Any]:
    records = []
    prior = []
    for row in rows(path):
        if "prior_hours" in row:
            fields(row, "prior_hours")
            prior.append(quantity(row["prior_hours"]))
        else:
            records.append(open_period(row))
    return extension(records, prior)


def economic(path: Path) -> dict[str, Any]:
    scenarios = []
    for row in rows(path):
        fields(row, "volume additional per_score review_per_hundred", "assumed_treatments")
        costs = Costs(
            quantity(row["per_score"]),
            quantity(row["review_per_hundred"]),
            optional(row, "assumed_treatments"),
        )
        result = costs.account(
            integer(row["volume"], 2**31 - 1), integer(row["additional"], 2**31 - 1)
        )
        scenarios.append({"assumptions": asdict(costs), "account": result})
    return {"scenarios": scenarios}


REGISTERS = (
    "baseline",
    "recurrence",
    "agreement",
    "silent",
    "extension",
    "readers",
    "drift",
    "visits",
    "documentation",
    "screening",
    "cost",
)


def analyze(name: str, folder: Path, cfg: Settings) -> dict[str, Any]:
    path = folder / f"{name}.jsonl"
    if name == "silent":
        return silent([log(row) for row in rows(path)], cfg.seed, cfg.bins)
    if name == "extension":
        return open_study(path)
    if name == "drift":
        return drift(path, cfg)
    if name == "readers":
        design = panel([read(row) for row in rows(path)])
        return reading_summary(design, cfg.seed)
    if name == "visits":
        return visits(path)
    if name == "documentation":
        return omissions(path)
    if name == "screening":
        return screening(list(rows(path)))
    if name == "cost":
        return economic(path)
    if name not in ("agreement", "baseline", "recurrence"):
        raise ValueError("Unknown register")
    records = load_cases(folder)
    if name == "agreement":
        return adjudication(records)
    items = clinical(records, folder / "baseline.jsonl")
    if name == "baseline":
        return baseline_table(items)
    dev = [i for i in items if i.case.cohort == Cohort.DEVELOPMENT]
    return followup_table(outcomes(dev, path))
