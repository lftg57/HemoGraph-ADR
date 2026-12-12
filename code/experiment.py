from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from scipy.special import expit

from comparators import Comparator, comparison
from evidence import ClusterPlan, Vector, criteria, ratio, scale_parameter, summary
from fit import Training
from partition import Case, Cohort, by_cohort, disjoint, folds
from protocol import RESAMPLES, THRESHOLD, Settings, Variant

Method = Variant | Comparator


def labels(cases: Sequence[Case]) -> Vector:
    return np.asarray([c.target.involved for c in cases], dtype=float)


def local_parameters(trainer: Training, local: Sequence[Case]) -> dict[str, float]:
    if trainer.variant == Variant.LOCAL_OFF:
        return {}
    disjoint(trainer.cases, local)
    if any(c.cohort != Cohort.LOCAL for c in local):
        raise ValueError("Calibration sample must be explicitly reserved")
    result = {}
    for site in sorted({c.site for c in local}):
        group = [c for c in local if c.site == site]
        logits = trainer.validation_logits(group)
        z = logits[..., 0].amax(1).double().numpy()
        result[site] = scale_parameter(labels(group), z)
    return result


@dataclass(frozen=True)
class Scores:
    limb: Vector
    zone: Vector | None
    grade: Vector | None
    calibrated: tuple[str, ...]


def trial(
    method: Method,
    train: Sequence[Case],
    held: Sequence[Case],
    local: Sequence[Case],
    cfg: Settings,
    state: Path | None = None,
) -> Scores:
    disjoint(train, held)
    disjoint(held, local)
    if isinstance(method, Comparator):
        return Scores(comparison(method, train, held, cfg), None, None, ())
    trainer = Training(cfg, method, train)
    trainer.run(state)
    scales = local_parameters(trainer, local)
    logits = trainer.validation_logits(held)
    factor = torch.tensor([scales.get(c.site, 1.0) for c in held], dtype=torch.float64)
    adjusted = logits.double() * factor[:, None, None]
    zone = np.asarray(expit(adjusted[..., 0].numpy()), dtype=float)
    grade = None
    if method != Variant.BINARY:
        grade = np.asarray((adjusted > 0).sum(-1).numpy(), dtype=float)
    return Scores(zone.max(1), zone, grade, tuple(sorted(scales)))


def subset(scores: Scores, indices: list[int]) -> Scores:
    zones = None if scores.zone is None else scores.zone[indices]
    grades = None if scores.grade is None else scores.grade[indices]
    return Scores(scores.limb[indices], zones, grades, scores.calibrated)


def assemble(pieces: list[Scores]) -> Scores:
    if not pieces:
        raise ValueError("Missing fold estimates")
    zones = [s.zone for s in pieces if s.zone is not None]
    grades = [s.grade for s in pieces if s.grade is not None]
    if len(zones) not in (0, len(pieces)) or len(grades) not in (0, len(pieces)):
        raise ValueError("Incompatible fold outputs")
    return Scores(
        np.concatenate([s.limb for s in pieces]),
        np.concatenate(zones) if zones else None,
        np.concatenate(grades) if grades else None,
        tuple(sorted({site for s in pieces for site in s.calibrated})),
    )


def crossfit(
    method: Method, development: Sequence[Case], local: Sequence[Case], cfg: Settings
) -> Scores:
    order = {case.key: i for i, case in enumerate(development)}
    parts = []
    indices: list[int] = []
    for train, test in folds(development, cfg.folds, cfg.seed):
        parts.append(trial(method, train, test, local, cfg))
        indices.extend(order[c.key] for c in test)
    return subset(assemble(parts), np.argsort(indices).tolist())


def zone_metrics(cases: Sequence[Case], scores: Scores) -> dict[str, Any]:
    if scores.zone is None:
        return {}
    targets = np.asarray([c.target.final for c in cases])
    if scores.zone.shape != targets.shape:
        raise ValueError("Zone and reference shapes disagree")
    involved = targets > 0
    flagged = scores.zone > THRESHOLD
    any_alert = flagged.any(1)
    any_event = involved.any(1)
    correct = (flagged & involved).any(1)
    wrong = any_alert & any_event & ~correct
    result: dict[str, Any] = {
        "matching_alerts": int(correct.sum()),
        "wrong_zone_only": int(wrong.sum()),
        "matched_ppv": ratio(int(correct.sum()), int(any_alert.sum())),
        "matched_sensitivity": ratio(int(correct.sum()), int(any_event.sum())),
        "complete_zone_agreement": float((flagged == involved).all(1).mean()),
    }
    if scores.grade is not None:
        error = np.abs(targets - scores.grade)
        result["grade_mae"] = float(error.mean())
        result["max_grade_agreement"] = float((scores.grade.max(1) == targets.max(1)).mean())
    return result


def describe(cases: Sequence[Case], scores: Scores, cfg: Settings, repeats: int) -> dict[str, Any]:
    clusters = [c.cluster for c in cases]
    output = summary(labels(cases), scores.limb, clusters, cfg.seed, cfg.bins, repeats)
    output.update(zone_metrics(cases, scores))
    output["transferred_sites"] = sorted(set(scores.calibrated) & {c.site for c in cases})
    return output


def strata(cases: Sequence[Case]) -> dict[str, list[int]]:
    membership: dict[str, list[int]] = {}
    for index, c in enumerate(cases):
        keys = [c.severity, c.site]
        if c.graph.complete:
            keys.append("complete_links")
        fraction = c.graph.coverage()
        if fraction is not None:
            keys.append(f"mapping_quarter_{min(3,int(4*fraction))+1}")
        for key in keys:
            membership.setdefault(key, []).append(index)
    return membership


def results(cases: Sequence[Case], scores: Scores, cfg: Settings, repeats: int) -> dict[str, Any]:
    result = describe(cases, scores, cfg, repeats)
    groups = {}
    for name, index in strata(cases).items():
        group = [cases[i] for i in index]
        groups[name] = describe(group, subset(scores, index), cfg, repeats)
    result["strata"] = groups
    return result


def evaluate(
    cases: Sequence[Case], methods: Sequence[Method], cfg: Settings, repeats: int = RESAMPLES
) -> dict[str, Any]:
    groups = by_cohort(cases)
    dev = groups[Cohort.DEVELOPMENT]
    local = groups.pop(Cohort.LOCAL, [])
    other = [case for case in cases if case.cohort not in (Cohort.LOCAL, Cohort.DEVELOPMENT)]
    tables: dict[str, Any] = {}
    cached: dict[Method, dict[Cohort, Scores]] = {}
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Choose distinct methods")
    for method in methods:
        scores = {Cohort.DEVELOPMENT: crossfit(method, dev, local, cfg)}
        if other:
            test = trial(method, dev, other, local, cfg)
            for key in groups:
                if key != Cohort.DEVELOPMENT:
                    indices = [i for i, c in enumerate(other) if c.cohort == key]
                    scores[key] = subset(test, indices)
        cached[method] = scores
        table = {k.value: results(group, scores[k], cfg, repeats) for k, group in groups.items()}
        development = table["development"]["auroc"]
        if "external" in table:
            external = table["external"]["auroc"]
            if development and external:
                table["transport_pp"] = (external["estimate"] - development["estimate"]) * 100
            if "silent" in table and method == Variant.FULL:
                window = dict(table["silent"])
                window["ppv"] = window["matched_ppv"]
                table["criteria"] = criteria(table["external"], window)
        tables[method.value] = table
    differences = {}
    if Variant.FULL in cached:
        for name, comparison in cached.items():
            if name == Variant.FULL:
                continue
            changes = {}
            for key, group in groups.items():
                y = labels(group)
                if y.min() == y.max():
                    continue
                plan = ClusterPlan([c.cluster for c in group], cfg.seed, repeats)
                diff = plan.change(y, cached[Variant.FULL][key].limb, comparison[key].limb)
                changes[key.value] = asdict(diff)
            differences[name.value] = changes
    return {
        "engineering_defaults": asdict(cfg),
        "tables": tables,
        "full_minus_other_pp": differences,
    }
