from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any, Sequence

import numpy as np

from duplex import ZONES, Group, quantity
from evidence import Vector, decision_curve, quantiles, ratio, stability, summary
from protocol import RESAMPLES, THRESHOLD


class Mechanism(StrEnum):
    BOUNDARY = "boundary"
    TIMING = "debridement"
    FIELD = "outside_map"
    OTHER = "unclassified"


class Harm(StrEnum):
    NONE = "none"
    DELAY = "delayed_intervention"
    HEALING = "delayed_healing"
    OTHER = "other"


@dataclass(frozen=True)
class Miss:
    reason: Mechanism
    harm: Harm
    complication: bool
    diameter: float | None = None
    reflux: float | None = None
    debridement_hours: float | None = None
    delay_hours: float | None = None
    healing_weeks: float | None = None

    def __post_init__(self) -> None:
        for value in (
            self.diameter,
            self.reflux,
            self.debridement_hours,
            self.delay_hours,
            self.healing_weeks,
        ):
            if value is not None:
                quantity(value)
        if self.reason == Mechanism.BOUNDARY:
            if (
                self.diameter is None
                or self.diameter >= 3.5
                or self.reflux is None
                or self.reflux < 500
            ):
                raise ValueError("Inconsistent boundary review")
        if self.reason == Mechanism.TIMING:
            if self.debridement_hours is None or self.debridement_hours > 48:
                raise ValueError("Timing review outside stated window")
        if self.harm == Harm.DELAY and (self.delay_hours is None or self.delay_hours <= 48):
            raise ValueError("Intervention delay must exceed 48 hours")
        if self.harm == Harm.HEALING and (self.healing_weeks is None or self.healing_weeks <= 12):
            raise ValueError("Healing delay must exceed twelve weeks")


@dataclass(frozen=True)
class Logged:
    cluster: int
    site: str
    day: date
    reference: frozenset[Group]
    documented: bool
    scores: tuple[float, ...]
    latency: float | None
    decision_hours: float | None
    missing_reason: str | None
    miss: Miss | None
    repeated: bool

    def __post_init__(self) -> None:
        if self.site not in ("A", "C", "F"):
            raise ValueError("Unexpected silent laboratory")
        if not date(2026, 3, 1) <= self.day <= date(2026, 9, 30):
            raise ValueError("Log outside silent window")
        if not self.reference.issubset(ZONES):
            raise ValueError("Invalid review zones")
        if self.decision_hours is not None:
            quantity(self.decision_hours)
        if not self.scores:
            if self.missing_reason not in ("restart", "structure", "urgent", "other"):
                raise ValueError("Operational missingness requires a reason")
            if self.miss or self.latency is not None or self.repeated:
                raise ValueError("Unscored record contains score consequences")
            return
        if self.latency is None or self.missing_reason is not None:
            raise ValueError("Scored record requires latency and no exclusion")
        quantity(self.latency)
        if len(self.scores) != len(ZONES):
            raise ValueError("Expected all zone probabilities")
        for p in self.scores:
            quantity(p, 1)
        if self.miss is not None and (not self.reference or self.alerts):
            raise ValueError("Miss assessment requires an unalerted positive limb")
        if self.repeated and not self.alerts:
            raise ValueError("Alert-related remap without an alert")

    @property
    def alerts(self) -> frozenset[Group]:
        return frozenset(z for z, p in zip(ZONES, self.scores) if p > THRESHOLD)

    @property
    def week(self) -> int:
        return (self.day - date(2026, 3, 1)).days // 7 + 1


def burden(records: Sequence[Logged]) -> dict[str, Any]:
    scored = [r for r in records if r.scores]
    latencies = [r.latency for r in scored if r.latency is not None]
    alerts = sum(bool(r.alerts) for r in scored)
    return {
        "eligible": len(records),
        "scored": len(scored),
        "alerts": alerts,
        "alerts_per_100": ratio(100 * alerts, len(scored)),
        "coverage": ratio(len(scored), len(records)),
        "latency_seconds": quantiles(latencies) if latencies else None,
    }


def safety(scored: Sequence[Logged]) -> dict[str, Any]:
    if any(not r.scores for r in scored):
        raise ValueError("Safety denominator includes unscored studies")
    missed = [r for r in scored if r.reference and not r.alerts]
    reviewed = [r.miss for r in missed if r.miss is not None]
    false = [r for r in scored if r.alerts and not r.reference]
    wrong = [r for r in scored if r.alerts and r.reference and not r.alerts & r.reference]
    matched = sum(bool(r.alerts & r.reference) for r in scored)
    return {
        "misses": len(missed),
        "unreviewed": len(missed) - len(reviewed),
        "mechanisms": dict(Counter(r.reason.value for r in reviewed)),
        "harms": dict(Counter(r.harm.value for r in reviewed)),
        "complications": sum(r.complication for r in reviewed),
        "false_alerts": len(false),
        "remaps_after_false_alert": sum(r.repeated for r in false),
        "wrong_group_only": len(wrong),
        "matched": matched,
        "matched_ppv": ratio(matched, matched + len(false) + len(wrong)),
    }


def window(
    records: Sequence[Logged], seed: int, bins: int, repeats: int = RESAMPLES
) -> dict[str, Any]:
    totals = burden(records)
    scored = [r for r in records if r.scores]
    reasons = Counter(r.missing_reason for r in records if r.missing_reason)
    totals["operational_exclusions"] = dict(reasons)
    if not scored:
        return totals
    y = np.asarray([bool(r.reference) for r in scored], dtype=float)
    p = np.asarray([max(r.scores) for r in scored])
    reported = np.asarray([r.documented for r in scored], dtype=float)
    clusters = [r.cluster for r in scored]
    totals["performance"] = summary(y, p, clusters, seed, bins, repeats)
    totals["decision_curve"] = decision_curve(y, p, reported, [0.20, 0.28, THRESHOLD, 0.36, 0.40])
    totals["safety"] = safety(scored)
    lead = [
        r.decision_hours - r.latency / 3600
        for r in scored
        if r.decision_hours is not None and r.latency is not None
    ]
    totals["lead_hours"] = quantiles(lead) if lead else None
    totals["before_decision"] = ratio(sum(t > 0 for t in lead), len(lead))
    return totals


def silent(
    records: Sequence[Logged], seed: int, bins: int, repeats: int = RESAMPLES
) -> dict[str, Any]:
    if not records:
        raise ValueError("No eligible studies")
    sites: dict[str, list[Logged]] = defaultdict(list)
    weeks: dict[int, list[Logged]] = defaultdict(list)
    months: dict[int, list[Logged]] = defaultdict(list)
    for r in records:
        sites[r.site].append(r)
        weeks[r.week].append(r)
        months[r.day.month].append(r)
    return {
        "overall": window(records, seed, bins, repeats),
        "sites": {k: window(v, seed, bins, repeats) for k, v in sites.items()},
        "weekly": {k: burden(v) for k, v in sorted(weeks.items())},
        "monthly": {k: burden(v) for k, v in sorted(months.items())},
        "early": burden([r for r in records if r.day.month <= 4]),
        "late": burden([r for r in records if r.day.month >= 7]),
    }


class Response(StrEnum):
    ACK = "acknowledged"
    DISMISS = "dismissed"
    UNSEEN = "not_seen"


class Action(StrEnum):
    REMAP = "remap"
    FOAM = "foam"
    REVISION = "revision"
    IMAGING = "additional_imaging"


@dataclass(frozen=True)
class Extension:
    week: int
    score: float
    response: Response | None
    minutes: float | None
    decision_hours: float
    changed: bool
    actions: frozenset[Action]

    def __post_init__(self) -> None:
        if not 1 <= self.week <= 5:
            raise ValueError("Outside extension")
        quantity(self.score, 1)
        quantity(self.decision_hours)
        if self.alert != (self.response is not None):
            raise ValueError("Alert disposition mismatch")
        ack = self.response == Response.ACK
        if ack != (self.minutes is not None):
            raise ValueError("Acknowledgement time mismatch")
        if self.minutes is not None:
            quantity(self.minutes)
        if self.changed and (not ack or not self.actions):
            raise ValueError("Management change without recorded action")
        if self.actions and not self.alert:
            raise ValueError("Actions require an alert")
        if Action.IMAGING in self.actions and self.changed:
            raise ValueError("Imaging-only category excludes changes")

    @property
    def alert(self) -> bool:
        return self.score > THRESHOLD


def extension(records: Sequence[Extension], prior_hours: Sequence[float]) -> dict[str, Any]:
    if not records:
        raise ValueError("No extension data")
    alerts = [r for r in records if r.alert]
    times = [r.minutes for r in alerts if r.minutes is not None]
    changes = sum(r.changed for r in alerts)
    responses = Counter(r.response.value for r in alerts if r.response)
    actions = Counter(a.value for r in alerts for a in r.actions)
    return {
        "scored": len(records),
        "alerts": len(alerts),
        "alerts_per_100": 100 * len(alerts) / len(records),
        "responses": dict(responses),
        "ack_fraction": ratio(len(times), len(alerts)),
        "minutes": quantiles(times) if times else None,
        "changed": changes,
        "changed_per_alert": ratio(changes, len(alerts)),
        "changed_per_ack": ratio(changes, len(times)),
        "actions": dict(actions),
        "decision_hours": quantiles([r.decision_hours for r in records]),
        "prior_hours": quantiles(prior_hours) if prior_hours else None,
    }


@dataclass(frozen=True)
class Monthly:
    month: int
    sensitivity: float
    discrimination: float
    features: Vector


def drift_audit(
    base: Vector, reference_auc: float, months: Sequence[Monthly], bins: int
) -> list[dict[str, Any]]:
    if base.ndim != 2 or base.shape[1] != 4:
        raise ValueError("Four reference features required")
    quantity(reference_auc, 1)
    previous = 0
    low = 0
    falling = 0
    triggers = 0
    results = []
    for m in months:
        if not previous < m.month <= 12:
            raise ValueError("Monthly observations out of order")
        if m.features.ndim != 2 or m.features.shape[1] != 4:
            raise ValueError("Monthly features do not align")
        if m.month != previous + 1:
            low = falling = 0
        previous = m.month
        low = low + 1 if quantity(m.sensitivity, 1) < 0.75 else 0
        falling = falling + 1 if quantity(m.discrimination, 1) <= reference_auc - 0.02 else 0
        psi = [stability(a, b, bins) for a, b in zip(base.T, m.features.T, strict=True)]
        trigger = any(v > 0.15 for v in psi) or falling >= 2
        triggers += int(trigger)
        results.append(
            {
                "month": m.month,
                "psi": psi,
                "low_sensitivity_run": low,
                "auc_drop_run": falling,
                "drift_count": triggers,
                "review_limit_reached": low >= 2 or triggers >= 2,
            }
        )
    return results


@dataclass(frozen=True)
class Costs:
    per_score: float
    review_per_hundred: float
    assumed_treatments: float | None

    def account(self, n: int, additional: int) -> dict[str, Any]:
        if n <= 0 or not 0 <= additional <= n:
            raise ValueError("Detection counts incompatible with volume")
        processing = quantity(self.per_score) * n
        review = quantity(self.review_per_hundred) * n / 100
        total = processing + review
        per = ratio(total, additional)
        scenario = None
        if per is not None and self.assumed_treatments is not None:
            if self.assumed_treatments < 1:
                raise ValueError("Invalid effectiveness assumption")
            scenario = per * quantity(self.assumed_treatments)
        return {
            "processing": processing,
            "review": review,
            "total": total,
            "per_detection": per,
            "hypothetical_per_recurrence": scenario,
        }
