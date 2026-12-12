from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from enum import IntEnum
from typing import Any, Sequence

import numpy as np
from scipy.stats import chi2, norm
from statsmodels.duration.hazard_regression import PHReg

from encounter import Clinical
from evidence import Vector, ratio
from partition import SEVERITY


class Source(IntEnum):
    WOUND_CLINIC = 0
    DUPLEX = 1
    OPERATIVE = 2


def anniversary(index: date) -> date:
    year = index.year + 1
    last = monthrange(year, index.month)[1]
    return date(year, index.month, min(last, index.day))


@dataclass(frozen=True)
class Review:
    source: Source
    assessed: date
    healed: date | None
    breakdown: date | None
    treated: bool

    def event(self, index: date) -> date | None:
        if self.assessed < index:
            raise ValueError("Pre-index follow-up")
        if self.breakdown is None or not self.treated or self.healed is None:
            return None
        if self.breakdown > self.assessed:
            raise ValueError("Future recurrence recorded")
        if self.breakdown <= max(index, self.healed):
            return None
        return self.breakdown


@dataclass(frozen=True)
class Endpoint:
    days: int
    recurrent: bool
    complete: bool
    source: Source


def ascertain(index: date, records: Sequence[Review]) -> Endpoint:
    if not records:
        raise ValueError("Unobserved recurrence endpoint")
    horizon = anniversary(index)
    for source in Source:
        available = [item for item in records if item.source == source]
        if not available:
            continue
        observed = max(item.assessed for item in available)
        events = [d for item in available if (d := item.event(index)) is not None and d <= horizon]
        if events:
            return Endpoint((min(events) - index).days, True, True, source)
        if observed >= horizon:
            return Endpoint((horizon - index).days, False, True, source)
    latest = max(records, key=lambda item: item.assessed)
    if latest.assessed <= index:
        raise ValueError("No measurable follow-up")
    return Endpoint((latest.assessed - index).days, False, False, latest.source)


@dataclass(frozen=True)
class LimbOutcome:
    clinical: Clinical
    short: bool
    endpoint: Endpoint

    def adjustment(self) -> list[float]:
        item = self.clinical.baseline
        indicators = [float(self.clinical.case.severity == stage) for stage in SEVERITY[1:]]
        return [
            float(self.short),
            item.age,
            float(item.female),
            float(item.diabetes),
            *indicators,
            float(item.prior_dvt),
        ]


NAMES = ("short", "age", "female", "diabetes", "C4b", "C5", "C6", "prior_dvt")


def product_limit(days: Vector, status: Vector) -> list[dict[str, Any]]:
    if days.shape != status.shape or not len(days) or np.any(days <= 0):
        raise ValueError("Invalid observation periods")
    if not np.isin(status, [0, 1]).all() or not np.isfinite(days).all():
        raise ValueError("Invalid time or outcome")
    table = []
    survival = 1.0
    greenwood = 0.0
    at_risk = len(days)
    order = np.argsort(days)
    times, starts, sizes = np.unique(days[order], return_index=True, return_counts=True)
    events = np.add.reduceat(status[order], starts)
    for day, size, failures in zip(times, sizes, events, strict=True):
        d = int(failures)
        if d:
            survival *= 1 - d / at_risk
            if d < at_risk:
                greenwood += d / (at_risk * (at_risk - d))
        table.append(
            {
                "day": int(day),
                "at_risk": at_risk,
                "events": d,
                "censored": int(size) - d,
                "survival": survival,
                "standard_error": survival * greenwood**0.5,
            }
        )
        at_risk -= int(size)
    return table


def recurrence(items: Sequence[LimbOutcome]) -> dict[str, Any]:
    if not items:
        raise ValueError("Empty risk set")
    times = np.asarray([o.endpoint.days for o in items], dtype=float)
    events = np.asarray([o.endpoint.recurrent for o in items], dtype=float)
    curve = product_limit(times, events)
    complete = sum(o.endpoint.complete for o in items)
    return {
        "n": len(items),
        "complete": complete,
        "events": int(events.sum()),
        "complete_fraction": ratio(int(events.sum()), complete),
        "estimated_risk": 1 - curve[-1]["survival"],
        "product_limit": curve,
    }


def residual_trend(
    event_times: Vector, residuals: Vector, covariance: Vector, names: Sequence[str]
) -> dict[str, Any]:
    if residuals.shape != (len(event_times), len(names)):
        raise ValueError("Residual dimensions disagree")
    if covariance.shape != (len(names), len(names)):
        raise ValueError("Covariance dimensions disagree")
    if not np.isfinite(residuals).all():
        raise ValueError("Undefined event residuals")
    count = len(event_times)
    scaled = count * residuals @ covariance
    transform = np.log(event_times)
    centered = transform - transform.mean()
    denominator = float(centered @ centered)
    if not denominator:
        raise ValueError("No event time variation")
    trend = centered @ scaled / denominator
    variance = count * covariance / denominator
    statistics = trend**2 / np.diag(variance)
    global_stat = float(trend @ np.linalg.solve(variance, trend))
    result: dict[str, Any] = {}
    for i, name in enumerate(names):
        result[name] = {
            "trend": float(trend[i]),
            "chi_square": float(statistics[i]),
            "p": float(chi2.sf(statistics[i], 1)),
        }
    result["global"] = {"chi_square": global_stat, "p": float(chi2.sf(global_stat, len(names)))}
    return result


def adjusted(items: Sequence[LimbOutcome]) -> dict[str, Any]:
    x = np.asarray([o.adjustment() for o in items], dtype=float)
    days = np.asarray([o.endpoint.days for o in items], dtype=float)
    status = np.asarray([o.endpoint.recurrent for o in items], dtype=int)
    if len(items) <= len(NAMES) or status.sum() <= len(NAMES):
        raise ValueError("Insufficient recurrence events")
    if np.linalg.matrix_rank(x - x.mean(0)) != len(NAMES):
        raise ValueError("Nonidentifiable Cox covariates")
    model = PHReg(days, x, status=status, ties="breslow")
    fit = model.fit(disp=False)
    if not np.isfinite(fit.params).all() or not np.isfinite(fit.bse).all():
        raise ArithmeticError("Cox fit did not yield finite estimates")
    error = norm.ppf(0.975) * fit.bse
    low = np.exp(fit.params - error)
    high = np.exp(fit.params + error)
    hazards = {}
    for j, key in enumerate(NAMES):
        hazards[key] = {
            "hr": float(np.exp(fit.params[j])),
            "lower": float(low[j]),
            "upper": float(high[j]),
        }
    failures = status == 1
    residuals = fit.schoenfeld_residuals[failures]
    check = residual_trend(days[failures], residuals, fit.cov_params(), NAMES)
    return {"effects": hazards, "scaled_schoenfeld": check, "log_likelihood": float(fit.llf)}


def contrasts(items: Sequence[LimbOutcome]) -> dict[str, Any]:
    short = [o for o in items if o.short]
    other = [o for o in items if not o.short]
    if not short or not other:
        raise ValueError("Both anatomical patterns required")
    exposed = recurrence(short)
    reference = recurrence(other)
    delta = exposed["estimated_risk"] - reference["estimated_risk"]
    return {
        "direct": exposed,
        "other": reference,
        "difference": delta,
        "inverse_positive_difference": ratio(1, delta),
    }


def followup_table(items: Sequence[LimbOutcome]) -> dict[str, Any]:
    groups: dict[str, list[LimbOutcome]] = {}
    for item in items:
        c = item.clinical.case
        groups.setdefault(c.site, []).append(item)
        groups.setdefault(c.severity, []).append(item)
    subsets = {}
    for key, group in groups.items():
        if len({item.short for item in group}) == 2:
            subsets[key] = contrasts(group)
    return {"overall": contrasts(items), "cox": adjusted(items), "subgroups": subsets}
