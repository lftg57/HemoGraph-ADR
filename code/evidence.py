from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import rankdata

from consistency import verify_summary
from protocol import BAND, RESAMPLES, THRESHOLD

Vector = NDArray[np.float64]
Index = NDArray[np.int64]


def vector(values: Sequence[float] | Vector) -> Vector:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError("Expected a finite nonempty vector")
    return result


def unit(x: Vector) -> Vector:
    if np.any((x < 0) | (x > 1)):
        raise ValueError("Probability outside unit range")
    return x


def binary(x: Vector) -> Vector:
    if not np.isin(x, [0, 1]).all():
        raise ValueError("Binary observations required")
    return x


def paired(y: Vector, p: Vector) -> None:
    if vector(y).shape != vector(p).shape:
        raise ValueError("Unpaired observations")
    binary(y)
    unit(p)


def ratio(a: float, b: float) -> float | None:
    return float(a / b) if b > 0 else None


def auc(y: Vector, p: Vector) -> float:
    paired(y, p)
    n = int(y.sum())
    other = len(y) - n
    if not n or not other:
        raise ValueError("Both classes needed for discrimination")
    ranks = rankdata(p, method="average")
    return float((ranks @ y - n * (n + 1) / 2) / (n * other))


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    usable: int
    requested: int


class ClusterPlan:
    def __init__(self, clusters: Sequence[int], seed: int, repeats: int = RESAMPLES):
        if not clusters or repeats < 1:
            raise ValueError("Positive sample and draw counts required")
        groups: dict[int, list[int]] = {}
        for i, key in enumerate(clusters):
            groups.setdefault(key, []).append(i)
        self.rows = [np.asarray(v, dtype=np.int64) for v in groups.values()]
        self.size = len(clusters)
        self.seed = seed
        self.repeats = repeats

    def draw(self, rng: np.random.Generator) -> Index:
        n = len(self.rows)
        chosen = rng.integers(0, n, size=n)
        return np.concatenate([self.rows[i] for i in chosen])

    def quantify(self, y: Vector, statistic: Callable[[Index], float]) -> Interval:
        binary(vector(y))
        if len(y) != self.size:
            raise ValueError("Invalid cluster count")
        baseline = statistic(np.arange(len(y)))
        samples = []
        rng = np.random.default_rng(self.seed)
        for _ in range(self.repeats):
            sample = self.draw(rng)
            labels = y[sample]
            if labels.min() != labels.max():
                samples.append(statistic(sample))
        if not samples:
            raise ValueError("All resamples were degenerate")
        lo, hi = np.quantile(samples, [0.025, 0.975])
        return Interval(float(baseline), float(lo), float(hi), len(samples), self.repeats)

    def discrimination(self, y: Vector, p: Vector) -> Interval:
        paired(y, p)
        return self.quantify(y, lambda i: auc(y[i], p[i]))

    def change(self, y: Vector, new: Vector, old: Vector) -> Interval:
        paired(y, new)
        paired(y, old)
        return self.quantify(y, lambda i: 100 * (auc(y[i], new[i]) - auc(y[i], old[i])))


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    @classmethod
    def count(cls, y: Vector, alerts: Vector) -> "Confusion":
        paired(y, alerts)
        binary(alerts)
        tp = int(y @ alerts)
        fp = int(alerts.sum()) - tp
        fn = int(y.sum()) - tp
        return cls(tp, fp, len(y) - tp - fp - fn, fn)

    @property
    def size(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def rates(self) -> dict[str, float | None]:
        return {
            "prevalence": ratio(self.tp + self.fn, self.size),
            "sensitivity": ratio(self.tp, self.tp + self.fn),
            "specificity": ratio(self.tn, self.tn + self.fp),
            "ppv": ratio(self.tp, self.tp + self.fp),
            "npv": ratio(self.tn, self.tn + self.fn),
            "alerts_per_100": ratio(100 * (self.tp + self.fp), self.size),
        }

    def benefit(self, threshold: float) -> float:
        if not 0 < threshold < 1:
            raise ValueError("Decision threshold must be in the open unit interval")
        return (self.tp - self.fp * threshold / (1 - threshold)) / self.size


def operating(y: Vector, p: Vector) -> dict[str, Any]:
    paired(y, p)
    alerts = (p > THRESHOLD).astype(float)
    counts = Confusion.count(y, alerts)
    uncertain = (p >= BAND[0]) & (p <= BAND[1])
    return {
        **asdict(counts),
        **counts.rates(),
        "abstentions": int(uncertain.sum()),
        "net_benefit": counts.benefit(THRESHOLD),
    }


def decision_curve(
    y: Vector, p: Vector, reported: Vector, grid: Sequence[float]
) -> list[dict[str, float]]:
    paired(y, p)
    documentation = Confusion.count(y, reported)
    all_positive = Confusion.count(y, np.ones_like(y))
    results = []
    for t in grid:
        model = Confusion.count(y, (p > t).astype(float))
        results.append(
            {
                "threshold": t,
                "graph": model.benefit(t),
                "documentation": documentation.benefit(t),
                "all": all_positive.benefit(t),
                "none": 0.0,
            }
        )
    return results


def reliability(y: Vector, p: Vector, bins: int) -> dict[str, Any]:
    paired(y, p)
    if bins < 2:
        raise ValueError("Two or more calibration bins required")
    index = np.minimum((p * bins).astype(int), bins - 1)
    points = []
    error = 0.0
    for k in np.unique(index):
        use = index == k
        size = int(use.sum())
        mean = float(p[use].mean())
        observed = float(y[use].mean())
        error += size * abs(mean - observed)
        points.append({"bin": int(k), "n": size, "mean": mean, "observed": observed})
    return {"ece": error / len(y), "points": points, "brier": float(np.mean((p - y) ** 2))}


def log_odds(p: Vector) -> Vector:
    return np.asarray(logit(unit(p).clip(1e-8, 1 - 1e-8)), dtype=np.float64)


def logistic_cost(z: Vector, y: Vector) -> float:
    return float((np.logaddexp(0, z) - y * z).mean())


def scale_parameter(y: Vector, z: Vector) -> float:
    binary(vector(y))
    if vector(z).shape != y.shape or y.min() == y.max():
        raise ValueError("Local calibration requires paired observations in both classes")
    result = minimize_scalar(lambda a: logistic_cost(z * a, y), bounds=(0.05, 20), method="bounded")
    if not result.success:
        raise ArithmeticError("Local scaling failed")
    return float(result.x)


def calibration(y: Vector, p: Vector) -> dict[str, float | None]:
    paired(y, p)
    z = log_odds(p)
    if y.min() == y.max():
        return {"slope": None, "intercept": None, "in_large": None}
    offset = minimize_scalar(lambda a: logistic_cost(z + a, y), bounds=(-40, 40), method="bounded")
    result: dict[str, float | None] = {
        "slope": None,
        "intercept": None,
        "in_large": float(offset.x),
    }
    if np.ptp(z) < 1e-12:
        return result
    yes = z[y == 1]
    no = z[y == 0]
    if yes.min() >= no.max() or yes.max() <= no.min():
        return result
    x = np.column_stack([np.ones(len(z)), z])

    def loss(beta: Vector) -> tuple[float, Vector]:
        scores = x @ beta
        gradient = x.T @ (expit(scores) - y) / len(y)
        return logistic_cost(scores, y), gradient

    fit = minimize(loss, np.array([0.0, 1.0]), jac=True, method="BFGS")
    if fit.success:
        result.update(intercept=float(fit.x[0]), slope=float(fit.x[1]))
    return result


def summary(
    y: Vector, p: Vector, clusters: Sequence[int], seed: int, bins: int, repeats: int = RESAMPLES
) -> dict[str, Any]:
    table = operating(y, p)
    table.update(reliability(y, p, bins))
    table.update(calibration(y, p))
    table["n"] = len(y)
    table["patients"] = len(set(clusters))
    plan = ClusterPlan(clusters, seed, repeats)
    table["auroc"] = None
    if y.min() != y.max():
        table["auroc"] = asdict(plan.discrimination(y, p))
    verify_summary(y, p, clusters, table, bins)
    return table


def criteria(external: dict[str, Any], silent: dict[str, Any]) -> dict[str, bool | None]:
    d = external["auroc"]
    slope = external["slope"]
    ppv = silent["ppv"]
    burden = silent["alerts_per_100"]
    return {
        "external_discrimination": (
            None if d is None else d["estimate"] >= 0.8 and d["lower"] > 0.75
        ),
        "alert_budget": None if burden is None else burden < 40,
        "external_slope": None if slope is None else 0.85 <= slope <= 1.15,
        "positive_value": None if ppv is None else ppv > 0.4,
    }


def quantiles(values: Sequence[float]) -> dict[str, float]:
    x = vector(values)
    levels = [0.25, 0.5, 0.75, 0.95]
    return {f"p{int(level*100)}": float(np.quantile(x, level)) for level in levels}


def stability(base: Vector, current: Vector, bins: int) -> float:
    vector(base)
    vector(current)
    if bins < 2:
        raise ValueError("Insufficient stability bins")
    cuts = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)[1:-1]))

    def density(x: Vector) -> Vector:
        indices = np.searchsorted(cuts, x, side="right")
        counts = np.bincount(indices, minlength=len(cuts) + 1).astype(float)
        return (counts + 0.5) / (len(x) + 0.5 * len(counts))

    expected = density(base)
    actual = density(current)
    return float(((actual - expected) * np.log(actual / expected)).sum())
