import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np
import torch

from duplex import Group
from evidence import ClusterPlan, Vector, auc, operating
from fit import Training, batches
from flow import Batch, pack
from partition import Case, disjoint
from protocol import DIAMETER, REFLUX, RESAMPLES


@dataclass(frozen=True)
class Stress:
    omit: float
    milliseconds: float
    millimetres: float
    pressure: float

    def __post_init__(self) -> None:
        parameters = (self.omit, self.milliseconds, self.millimetres, self.pressure)
        if not all(math.isfinite(x) for x in parameters):
            raise ValueError("Finite perturbations required")
        if not 0 <= self.omit <= 1 or min(self.milliseconds, self.millimetres) < 0:
            raise ValueError("Invalid perturbation range")
        if abs(self.pressure) >= 1:
            raise ValueError("Invalid diameter shift")


def thin(b: Batch, condition: Stress, rng: torch.Generator) -> Batch:
    x = b.values.clone()
    select = torch.zeros_like(b.group, dtype=torch.bool)
    for group in (
        Group.TIBIAL,
        Group.PERONEAL,
        Group.MUSCULAR,
        Group.MEDIAL,
        Group.POSTERIOR,
        Group.LATERAL,
    ):
        select |= b.group == group
    draws = torch.rand(len(x), generator=rng).to(x.device)
    drop = select & (draws < condition.omit)
    x[drop, 4:] = 0
    error = torch.randn(len(x), 2, generator=rng).to(x.device)
    x[:, 0] += error[:, 0] * condition.milliseconds / REFLUX
    x[:, 1] *= 1 + condition.pressure
    x[:, 1] += error[:, 1] * condition.millimetres / DIAMETER
    x[:, :2].clamp_min_(0)
    x[:, :3] *= x[:, 4:]
    present = b.present & ~drop[b.source] & ~drop[b.destination]
    return replace(b, values=x, present=present)


@torch.no_grad()
def perturbed_scores(trainer: Training, held: Sequence[Case], stress: Stress, seed: int) -> Vector:
    disjoint(trainer.cases, held)
    trainer.model.eval()
    rng = torch.Generator().manual_seed(seed)
    output = []
    for group in batches(held, trainer.cfg.batch):
        original = pack(group, device=trainer.device)
        batch = thin(original, stress, rng)
        logits = trainer.model(batch)[..., 0]
        output.append(logits.amax(1).sigmoid())
    return np.asarray(torch.cat(output).cpu().numpy(), dtype=float)


def gradient_study(
    trainer: Training,
    held: Sequence[Case],
    grid: Sequence[Stress],
    draws: int,
    repeats: int = RESAMPLES,
) -> list[dict[str, Any]]:
    if not held or draws < 1 or not grid:
        raise ValueError("Supply studies, perturbations and draws")
    if len(set(grid)) != len(grid):
        raise ValueError("Duplicate stress conditions")
    y = np.asarray([case.target.involved for case in held], dtype=float)
    if y.min() == y.max():
        raise ValueError("Both classes required for stress analysis")
    seed = trainer.cfg.seed
    base = perturbed_scores(trainer, held, Stress(0, 0, 0, 0), seed)
    reference = auc(y, base)
    clusters = ClusterPlan([case.cluster for case in held], seed, repeats)
    table = []
    for condition in grid:
        draw_scores = np.stack(
            [perturbed_scores(trainer, held, condition, seed + i) for i in range(draws)]
        )
        aucs = np.asarray([auc(y, p) for p in draw_scores])
        errors = np.asarray([float(np.mean((p - y) ** 2)) for p in draw_scores])
        mean = draw_scores.mean(axis=0)
        delta = clusters.change(y, mean, base)
        rates = operating(y, mean)
        table.append(
            {
                "omit": condition.omit,
                "reflux_sd": condition.milliseconds,
                "diameter_sd": condition.millimetres,
                "pressure": condition.pressure,
                "draws": draws,
                "baseline_auc": reference,
                "mean_auc": float(aucs.mean()),
                "lowest_auc": float(aucs.min()),
                "mean_brier": float(errors.mean()),
                "highest_brier": float(errors.max()),
                "probability_sd": float(draw_scores.std(0).mean()),
                "mean_score_change_pp": delta.estimate,
                "lower": delta.lower,
                "upper": delta.upper,
                "sensitivity": rates["sensitivity"],
                "specificity": rates["specificity"],
            }
        )
    return table


def matched_stress(
    randomised: Training,
    plain: Training,
    held: Sequence[Case],
    grid: Sequence[Stress],
    draws: int,
    repeats: int = RESAMPLES,
) -> dict[str, Any]:
    from protocol import Variant

    if randomised.variant != Variant.FULL or plain.variant != Variant.PLAIN:
        raise ValueError("Full and unrandomised arms required")
    if randomised.cfg != plain.cfg or randomised.signature != plain.signature:
        raise ValueError("Training conditions differ")
    if len(randomised.history) != len(plain.history) or not randomised.history:
        raise ValueError("Training horizons differ or are empty")
    left = gradient_study(randomised, held, grid, draws, repeats)
    right = gradient_study(plain, held, grid, draws, repeats)
    deltas = []
    for a, b in zip(left, right, strict=True):
        gain = a["mean_auc"] - b["mean_auc"]
        change = gain - (a["baseline_auc"] - b["baseline_auc"])
        deltas.append(
            {
                "auc_gain_pp": 100 * gain,
                "change_in_gain_pp": 100 * change,
                "brier_difference": a["mean_brier"] - b["mean_brier"],
            }
        )
    return {"full": left, "unrandomised": right, "contrasts": deltas}
