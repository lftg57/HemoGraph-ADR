from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits

from duplex import Group
from flow import Batch, HemoGraph
from protocol import DIAMETER, ENVIRONMENTS, REFLUX, Settings, Variant


@dataclass(frozen=True)
class Conditions:
    frequency: float
    gain: float
    style: float
    noise: float
    mix: float
    timing: float

    @classmethod
    def sample(cls, rng: torch.Generator) -> "Conditions":
        u = torch.rand(6, generator=rng).tolist()
        return cls(5 + 7 * u[0], 2 * u[1] - 1, u[2], u[3], 2 * u[4] - 1, 2 * u[5] - 1)


def perturb(b: Batch, cfg: Settings, rng: torch.Generator, env: Conditions | None) -> Batch:
    x = b.values.clone()
    noise = torch.randn((len(x), 2), generator=rng).to(x.device)
    strength = 1.0 if env is None else 0.5 + env.noise
    x[:, 0] += noise[:, 0] * (cfg.reflux_sd / REFLUX) * strength
    x[:, 1] += noise[:, 1] * (cfg.diameter_sd / DIAMETER) * strength
    keep = b.present
    weights = b.weights
    if env is not None:
        x[:, 0] *= 1 + cfg.shift * env.timing
        x[:, 1] *= 1 + cfg.shift * env.gain
        visibility = (12 - env.frequency) / 7
        sensitive = (b.group >= Group.MEDIAL).float()
        probability = cfg.omission * (0.5 * visibility + env.style * (0.5 + sensitive))
        draw = torch.rand(len(x), generator=rng).to(x.device)
        dropped = (draw < probability.clamp_max(1)) & (b.group != Group.SKIN)
        x[dropped, 4:] = 0
        keep = keep & ~dropped[b.source] & ~dropped[b.destination]
        positive = b.targets.amax(1).gt(0).float()
        weights = weights * (1 + cfg.prevalence_shift * env.mix * (positive * 2 - 1))
    x[:, :2].clamp_min_(0)
    x[:, :3] *= x[:, 4:]
    return b.change(x, keep, weights)


def environments(b: Batch, cfg: Settings, variant: Variant, rng: torch.Generator) -> list[Batch]:
    if variant == Variant.PLAIN:
        return [b]
    if variant == Variant.JITTER:
        return [perturb(b, cfg, rng, None)]
    return [perturb(b, cfg, rng, Conditions.sample(rng)) for _ in range(ENVIRONMENTS)]


def ordinal_loss(logits: Tensor, b: Batch) -> Tensor:
    if logits.shape[:2] != b.targets.shape or logits.shape[-1] not in (1, 3):
        raise ValueError("Grade logits incompatible with supervision")
    cuts = torch.arange(logits.shape[-1], device=logits.device)
    labels = (b.targets.unsqueeze(-1) > cuts).to(logits.dtype)
    losses = binary_cross_entropy_with_logits(logits, labels, reduction="none")
    per_limb = losses.mean(dim=(1, 2))
    return (per_limb * b.weights).sum() / b.weights.sum()


def objective(model: HemoGraph, views: list[Batch]) -> tuple[Tensor, Tensor]:
    risks = torch.stack([ordinal_loss(model(batch), batch) for batch in views])
    return risks.amax(), risks.detach()
