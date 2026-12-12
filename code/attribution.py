from dataclasses import replace
from typing import Any, Sequence

import torch
from torch import Tensor

from duplex import ZONES, Group, Relation
from fit import Training, batches
from flow import Batch, HemoGraph, pack
from partition import Case, disjoint


def allocate(batch: Batch, gradient: Tensor) -> Tensor:
    n = len(Group)
    keys = batch.limb * n + batch.group
    totals = gradient.new_zeros(batch.size * n, gradient.size(-1))
    totals.index_add_(0, keys, gradient)
    return totals.view(batch.size, n, -1)


def integrated(model: HemoGraph, b: Batch, steps: int) -> tuple[Tensor, Tensor]:
    if steps < 2:
        raise ValueError("Two or more integration steps required")
    baseline = b.values.clone()
    baseline[:, :3] = 0
    difference = b.values - baseline
    origin = replace(b, values=baseline)
    with torch.no_grad():
        before = model(origin)[..., 0]
        after = model(b)[..., 0]
    gradients = b.values.new_zeros(len(ZONES), *b.values.shape)
    for j in range(steps):
        alpha = (j + 0.5) / steps
        point = (baseline + alpha * difference).requires_grad_()
        logits = model(replace(b, values=point))[..., 0]
        for zone in range(len(ZONES)):
            derivative = torch.autograd.grad(
                logits[:, zone].sum(), point, retain_graph=zone < len(ZONES) - 1
            )[0]
            gradients[zone] += derivative.detach() / steps
    contributions = torch.stack([allocate(b, grad * difference) for grad in gradients], dim=1)
    residual = after - before - contributions.sum(dim=(2, 3))
    return contributions, residual


def attribution_table(trainer: Training, held: Sequence[Case], steps: int) -> dict[str, Any]:
    disjoint(trainer.cases, held)
    if not held:
        raise ValueError("No held-out observations")
    trainer.model.eval()
    magnitudes = []
    signed = []
    errors = []
    for cases in batches(held, trainer.cfg.batch):
        batch = pack(cases, device=trainer.device)
        terms, residual = integrated(trainer.model, batch, steps)
        magnitudes.append(terms[:, :, :, :3].abs().sum(0))
        signed.append(terms[:, :, :, :3].sum(0))
        errors.append(residual.abs().cpu())
    mean = torch.stack(magnitudes).sum(0) / len(held)
    direction = torch.stack(signed).sum(0) / len(held)
    result = {}
    for index, zone in enumerate(ZONES):
        result[zone.name] = {
            g.name: {"absolute": mean[index, g].tolist(), "signed": direction[index, g].tolist()}
            for g in Group
        }
    return {
        "feature_order": ["reflux", "diameter", "direction"],
        "steps": steps,
        "zones": result,
        "max_residual": float(torch.cat(errors).max()),
    }


def graph_profile(cases: Sequence[Case]) -> dict[str, Any]:
    if not cases:
        raise ValueError("Empty graph collection")
    nodes = torch.tensor([len(c.graph.nodes) for c in cases], dtype=torch.float64)
    links = torch.tensor([len(c.graph.links) for c in cases], dtype=torch.float64)

    def distribution(values: Tensor) -> dict[str, float]:
        return {
            "mean": float(values.mean()),
            "min": float(values.min()),
            "median": float(values.quantile(0.5)),
            "max": float(values.max()),
        }

    relations = {}
    groups = {}
    for rel in Relation:
        edges = [e for c in cases for e in c.graph.links if e.kind == rel]
        relations[rel.name] = {"count": len(edges), "observed": sum(e.observed for e in edges)}
    for g in Group:
        segments = [n for c in cases for n in c.graph.nodes if n.group == g]
        groups[g.name] = {
            "count": len(segments),
            "observed": sum(s.observed for s in segments),
            "reflux": sum(s.reflux is not None for s in segments),
            "diameter": sum(s.diameter is not None for s in segments),
            "direction": sum(s.direction is not None for s in segments),
        }
    return {
        "nodes": distribution(nodes),
        "links": distribution(links),
        "complete": sum(c.graph.complete for c in cases),
        "outward_two_edge_paths": sum(len(c.graph.short_paths()) for c in cases),
        "types": relations,
        "groups": groups,
    }
