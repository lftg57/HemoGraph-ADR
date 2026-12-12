from collections import Counter
from math import exp, fsum, isclose, log1p
from typing import Any, Sequence

import torch
from torch import Tensor

from acquisition import environments, objective
from duplex import ZONES
from fit import Training
from flow import Batch, Exchange, HemoGraph, pack, probabilities
from partition import Case
from protocol import DIAMETER, ENVIRONMENTS, REFLUX, Settings, Variant


def alignment(cases: Sequence[Case], batch: Batch, variant: Variant) -> None:
    if batch.size != len(cases):
        raise ArithmeticError("Unexpected number of limbs")
    expected_nodes = sum(len(c.graph.nodes) for c in cases)
    if tuple(batch.values.shape) != (expected_nodes, 7):
        raise ArithmeticError("Measurement matrix dimensions disagree")
    if not torch.isfinite(batch.values).all():
        raise ArithmeticError("Unusable measurement magnitude")
    values = batch.values.tolist()
    groups = batch.group.tolist()
    membership = batch.limb.tolist()
    labels = batch.targets.tolist()
    expected_edges: Counter[tuple[int, int, int, bool]] = Counter()
    cursor = 0
    for patient, case in enumerate(cases):
        expected = case.target.final
        if variant == Variant.RAW:
            if case.target.preliminary is None:
                raise ValueError("Missing preliminary assessment")
            expected = case.target.preliminary
        if tuple(labels[patient]) != expected:
            raise ArithmeticError("Zone order or grade changed during packing")
        for link in case.graph.links:
            key = cursor + link.start, cursor + link.end, int(link.kind), link.observed
            expected_edges[key] += 1
        for node in case.graph.nodes:
            x = values[cursor]
            if groups[cursor] != node.group or membership[cursor] != patient:
                raise ArithmeticError("Anatomical assignment changed")
            if not isclose(x[3], node.level, abs_tol=1e-7):
                raise ArithmeticError("Anatomical level changed")
            measured = (node.reflux, node.diameter, node.direction)
            restored = (x[0] * REFLUX, x[1] * DIAMETER, x[2])
            for k, value in enumerate(measured):
                present = x[k + 4]
                if value is None:
                    if present or restored[k]:
                        raise ArithmeticError("Unmeasured value marked as observed")
                elif present != 1 or not isclose(restored[k], value, rel_tol=1e-6, abs_tol=1e-7):
                    raise ArithmeticError("Duplex measurement does not round trip")
            cursor += 1
    actual = Counter(
        zip(
            batch.source.tolist(),
            batch.destination.tolist(),
            batch.relation.tolist(),
            batch.present.tolist(),
            strict=True,
        )
    )
    if actual != expected_edges:
        raise ArithmeticError("Topology changed during packing")


def acquisition_invariants(original: Batch, views: list[Batch], variant: Variant) -> None:
    expected = 1 if variant in {Variant.PLAIN, Variant.JITTER} else ENVIRONMENTS
    if len(views) != expected:
        raise ArithmeticError("Environment count mismatch")
    for view in views:
        for field in ("group", "limb", "source", "destination", "relation", "targets"):
            if not torch.equal(getattr(view, field), getattr(original, field)):
                raise ArithmeticError("Acquisition conditions changed anatomy or labels")
        if not torch.equal(view.values[:, 3], original.values[:, 3]):
            raise ArithmeticError("Acquisition conditions changed segment levels")
        if (view.present & ~original.present).any():
            raise ArithmeticError("Unobserved link activated")
        masks = view.values[:, 4:]
        if (masks > original.values[:, 4:]).any():
            raise ArithmeticError("Missing measurement acquired a value")
        if view.values[:, :3][masks == 0].any():
            raise ArithmeticError("Nonzero data under a missing indicator")
        if (view.values[:, :2] < 0).any():
            raise ArithmeticError("Negative measurement")
        if not torch.isfinite(view.weights).all() or (view.weights <= 0).any():
            raise ArithmeticError("Invalid environment weighting")
        if not torch.isfinite(view.values).all():
            raise ArithmeticError("Nonfinite measurement after perturbation")


def direct_risk(logits: Tensor, view: Batch) -> float:
    weights = view.weights.tolist()
    labels = view.targets.tolist()
    costs = []
    for weight, grades, outputs in zip(weights, labels, logits.detach().tolist(), strict=True):
        terms = []
        for grade, thresholds in zip(grades, outputs, strict=True):
            for k, value in enumerate(thresholds):
                signed = -value if grade > k else value
                terms.append(max(0, signed) + log1p(exp(-abs(signed))))
        costs.append(weight * fsum(terms) / len(terms))
    return fsum(costs) / fsum(weights)


def ordinal_invariants(logits: Tensor, view: Batch, binary: bool) -> None:
    cuts = 1 if binary else 3
    if tuple(logits.shape) != (view.size, len(ZONES), cuts):
        raise ArithmeticError("Unexpected score dimensions")
    if not torch.isfinite(logits).all():
        raise ArithmeticError("Nonfinite grade output")
    if cuts > 1 and (logits[..., 1:] > logits[..., :-1]).any():
        raise ArithmeticError("Inverted ordinal thresholds")
    mass = probabilities(logits)
    if (mass < 0).any():
        raise ArithmeticError("Negative probability mass")
    total = mass.sum(-1)
    if not torch.allclose(total, torch.ones_like(total), atol=1e-6):
        raise ArithmeticError("Grade probability mass differs from one")
    for cut in range(cuts):
        marginal = mass[..., cut + 1 :].sum(-1)
        reference = torch.special.expit(logits[..., cut])
        if not torch.allclose(marginal, reference, atol=1e-6):
            raise ArithmeticError("Grade probability mismatch")


@torch.no_grad()
def verify_risk(model: HemoGraph, views: list[Batch], risk: Tensor, loss: Tensor) -> float:
    discrepancies: list[float] = []
    for view, value in zip(views, risk.tolist(), strict=True):
        output = model(view)
        ordinal_invariants(output, view, model.variant == Variant.BINARY)
        measured = direct_risk(output, view)
        if not isclose(measured, value, rel_tol=1e-5, abs_tol=1e-6):
            raise ArithmeticError("Grade likelihood differs from direct calculation")
        discrepancies.append(abs(measured - value))
    if float(loss.detach()) != max(risk.tolist()):
        raise ArithmeticError("Selected loss differs from worst acquisition risk")
    return max(discrepancies)


def verify_messages(model: HemoGraph, batch: Batch) -> float:
    if model.pooled:
        raise ValueError("Relational layers required")
    with torch.no_grad():
        states = model.encode(batch.values) + model.anatomy(batch.group)
        differences = []
        for layer in model.exchange:
            if not isinstance(layer, Exchange) or layer.symmetric:
                raise ValueError("Directed exchange required")
            actual = layer.messages(states, batch)
            direct = torch.zeros_like(actual)
            degree = [0] * len(states)
            active = batch.present.nonzero().flatten().tolist()
            for index in active:
                src = int(batch.source[index])
                dst = int(batch.destination[index])
                kind = int(batch.relation[index])
                matrix = layer.kernels[kind]
                direct[src] += matrix.T @ states[dst]
                degree[src] += 1
            for j, count in enumerate(degree):
                if count:
                    direct[j] /= count
            residual = (direct - actual).abs()
            if not torch.allclose(direct, actual, atol=2e-6, rtol=1e-5):
                raise ArithmeticError("Directed aggregation mismatch")
            differences.append(float(residual.max()))
            states = layer(states, batch)
        return max(differences)


def verify_update(cases: Sequence[Case], cfg: Settings) -> dict[str, Any]:
    job = Training(cfg, Variant.FULL, cases)
    selected = cases[: cfg.batch]
    batch = pack(selected)
    alignment(selected, batch, job.variant)
    message_error = verify_messages(job.model, batch)
    views = environments(batch, cfg, job.variant, job.rng)
    acquisition_invariants(batch, views, job.variant)
    loss, risk = objective(job.model, views)
    error = verify_risk(job.model, views, risk, loss)
    parameters = list(job.model.parameters())
    before = [param.detach().clone() for param in parameters]
    torch.autograd.backward(loss)
    active = 0
    for param in parameters:
        if param.grad is None:
            raise ArithmeticError("Disconnected training parameter")
        if not torch.isfinite(param.grad).all():
            raise ArithmeticError("Invalid derivative")
        active += int(bool(param.grad.abs().sum()))
    if not active:
        raise ArithmeticError("Zero gradient throughout graph")
    norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.clip, error_if_nonfinite=True)
    job.optimizer.step()
    changes = []
    for prior, param in zip(before, parameters, strict=True):
        current = param.detach()
        if not torch.isfinite(current).all():
            raise ArithmeticError("Nonfinite parameter after update")
        changes.append(float(torch.linalg.vector_norm(current - prior)))
    if not any(changes):
        raise ArithmeticError("Optimizer did not change model")
    return {
        "limbs": batch.size,
        "environments": len(views),
        "active_parameter_groups": active,
        "gradient_norm": float(norm),
        "update_norm": fsum(change**2 for change in changes) ** 0.5,
        "maximum_risk_discrepancy": error,
        "maximum_message_discrepancy": message_error,
    }
