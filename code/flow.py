from dataclasses import dataclass, replace
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from duplex import ZONES, Group, Relation, Segment
from partition import Case
from protocol import DIAMETER, REFLUX, ROUNDS, Variant


@dataclass(frozen=True)
class Batch:
    values: Tensor
    group: Tensor
    limb: Tensor
    source: Tensor
    destination: Tensor
    relation: Tensor
    present: Tensor
    targets: Tensor
    weights: Tensor

    @property
    def size(self) -> int:
        return self.targets.size(0)

    def change(self, values: Tensor, present: Tensor, weights: Tensor) -> "Batch":
        return replace(self, values=values, present=present, weights=weights)


def features(segment: Segment) -> list[float]:
    return [
        (segment.reflux or 0) / REFLUX,
        (segment.diameter or 0) / DIAMETER,
        float(segment.direction or 0),
        segment.level,
        float(segment.reflux is not None),
        float(segment.diameter is not None),
        float(segment.direction is not None),
    ]


def pack(cases: Sequence[Case], variant: Variant = Variant.FULL, device: str = "cpu") -> Batch:
    if not cases:
        raise ValueError("Empty batch")
    values: list[list[float]] = []
    groups = []
    limbs = []
    start = []
    end = []
    kinds = []
    observed = []
    labels = []
    for j, case in enumerate(cases):
        base = len(values)
        for node in case.graph.nodes:
            values.append(features(node))
            groups.append(int(node.group))
            limbs.append(j)
        for link in case.graph.links:
            start.append(base + link.start)
            end.append(base + link.end)
            kinds.append(int(link.kind))
            observed.append(link.observed)
        label = case.target.preliminary if variant == Variant.RAW else case.target.final
        if label is None:
            raise ValueError("Unrefined labels required")
        labels.append(label)

    def index(data: list[int]) -> Tensor:
        return torch.tensor(data, dtype=torch.long, device=device)

    return Batch(
        torch.tensor(values, dtype=torch.float32, device=device),
        index(groups),
        index(limbs),
        index(start),
        index(end),
        index(kinds),
        torch.tensor(observed, dtype=torch.bool, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
        torch.ones(len(cases), device=device),
    )


def average(x: Tensor, index: Tensor, size: int) -> Tensor:
    totals = x.new_zeros(size, x.size(-1)).index_add(0, index, x)
    counts = torch.bincount(index, minlength=size).clamp_min(1)
    return totals / counts[:, None]


class Exchange(nn.Module):
    def __init__(self, width: int, undirected: bool):
        super().__init__()
        self.symmetric = undirected
        count = len(Relation)
        self.kernels = nn.Parameter(torch.empty(count, width, width))
        for kernel in self.kernels:
            nn.init.xavier_uniform_(kernel)
        self.update = nn.GRUCell(width, width)
        self.norm = nn.LayerNorm(width)

    def messages(self, h: Tensor, b: Batch) -> Tensor:
        src = b.destination[b.present]
        dst = b.source[b.present]
        kind = b.relation[b.present]
        if self.symmetric:
            src, dst = torch.cat((src, dst)), torch.cat((dst, src))
            kind = torch.where(kind == Relation.INWARD, Relation.OUTWARD, kind).repeat(2)
        transformed = torch.bmm(h[src, None, :], self.kernels[kind]).squeeze(1)
        return average(transformed, dst, len(h))

    def forward(self, h: Tensor, b: Batch) -> Tensor:
        mail = self.messages(h, b)
        updated: Tensor = self.update(mail, h)
        result: Tensor = self.norm(updated + h)
        return result


class OrderedHead(nn.Module):
    def __init__(self, width: int, binary: bool):
        super().__init__()
        self.projection = nn.Linear(width, 1 if binary else 3)
        self.binary = binary

    def forward(self, hidden: Tensor) -> Tensor:
        raw: Tensor = self.projection(hidden)
        if self.binary:
            return raw
        first = raw[..., :1]
        gaps = F.softplus(raw[..., 1:]).cumsum(-1)
        return torch.cat([first, first - gaps], dim=-1)


def probabilities(logits: Tensor) -> Tensor:
    tail = logits.sigmoid()
    one = torch.ones_like(tail[..., :1])
    zero = torch.zeros_like(one)
    padded = torch.cat((one, tail, zero), dim=-1)
    return padded[..., :-1] - padded[..., 1:]


class HemoGraph(nn.Module):
    def __init__(self, width: int, variant: Variant):
        super().__init__()
        self.variant = variant
        self.encode = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width))
        self.anatomy = nn.Embedding(len(Group), width)
        self.pooled = variant == Variant.POOLED
        self.exchange = nn.ModuleList(
            Exchange(width, variant == Variant.UNDIRECTED)
            for _ in range(0 if self.pooled else ROUNDS)
        )
        self.zone = nn.Embedding(len(ZONES), width)
        channels = 2 if self.pooled else 3
        self.combine = nn.Sequential(
            nn.Linear(channels * width, width), nn.SiLU(), nn.LayerNorm(width)
        )
        self.head = OrderedHead(width, variant == Variant.BINARY)

    def states(self, b: Batch) -> Tensor:
        values = b.values
        if self.variant == Variant.NO_ZONE:
            values = values.masked_fill((b.group >= Group.MEDIAL)[:, None], 0)
        h: Tensor = self.encode(values) + self.anatomy(b.group)
        for layer in self.exchange:
            h = layer(h, b)
        return h

    def forward(self, b: Batch) -> Tensor:
        h = self.states(b)
        global_state = average(h, b.limb, b.size)
        identity = self.zone.weight.expand(b.size, -1, -1)
        channels = [global_state[:, None, :].expand_as(identity), identity]
        if not self.pooled:
            active = b.group >= Group.MEDIAL
            group = b.group[active] - int(Group.MEDIAL)
            index = b.limb[active] * len(ZONES) + group
            local = average(h[active], index, b.size * len(ZONES))
            channels.append(local.reshape_as(identity))
        combined = self.combine(torch.cat(channels, dim=-1))
        output: Tensor = self.head(combined)
        return output
