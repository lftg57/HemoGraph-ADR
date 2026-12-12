import hashlib
import json
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from torch import Tensor

from acquisition import environments, objective
from flow import HemoGraph, pack
from partition import Case, trainable
from protocol import Settings, Variant


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fingerprint(cases: Sequence[Case]) -> str:
    digest = hashlib.sha256()
    for c in cases:
        digest.update(repr(c).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def batches(
    cases: Sequence[Case], batch: int, rng: torch.Generator | None = None
) -> Iterator[list[Case]]:
    indices = list(range(len(cases)))
    if rng is not None:
        indices = torch.randperm(len(cases), generator=rng).tolist()
    for offset in range(0, len(indices), batch):
        yield [cases[i] for i in indices[offset : offset + batch]]


def atomic(path: Path, payload: dict[str, Any], binary: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            if binary:
                torch.save(payload, handle)
            else:
                data = json.dumps(payload, allow_nan=False, indent=2)
                handle.write((data + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Update:
    loss: float
    gradient: float
    risks: tuple[float, ...]


@dataclass(frozen=True)
class Epoch:
    number: int
    samples: int
    updates: int
    mean_loss: float
    max_gradient: float


class Training:
    def __init__(self, cfg: Settings, variant: Variant, cases: Sequence[Case], device: str = "cpu"):
        trainable(cases)
        if variant == Variant.RAW and any(c.target.preliminary is None for c in cases):
            raise ValueError("Missing preliminary adjudications")
        set_seed(cfg.seed)
        self.cases = tuple(cases)
        self.signature = fingerprint(cases)
        self.cfg = cfg
        self.variant = variant
        self.device = device
        self.rng = torch.Generator().manual_seed(cfg.seed)
        self.model = HemoGraph(cfg.width, variant).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.rate, weight_decay=cfg.decay
        )
        self.history: list[Epoch] = []
        self.steps = 0

    def _update(self, cases: Sequence[Case]) -> Update:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        b = pack(cases, self.variant, self.device)
        views = environments(b, self.cfg, self.variant, self.rng)
        loss, risks = objective(self.model, views)
        if not torch.isfinite(risks).all():
            raise FloatingPointError("Nonfinite acquisition risk")
        torch.autograd.backward(loss)
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.clip, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.steps += 1
        return Update(float(loss.detach()), float(norm), tuple(risks.tolist()))

    def epoch(self) -> Epoch:
        if len(self.history) >= self.cfg.epochs:
            raise ValueError("Training schedule exhausted")
        total = 0.0
        gradient = 0.0
        start = self.steps
        for group in batches(self.cases, self.cfg.batch, self.rng):
            update = self._update(group)
            total += len(group) * update.loss
            gradient = max(gradient, update.gradient)
        n = len(self.cases)
        record = Epoch(len(self.history) + 1, n, self.steps - start, total / n, gradient)
        self.history.append(record)
        return record

    def store(self, path: Path) -> None:
        payload = {
            "format": 1,
            "settings": asdict(self.cfg),
            "variant": self.variant.value,
            "archive": self.signature,
            "steps": self.steps,
            "history": [asdict(item) for item in self.history],
            "parameters": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "randomisation": self.rng.get_state(),
            "torch": torch.get_rng_state(),
            "python": random.getstate(),
            "numpy": self.numpy_state(),
        }
        atomic(path, payload, True)

    @staticmethod
    def numpy_state() -> tuple[str, list[int], int, int, float]:
        kind, keys, pos, has, cache = np.random.get_state(legacy=True)
        return str(kind), np.asarray(keys).tolist(), int(pos), int(has), float(cache)

    def recover(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["format"] != 1 or payload["settings"] != asdict(self.cfg):
            raise ValueError("Training configuration mismatch")
        if payload["variant"] != self.variant.value or payload["archive"] != self.signature:
            raise ValueError("Different data or ablation")
        history = [Epoch(**row) for row in payload["history"]]
        if [item.number for item in history] != list(range(1, len(history) + 1)):
            raise ValueError("Epoch order mismatch")
        if sum(item.updates for item in history) != payload["steps"]:
            raise ValueError("Incomplete epoch state")
        self.model.load_state_dict(payload["parameters"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.rng.set_state(payload["randomisation"])
        torch.set_rng_state(payload["torch"])
        random.setstate(payload["python"])
        kind, keys, pos, has, cache = payload["numpy"]
        np.random.set_state((kind, np.array(keys, dtype=np.uint32), pos, has, cache))
        self.history = history
        self.steps = payload["steps"]

    def run(self, path: Path | None = None) -> None:
        while len(self.history) < self.cfg.epochs:
            self.epoch()
            if path:
                self.store(path)

    @torch.no_grad()
    def validation_logits(self, cases: Sequence[Case]) -> Tensor:
        self.model.eval()
        outputs = []
        for group in batches(cases, self.cfg.batch):
            b = pack(group, Variant.FULL, self.device)
            outputs.append(self.model(b).cpu())
        return torch.cat(outputs)
