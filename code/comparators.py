from enum import StrEnum
from typing import Sequence

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn

from duplex import ZONES, Group
from evidence import Vector
from fit import batches, set_seed
from partition import Case, disjoint, trainable
from protocol import Settings


class Comparator(StrEnum):
    LOGISTIC = "logistic"
    BOOSTED = "boosted"
    TEXT = "text"
    CONSENSUS = "consensus"


def rule(case: Case) -> list[float]:
    candidates = [s for s in case.graph.nodes if s.group in ZONES]
    reflux = [n.reflux for n in candidates if n.reflux is not None]
    diameter = [n.diameter for n in candidates if n.diameter is not None]
    return [max(reflux, default=np.nan), max(diameter, default=np.nan)]


def tabulate(case: Case) -> list[float]:
    x = []
    for g in Group:
        nodes = [s for s in case.graph.nodes if s.group == g]
        x.append(float(len(nodes)))
        x.append(float(sum(n.observed for n in nodes)))
        for name in ("reflux", "diameter", "direction", "level"):
            values = [getattr(s, name) for s in nodes if getattr(s, name) is not None]
            if values:
                x.extend([float(np.mean(values)), float(max(values)), float(min(values))])
            else:
                x.extend([np.nan] * 3)
    return x


class ReportEncoder(nn.Module):
    def __init__(self, cfg: Settings):
        super().__init__()
        self.embeddings = nn.Embedding(cfg.vocabulary, cfg.width, padding_idx=0)
        self.positions = nn.Embedding(cfg.text_length, cfg.width)
        layer = nn.TransformerEncoderLayer(
            cfg.width, 4, 4 * cfg.width, dropout=0.1, batch_first=True
        )
        self.stack = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Linear(cfg.width, 1)

    def forward(self, ids: Tensor) -> Tensor:
        padding = ids.eq(0)
        positions = torch.arange(ids.size(1), device=ids.device)
        embeddings = self.embeddings(ids) + self.positions(positions)[None]
        states = self.stack(embeddings, src_key_padding_mask=padding)
        pooled = states.masked_fill(padding[:, :, None], 0).sum(1)
        mean = pooled / (~padding).sum(1, keepdim=True)
        logits: Tensor = self.output(mean)
        return logits.squeeze(1)


def tokenize(cases: Sequence[Case], cfg: Settings) -> Tensor:
    result = torch.zeros(len(cases), cfg.text_length, dtype=torch.long)
    for i, case in enumerate(cases):
        if not case.tokens or max(case.tokens) >= cfg.vocabulary:
            raise ValueError("Missing or out-of-range report tokens")
        tokens = case.tokens[: cfg.text_length]
        result[i, : len(tokens)] = torch.tensor(tokens)
    return result


def text_trial(train: Sequence[Case], held: Sequence[Case], cfg: Settings) -> Vector:
    set_seed(cfg.seed)
    model = ReportEncoder(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.rate, weight_decay=cfg.decay)
    rng = torch.Generator().manual_seed(cfg.seed)
    for _ in range(cfg.epochs):
        for chunk in batches(train, cfg.batch, rng):
            ids = tokenize(chunk, cfg)
            target = torch.tensor([c.target.involved for c in chunk], dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(ids), target)
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip, error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        output = [model(tokenize(chunk, cfg)).sigmoid() for chunk in batches(held, cfg.batch)]
    return np.asarray(torch.cat(output).numpy(), dtype=np.float64)


def comparison(
    name: Comparator, train: Sequence[Case], held: Sequence[Case], cfg: Settings
) -> Vector:
    trainable(train)
    disjoint(train, held)
    if not held:
        raise ValueError("No assessment data")
    if name == Comparator.CONSENSUS:
        if any(c.consensus is None for c in held):
            raise ValueError("Independent reader consensus required")
        return np.asarray([c.consensus for c in held], dtype=np.float64)
    if name == Comparator.TEXT:
        return text_trial(train, held, cfg)
    if name == Comparator.LOGISTIC:
        extract = rule
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=cfg.seed),
        )
    else:
        extract = tabulate
        model = HistGradientBoostingClassifier(
            random_state=cfg.seed, max_iter=100, early_stopping=False
        )
    x = np.asarray([extract(c) for c in train])
    y = np.asarray([c.target.involved for c in train], dtype=int)
    if np.unique(y).size != 2:
        raise ValueError("Comparator training requires both classes")
    model.fit(x, y)
    result = model.predict_proba(np.asarray([extract(c) for c in held]))
    return np.asarray(result[:, 1], dtype=np.float64)
