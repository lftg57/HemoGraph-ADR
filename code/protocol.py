from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from math import isfinite
from pathlib import Path

import yaml

ROUNDS = 4
ENVIRONMENTS = 6
THRESHOLD = 0.32
BAND = (0.28, 0.36)
RESAMPLES = 2000
REFLUX = 500
DIAMETER = 3.5


class Variant(StrEnum):
    FULL = "full"
    PLAIN = "without_randomisation"
    POOLED = "pooled"
    UNDIRECTED = "undirected"
    BINARY = "binary"
    NO_ZONE = "without_zone_features"
    LOCAL_OFF = "without_transfer"
    RAW = "unrefined"
    JITTER = "features_only"


@dataclass(frozen=True)
class Settings:
    width: int
    batch: int
    epochs: int
    rate: float
    decay: float
    seed: int
    folds: int
    clip: float
    omission: float
    reflux_sd: float
    diameter_sd: float
    shift: float
    prevalence_shift: float
    bins: int
    text_length: int
    vocabulary: int

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError(key)
            if type(self).__annotations__[key] is int and type(value) is not int:
                raise TypeError(key)
        if not self.width or self.width % 4:
            raise ValueError("Width must be a positive multiple of four")
        if min(self.batch, self.epochs, self.rate, self.clip) <= 0:
            raise ValueError("Positive training settings required")
        if min(self.folds, self.bins, self.text_length, self.vocabulary) < 2:
            raise ValueError("Insufficient resolution")
        if max(self.omission, self.shift, self.prevalence_shift) >= 1:
            raise ValueError("Fraction out of range")
        if self.seed >= 2**32:
            raise ValueError("Seed exceeds common random state range")


def settings(path: Path = Path("laboratory.yaml"), overrides: tuple[str, ...] = ()) -> Settings:
    raw = yaml.safe_load(path.read_text())
    if set(raw) != {"engineering_defaults"}:
        raise ValueError("Unexpected configuration sections")
    base = Settings(**raw["engineering_defaults"])
    changes = {}
    for field in overrides:
        key, value = field.split("=", 1)
        if key in changes or key not in asdict(base):
            raise ValueError("Unknown or repeated setting")
        changes[key] = yaml.safe_load(value)
    return replace(base, **changes)
