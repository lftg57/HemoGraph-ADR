import json
import math
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterator

from protocol import DIAMETER, REFLUX


class Group(IntEnum):
    COMMON_FEMORAL = 0
    FEMORAL = 1
    POPLITEAL = 2
    TIBIAL = 3
    PERONEAL = 4
    GSV_ABOVE = 5
    GSV_BELOW = 6
    SMALL_SAPHENOUS = 7
    MUSCULAR = 8
    SKIN = 9
    MEDIAL = 10
    POSTERIOR = 11
    LATERAL = 12
    FOSSA = 13
    THIGH = 14


class Relation(IntEnum):
    OUTWARD = 0
    INWARD = 1
    AXIAL = 2
    TRUNK = 3
    TERRITORY = 4


ZONES = tuple(g for g in Group if g >= Group.MEDIAL)
DEEP = frozenset(g for g in Group if g <= Group.PERONEAL or g == Group.MUSCULAR)
SURFACE = frozenset((Group.GSV_ABOVE, Group.GSV_BELOW, Group.SMALL_SAPHENOUS))
TYPES = {
    Relation.OUTWARD: ((DEEP, SURFACE), (DEEP, ZONES), (ZONES, SURFACE)),
    Relation.INWARD: ((SURFACE, DEEP), (SURFACE, ZONES), (ZONES, DEEP)),
    Relation.AXIAL: ((DEEP, DEEP),),
    Relation.TRUNK: ((SURFACE, SURFACE),),
    Relation.TERRITORY: ((ZONES, (Group.SKIN,)),),
}


def quantity(value: object, maximum: float = math.inf) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError("Numeric field required")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= maximum:
        raise ValueError("Measurement out of range")
    return result


def integer(value: object, maximum: int) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("Invalid integer field")
    return value


def flag(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("Expected a boolean")
    return value


def fields(row: dict[str, Any], required: str, optional: str = "") -> None:
    keys = set(required.split())
    if not keys <= row.keys() or row.keys() - keys - set(optional.split()):
        raise ValueError("Record fields do not match the schema")


def objects(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Repeated object key")
    return row


def rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=objects)
            except ValueError:
                raise ValueError(f"Malformed record {number}") from None
            if not isinstance(row, dict):
                raise ValueError(f"Object required at record {number}")
            yield row


@dataclass(frozen=True)
class Segment:
    group: Group
    level: float
    reflux: float | None
    diameter: float | None
    direction: int | None

    @property
    def observed(self) -> bool:
        return any(v is not None for v in (self.reflux, self.diameter, self.direction))

    @property
    def criterion(self) -> bool | None:
        if self.group not in ZONES:
            raise ValueError("Only perforators have a zone criterion")
        if self.reflux is None or self.diameter is None:
            return None
        return self.reflux >= REFLUX and self.diameter >= DIAMETER

    @classmethod
    def parse(cls, row: dict[str, Any]) -> "Segment":
        fields(row, "group level reflux_ms diameter_mm direction")
        group = Group[row["group"]]
        level = quantity(row["level"], 1)
        reflux = row["reflux_ms"]
        diameter = row["diameter_mm"]
        direction = row["direction"]
        if reflux is not None:
            reflux = quantity(reflux)
        if diameter is not None:
            diameter = quantity(diameter)
        if direction is not None and (type(direction) is not int or direction not in (-1, 0, 1)):
            raise ValueError("Unknown flow direction")
        return cls(group, level, reflux, diameter, direction)


@dataclass(frozen=True, order=True)
class Link:
    start: int
    end: int
    kind: Relation
    observed: bool

    @classmethod
    def parse(cls, row: dict[str, Any], nodes: tuple[Segment, ...]) -> "Link":
        fields(row, "start end kind observed")
        start = integer(row["start"], len(nodes) - 1)
        end = integer(row["end"], len(nodes) - 1)
        if start == end:
            raise ValueError("Anatomical link cannot be a self loop")
        kind = Relation[row["kind"]]
        a, b = nodes[start].group, nodes[end].group
        if not any(a in left and b in right for left, right in TYPES[kind]):
            raise ValueError("Link violates anatomical groups")
        return cls(start, end, kind, flag(row["observed"]))


@dataclass(frozen=True)
class Anatomy:
    nodes: tuple[Segment, ...]
    links: tuple[Link, ...]

    @classmethod
    def parse(cls, row: dict[str, Any]) -> "Anatomy":
        fields(row, "segments links")
        nodes = tuple(Segment.parse(item) for item in row["segments"])
        if not nodes:
            raise ValueError("Empty study")
        links = tuple(Link.parse(item, nodes) for item in row["links"])
        unique = {(e.start, e.end, e.kind) for e in links}
        if len(unique) != len(links):
            raise ValueError("Duplicate anatomical edge")
        return cls(nodes, links)

    def zone_criteria(self) -> tuple[bool | None, ...]:
        result: list[bool | None] = []
        for zone in ZONES:
            values = [node.criterion for node in self.nodes if node.group == zone]
            if True in values:
                result.append(True)
            elif not values or None in values:
                result.append(None)
            else:
                result.append(False)
        return tuple(result)

    @property
    def complete(self) -> bool:
        return all(e.observed for e in self.links) and bool(self.links)

    def coverage(self) -> float | None:
        calf = {
            Group.MUSCULAR,
            Group.TIBIAL,
            Group.PERONEAL,
            Group.MEDIAL,
            Group.POSTERIOR,
            Group.LATERAL,
        }
        mapped = [n.observed for n in self.nodes if n.group in calf]
        return sum(mapped) / len(mapped) if mapped else None

    def short_paths(self) -> tuple[tuple[int, int, int], ...]:
        inbound: dict[int, set[int]] = {}
        outbound: dict[int, set[int]] = {}
        for link in self.links:
            if not link.observed:
                continue
            if link.kind == Relation.OUTWARD and self.nodes[link.start].group in DEEP:
                inbound.setdefault(link.end, set()).add(link.start)
            if link.kind == Relation.TERRITORY:
                outbound.setdefault(link.start, set()).add(link.end)
        paths = []
        for index in inbound.keys() & outbound.keys():
            node = self.nodes[index]
            if node.reflux is None or node.reflux < REFLUX:
                continue
            for source in inbound[index]:
                for skin in outbound[index]:
                    paths.append((source, index, skin))
        return tuple(sorted(paths))


Grades = tuple[int, ...]


def grades(values: list[int]) -> Grades:
    if len(values) != len(ZONES):
        raise ValueError("One grade per perforator zone required")
    return tuple(integer(value, 3) for value in values)


@dataclass(frozen=True)
class Reference:
    final: Grades
    preliminary: Grades | None
    readers: tuple[Grades, ...]

    @property
    def involved(self) -> bool:
        return max(self.final) > 0

    @property
    def zones(self) -> frozenset[Group]:
        return frozenset(z for z, g in zip(ZONES, self.final, strict=True) if g)

    @classmethod
    def parse(cls, row: dict[str, Any]) -> "Reference":
        fields(row, "final", "preliminary readers")
        final = grades(row["final"])
        raw = grades(row["preliminary"]) if "preliminary" in row else None
        readers = tuple(grades(v) for v in row.get("readers", []))
        if readers:
            if len(readers) not in (2, 3):
                raise ValueError("Two or three blinded assessments required")
            for grade, *votes in zip(final, *readers, strict=True):
                if sum(bool(v) == bool(grade) for v in votes) < 2:
                    raise ValueError("Involvement lacks majority support")
        return cls(final, raw, readers)


def collapse(assessments: list[tuple[Group, int]]) -> Grades:
    result = [0] * len(ZONES)
    for zone, value in assessments:
        index = ZONES.index(zone)
        result[index] = max(result[index], integer(value, 3))
    return tuple(result)
