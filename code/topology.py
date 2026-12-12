from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from disclosure import Minimum
from duplex import DEEP, SURFACE, ZONES, Anatomy, Group, Relation
from partition import Case
from protocol import DIAMETER, REFLUX, ROUNDS


@dataclass(frozen=True)
class Reach:
    distance: dict[int, int]
    shortest: dict[int, int]

    def nearest(self, targets: set[int]) -> int | None:
        distances = [self.distance[node] for node in targets if node in self.distance]
        return min(distances) if distances else None

    def multiplicity(self, targets: set[int]) -> int:
        best = self.nearest(targets)
        if best is None:
            return 0
        return sum(self.shortest[t] for t in targets if self.distance.get(t) == best)


class Network:
    def __init__(self, graph: Anatomy):
        self.graph = graph
        self.groups: dict[Group, set[int]] = defaultdict(set)
        self.forward: dict[int, set[int]] = defaultdict(set)
        self.backward: dict[int, set[int]] = defaultdict(set)
        self.skin: dict[int, set[int]] = defaultdict(set)
        self.kinds: dict[tuple[int, int], set[Relation]] = defaultdict(set)
        self.observed = set()
        for index, node in enumerate(graph.nodes):
            self.groups[node.group].add(index)
            if node.observed:
                self.observed.add(index)
        for edge in graph.links:
            if not edge.observed:
                continue
            self.kinds[edge.start, edge.end].add(edge.kind)
            self.forward[edge.start].add(edge.end)
            self.backward[edge.end].add(edge.start)
            if edge.kind == Relation.TERRITORY:
                self.skin[edge.start].add(edge.end)
        self.deep = self.indices(DEEP)
        self.trunks = self.indices(SURFACE)
        self.crossings = self.indices(ZONES)

    def indices(self, kinds: Iterable[Group]) -> set[int]:
        return {i for kind in kinds for i in self.groups[kind]}

    def trace(self, starts: set[int], reverse: bool = False) -> Reach:
        edges = self.backward if reverse else self.forward
        pending = deque(starts)
        distance = dict.fromkeys(starts, 0)
        count = dict.fromkeys(starts, 1)
        while pending:
            node = pending.popleft()
            following = distance[node] + 1
            for neighbor in edges[node]:
                if neighbor not in distance:
                    distance[neighbor] = following
                    count[neighbor] = count[node]
                    pending.append(neighbor)
                elif distance[neighbor] == following:
                    count[neighbor] += count[node]
        return Reach(distance, count)

    def component_sizes(self) -> list[int]:
        remaining = set(range(len(self.graph.nodes)))
        sizes = []
        while remaining:
            seed = remaining.pop()
            stack = [seed]
            size = 0
            while stack:
                node = stack.pop()
                size += 1
                reached = (self.forward[node] | self.backward[node]) & remaining
                remaining.difference_update(reached)
                stack.extend(reached)
            sizes.append(size)
        return sorted(sizes, reverse=True)

    def isolated(self) -> set[int]:
        return {
            j for j in range(len(self.graph.nodes)) if not self.forward[j] and not self.backward[j]
        }

    def territory(self, zone: Group) -> set[int]:
        return {t for i in self.groups[zone] for t in self.skin[i]}

    def paired_measurements(self, zone: Group) -> set[int]:
        paired = set()
        for i in self.groups[zone]:
            node = self.graph.nodes[i]
            if node.reflux is not None and node.diameter is not None:
                paired.add(i)
        return paired

    def direct(self, zone: Group) -> set[int]:
        result = set()
        for index in self.groups[zone]:
            if not self.skin[index]:
                continue
            for neighbor in self.backward[index] & self.deep:
                if Relation.OUTWARD in self.kinds[neighbor, index]:
                    result.add(index)
        return result

    def evidence(self, zone: Group) -> str:
        paired = self.paired_measurements(zone)
        if not paired:
            return "unknown"
        reflux = False
        diameter = False
        for index in paired:
            segment = self.graph.nodes[index]
            if segment.reflux is None or segment.diameter is None:
                raise ArithmeticError("Incomplete pair")
            long = segment.reflux >= REFLUX
            wide = segment.diameter >= DIAMETER
            if long and wide:
                return "both"
            reflux |= long
            diameter |= wide
        if reflux and diameter:
            return "different_segments"
        if reflux:
            return "reflux_only"
        if diameter:
            return "diameter_only"
        return "neither"

    def transmission(self, zone: Group) -> str:
        origins = self.groups[zone]
        if not origins:
            return "missing_zone"
        route = self.trace(origins)
        nearest = route.nearest(self.observed - origins)
        if nearest is None:
            return "no_context"
        if nearest > ROUNDS:
            return "beyond_rounds"
        return "within_rounds"

    def drainage(self, zone: Group) -> str:
        connected = {node for node in self.groups[zone] if self.skin[node]}
        if not connected:
            return "no_territory"
        ancestors = self.trace(connected, reverse=True)
        upstream = ancestors.nearest(self.deep)
        if upstream is None:
            return "no_deep_path"
        if self.direct(zone):
            return "direct"
        if upstream + 1 <= ROUNDS:
            return "indirect"
        return "long"

    def coverage(self) -> dict[str, bool]:
        isolated = self.isolated()
        components = self.component_sizes()
        skin = self.groups[Group.SKIN]
        supply = self.trace(self.deep)
        drain = self.trace(self.trunks)
        nearest = supply.nearest(skin)
        return {
            "multiple_components": len(components) > 1,
            "isolated_measured": bool(self.observed & isolated),
            "isolated_perforator": bool(self.crossings & isolated),
            "missing_deep": not self.deep,
            "missing_skin": not skin,
            "missing_trunk": not self.trunks,
            "outward_reaches_skin": nearest is not None,
            "outward_within_rounds": nearest is not None and nearest <= ROUNDS,
            "multiple_shortest_connections": supply.multiplicity(skin) > 1,
            "trunk_reaches_deep": drain.nearest(self.deep) is not None,
            "parallel_types": any(len(kinds) > 1 for kinds in self.kinds.values()),
            "reciprocal": any((b, a) in self.kinds for a, b in self.kinds),
        }


def topology_summary(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any]:
    if not minimum.disclose(cases):
        raise ValueError("Insufficient observations for connectivity review")
    coverage: dict[str, list[bool]] = defaultdict(list)
    drainage: dict[Group, list[str]] = defaultdict(list)
    context: dict[Group, list[str]] = defaultdict(list)
    measurements: dict[Group, list[str]] = defaultdict(list)
    for case in cases:
        graph = Network(case.graph)
        for key, value in graph.coverage().items():
            coverage[key].append(value)
        for zone in ZONES:
            drainage[zone].append(graph.drainage(zone))
            context[zone].append(graph.transmission(zone))
            measurements[zone].append(graph.evidence(zone))
    paths = ("no_territory", "no_deep_path", "direct", "indirect", "long")
    inputs = ("missing_zone", "no_context", "beyond_rounds", "within_rounds")
    thresholds = (
        "unknown",
        "both",
        "different_segments",
        "reflux_only",
        "diameter_only",
        "neither",
    )
    zones = {}
    for zone in ZONES:
        zones[zone.name] = {
            "deep_to_skin": minimum.distribution(cases, drainage[zone], paths),
            "reflux_context": minimum.distribution(cases, context[zone], inputs),
            "paired_thresholds": minimum.distribution(cases, measurements[zone], thresholds),
        }
    return {
        "rounds": ROUNDS,
        "coverage": {k: minimum.binary(cases, v) for k, v in coverage.items()},
        "zones": zones,
    }
