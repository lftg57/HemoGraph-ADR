from dataclasses import dataclass
from typing import Any, Sequence

from disclosure import Minimum
from duplex import ZONES, Grades, Group
from partition import Case


@dataclass(frozen=True)
class CrossTable:
    cells: tuple[tuple[int, ...], ...]

    @classmethod
    def build(cls, left: Sequence[int], right: Sequence[int], levels: int) -> "CrossTable":
        if levels < 2 or not left or len(left) != len(right):
            raise ValueError("Invalid rating dimensions")
        counts = [[0] * levels for _ in range(levels)]
        for a, b in zip(left, right, strict=True):
            if not 0 <= a < levels or not 0 <= b < levels:
                raise ValueError("Category outside rating scale")
            counts[a][b] += 1
        return cls(tuple(tuple(row) for row in counts))

    @property
    def size(self) -> int:
        return sum(map(sum, self.cells))

    @property
    def categories(self) -> range:
        return range(len(self.cells))

    def marginal(self) -> tuple[list[int], list[int]]:
        left = [sum(row) for row in self.cells]
        right = [sum(column) for column in zip(*self.cells, strict=True)]
        return left, right

    def disagreement(self, power: int) -> tuple[float, float]:
        row, column = self.marginal()
        observed = expected = 0.0
        for i in self.categories:
            for j in self.categories:
                if i == j:
                    continue
                distance = abs(i - j) ** power
                observed += distance * self.cells[i][j]
                expected += distance * row[i] * column[j]
        return observed / self.size, expected / self.size**2

    def kappa(self, power: int) -> float | None:
        observed, expected = self.disagreement(power)
        return 1 - observed / expected if expected else None

    def summary(self) -> dict[str, Any]:
        same = sum(self.cells[i][i] for i in self.categories)
        increases = sum(self.cells[i][j] for i in self.categories for j in self.categories if i < j)
        decreases = self.size - same - increases
        mean_distance, _ = self.disagreement(1)
        data = {
            "counts": self.cells,
            "same": same,
            "higher": increases,
            "lower": decreases,
            "exact_fraction": same / self.size,
            "mean_absolute_difference": mean_distance,
            "kappa": self.kappa(0),
        }
        if len(self.cells) > 2:
            data.update(linear_kappa=self.kappa(1), quadratic_kappa=self.kappa(2))
        return data


def comparison_table(
    cases: Sequence[Case],
    first: Sequence[int],
    second: Sequence[int],
    levels: int,
    minimum: Minimum,
) -> dict[str, Any] | None:
    if not minimum.disclose(cases):
        return None
    cells: dict[tuple[int, int], set[int]] = {}
    for case, a, b in zip(cases, first, second, strict=True):
        cells.setdefault((a, b), set()).add(case.cluster)
    if any(len(patients) < minimum.patients for patients in cells.values()):
        return None
    return CrossTable.build(first, second, levels).summary()


def grade_pairs(
    cases: Sequence[Case], left: Sequence[Grades], right: Sequence[Grades], minimum: Minimum
) -> dict[str, Any]:
    maximum_left = [max(grades) for grades in left]
    maximum_right = [max(grades) for grades in right]
    positive_left = [int(g > 0) for g in maximum_left]
    positive_right = [int(g > 0) for g in maximum_right]
    per_zone = {}
    for index, zone in enumerate(ZONES):
        a = [grades[index] for grades in left]
        b = [grades[index] for grades in right]
        per_zone[zone.name] = comparison_table(cases, a, b, 4, minimum)
    first_sets = [{i for i, g in enumerate(row) if g > 0} for row in left]
    second_sets = [{i for i, g in enumerate(row) if g > 0} for row in right]
    overlap = []
    for start, end in zip(first_sets, second_sets, strict=True):
        if start == end:
            label = "equal"
        elif not start:
            label = "new"
        elif not end:
            label = "removed"
        elif start.isdisjoint(end):
            label = "disjoint"
        else:
            label = "partial"
        overlap.append(label)
    return {
        "involvement": comparison_table(cases, positive_left, positive_right, 2, minimum),
        "maximum_grade": comparison_table(cases, maximum_left, maximum_right, 4, minimum),
        "zone_grade": per_zone,
        "territory_sets": minimum.distribution(
            cases, overlap, ("equal", "new", "removed", "disjoint", "partial")
        ),
    }


def initial_reviews(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any] | None:
    paired = [case for case in cases if case.target.readers]
    if not minimum.disclose(paired):
        return None
    first = [case.target.readers[0] for case in paired]
    second = [case.target.readers[1] for case in paired]
    results = grade_pairs(paired, first, second, minimum)
    discordance = []
    for case in paired:
        readers = case.target.readers
        x, y = readers[:2]
        if bool(max(x)) != bool(max(y)):
            kind = "limb_disagreement"
        elif tuple(map(bool, x)) != tuple(map(bool, y)):
            kind = "territory"
        elif x != y:
            kind = "grade"
        else:
            kind = "none"
        discordance.append(kind)
    results["discordance"] = minimum.distribution(
        paired, discordance, ("limb_disagreement", "territory", "grade", "none")
    )
    return results


def third_review(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any] | None:
    selected = [case for case in cases if len(case.target.readers) == 3]
    if not minimum.disclose(selected):
        return None
    support = []
    grades = []
    for case in selected:
        first, second, third = case.target.readers
        a = tuple(map(bool, first))
        b = tuple(map(bool, second))
        c = tuple(map(bool, third))
        if a == b == c:
            support.append("unanimous")
        elif a == c:
            support.append("first")
        elif b == c:
            support.append("second")
        else:
            support.append("other")
        grades.append(third)
    result = grade_pairs(selected, grades, [case.target.final for case in selected], minimum)
    result["territory_support"] = minimum.distribution(
        selected, support, ("unanimous", "first", "second", "other")
    )
    return result


def preliminary_review(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any] | None:
    selected = []
    previous = []
    for case in cases:
        if case.target.preliminary is None:
            continue
        selected.append(case)
        previous.append(case.target.preliminary)
    if not minimum.disclose(selected):
        return None
    return grade_pairs(selected, previous, [case.target.final for case in selected], minimum)


def zone_discrepancy(cases: Sequence[Case], zone: Group, minimum: Minimum) -> dict[str, int] | None:
    index = ZONES.index(zone)
    labels = []
    for case in cases:
        grade = case.target.final[index]
        measurement = case.graph.zone_criteria()[index]
        if measurement is None:
            label = "unknown"
        elif measurement:
            label = "meets"
        else:
            label = "below"
        suffix = "involved" if grade else "clear"
        labels.append(f"{label}_{suffix}")
    levels = [
        f"{label}_{status}"
        for label in ("unknown", "meets", "below")
        for status in ("involved", "clear")
    ]
    return minimum.distribution(cases, labels, levels)


def reference_review(cases: Sequence[Case], minimum: Minimum) -> dict[str, Any]:
    if not minimum.disclose(cases):
        raise ValueError("Insufficient independent reviews")
    zones = {z.name: zone_discrepancy(cases, z, minimum) for z in ZONES}
    multiplicity = [str(len(c.target.zones)) for c in cases]
    grades = [str(max(c.target.final)) for c in cases]
    return {
        "involved_territories": minimum.distribution(
            cases, multiplicity, tuple(map(str, range(len(ZONES) + 1)))
        ),
        "maximum_grade": minimum.distribution(cases, grades, ("0", "1", "2", "3")),
        "initial": initial_reviews(cases, minimum),
        "third": third_review(cases, minimum),
        "preliminary": preliminary_review(cases, minimum),
        "measurement_and_reference": zones,
    }
