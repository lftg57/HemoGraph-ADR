import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from duplex import ZONES, Anatomy, Group, Reference, integer, quantity
from partition import EXCLUSIONS, Case, Cohort, archive, exclusions, validate

TABLES = {
    "studies": "study cluster limb site year month cohort severity " + " ".join(EXCLUSIONS),
    "segments": "study node group level reflux_ms diameter_mm direction",
    "links": "study start end kind observed",
    "assessments": "study assessment zone grade",
}


def table(folder: Path, name: str) -> Iterator[tuple[int, dict[str, str]]]:
    required = set(TABLES[name].split())
    optional = {"tokens", "consensus"} if name == "studies" else set()
    with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        header = reader.fieldnames or []
        if (
            len(header) != len(set(header))
            or not required <= set(header)
            or set(header) - required - optional
        ):
            raise ValueError(f"Invalid columns in {name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed {name} row {reader.line_num}")
            yield reader.line_num, {key: value.strip() for key, value in row.items()}


def code(value: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise ValueError("Expected an unsigned study code")
    return integer(int(value), 2**63 - 1)


def indicator(value: str) -> bool:
    if value not in ("0", "1"):
        raise ValueError("Expected explicit binary flag")
    return value == "1"


def measurement(value: str) -> float | None:
    return quantity(float(value)) if value else None


def reference(entries: list[dict[str, str]]) -> Reference:
    vectors: dict[str, dict[Group, int]] = defaultdict(dict)
    for entry in entries:
        key = entry["assessment"]
        zone = Group[entry["zone"]]
        if (
            key not in ("final", "preliminary", "reader1", "reader2", "reader3")
            or zone not in ZONES
        ):
            raise ValueError("Invalid adjudication category")
        if zone in vectors[key]:
            raise ValueError("Duplicate zone assessment")
        vectors[key][zone] = integer(code(entry["grade"]), 3)
    if "final" not in vectors or any(set(v) != set(ZONES) for v in vectors.values()):
        raise ValueError("Require five explicit final grades and complete supplied reviews")
    ordered = {k: [v[z] for z in ZONES] for k, v in vectors.items()}
    votes = [key for key in ordered if key.startswith("reader")]
    if sorted(votes) != [f"reader{i+1}" for i in range(len(votes))]:
        raise ValueError("Missing blinded assessment")
    data: dict[str, Any] = {
        "final": ordered["final"],
        "readers": [ordered[k] for k in sorted(votes)],
    }
    if "preliminary" in ordered:
        data["preliminary"] = ordered["preliminary"]
    return Reference.parse(data)


def anatomy(segments: list[dict[str, str]], links: list[dict[str, str]]) -> Anatomy:
    indexed: dict[int, dict[str, Any]] = {}
    for segment in segments:
        key = code(segment["node"])
        if key in indexed:
            raise ValueError("Duplicate segment code")
        direction = segment["direction"]
        if direction not in ("", "-1", "0", "1"):
            raise ValueError("Invalid flow code")
        indexed[key] = {
            "group": segment["group"],
            "level": float(segment["level"]),
            "direction": int(direction) if direction else None,
            "diameter_mm": measurement(segment["diameter_mm"]),
            "reflux_ms": measurement(segment["reflux_ms"]),
        }
    ordered = sorted(indexed)
    positions = {node: index for index, node in enumerate(ordered)}
    edges = []
    for link in links:
        edges.append(
            {
                "start": positions[code(link["start"])],
                "end": positions[code(link["end"])],
                "kind": link["kind"],
                "observed": indicator(link["observed"]),
            }
        )
    edges.sort(key=lambda item: (item["start"], item["end"], item["kind"]))
    return Anatomy.parse({"segments": [indexed[k] for k in ordered], "links": edges})


def study(row: dict[str, str], graph: Anatomy, target: Reference) -> Case:
    tokens = tuple(integer(code(v), 2**31 - 1) for v in row.get("tokens", "").split())
    if 0 in tokens:
        raise ValueError("Padding token in input")
    consensus = quantity(float(row["consensus"]), 1) if row.get("consensus") else None
    result = Case(
        code(row["cluster"]),
        integer(code(row["limb"]), 1),
        row["site"],
        integer(code(row["year"]), 9999),
        integer(code(row["month"]), 12),
        Cohort(row["cohort"]),
        row["severity"],
        graph,
        target,
        tokens,
        consensus,
    )
    result.check_period()
    return result


def export_cases(folder: Path) -> list[Case]:
    studies: dict[int, tuple[int, dict[str, str]]] = {}
    excluded = set()
    for line, row in table(folder, "studies"):
        try:
            key = code(row["study"])
            if key in studies:
                raise ValueError("Duplicate study index")
            studies[key] = (line, row)
            if exclusions({k: indicator(row[k]) for k in EXCLUSIONS}):
                excluded.add(key)
        except ValueError:
            raise ValueError(f"Invalid screening row {line}") from None
    parts: dict[str, dict[int, list[dict[str, str]]]] = {}
    for name in ("segments", "links", "assessments"):
        parts[name] = defaultdict(list)
        for index, entry in table(folder, name):
            try:
                key = code(entry["study"])
                if key not in studies:
                    raise ValueError("Orphan study")
            except ValueError:
                raise ValueError(f"Unmatched {name} row {index}") from None
            if key not in excluded:
                parts[name][key].append(entry)
    cases = []
    for key in sorted(studies.keys() - excluded):
        line, row = studies[key]
        try:
            graph = anatomy(parts["segments"][key], parts["links"][key])
            target = reference(parts["assessments"][key])
            cases.append(study(row, graph, target))
        except (ValueError, TypeError, KeyError, OverflowError):
            raise ValueError(
                f"Invalid measurements, graph or adjudication for studies row {line}"
            ) from None
    validate(cases)
    return cases


def load_cases(folder: Path) -> list[Case]:
    single = folder / "duplex.jsonl"
    present = {key for key in TABLES if (folder / f"{key}.csv").is_file()}
    if single.is_file():
        if present:
            raise ValueError("Ambiguous archive with both JSONL and CSV inputs")
        return archive(single)
    if present != TABLES.keys():
        raise ValueError("Supply duplex.jsonl or the four de-identified study tables")
    return export_cases(folder)
