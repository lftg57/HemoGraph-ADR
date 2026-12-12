from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum
from typing import Any, Sequence

import numpy as np

from duplex import fields, flag, integer, quantity
from evidence import ratio
from partition import SEVERITY, Case


class Stream(StrEnum):
    DUPLEX = "duplex"
    PRESSURE = "ankle_pressure"
    DRUG = "administration"
    VITAL = "vital"
    COMPRESSION = "compression"


class Decision(StrEnum):
    ACCEPT = "within"
    WRONG = "other_encounter"
    EARLY = "before_admission"
    LATE = "after_signing"
    DAY = "date_only"
    IMAGING = "imaging_only"


@dataclass(frozen=True)
class Visit:
    encounter: int
    admission: datetime
    signed: datetime

    def __post_init__(self) -> None:
        if self.admission > self.signed:
            raise ValueError("Negative visit duration")
        if self.admission.tzinfo != self.signed.tzinfo:
            raise ValueError("Use one time zone per encounter")

    def days(self) -> list[tuple[datetime, datetime]]:
        start = self.admission
        pieces = []
        while start.date() < self.signed.date():
            midnight = datetime.combine(
                start.date() + timedelta(days=1), time.min, tzinfo=start.tzinfo
            )
            pieces.append((start, midnight))
            start = midnight
        if start < self.signed or not pieces:
            pieces.append((start, self.signed))
        return pieces


@dataclass(frozen=True)
class Entry:
    encounter: int
    when: datetime | date
    stream: Stream
    category: str

    def classify(self, visit: Visit) -> Decision:
        if self.encounter != visit.encounter:
            return Decision.WRONG
        if not isinstance(self.when, datetime):
            if self.when < visit.admission.date():
                return Decision.EARLY
            if self.when > visit.signed.date():
                return Decision.LATE
            return Decision.IMAGING if self.stream == Stream.DUPLEX else Decision.DAY
        if self.when < visit.admission:
            return Decision.EARLY
        if self.when > visit.signed:
            return Decision.LATE
        return Decision.ACCEPT


@dataclass(frozen=True)
class Attribution:
    counts: dict[str, int]
    imaging: bool
    exposure_eligible: bool
    therapies: tuple[str, ...]
    intervals: int


def linkage(visit: Visit, entries: Sequence[Entry]) -> Attribution:
    counts: Counter[str] = Counter()
    imaging = False
    precise = True
    drugs = set()
    for entry in entries:
        decision = entry.classify(visit)
        counts[decision.value] += 1
        if decision in (Decision.DAY, Decision.IMAGING):
            precise = False
        if decision not in (Decision.ACCEPT, Decision.IMAGING):
            continue
        if entry.stream == Stream.DUPLEX:
            imaging = True
        if entry.stream in (Stream.DRUG, Stream.COMPRESSION):
            drugs.add(entry.category)
    eligible = imaging and precise
    return Attribution(
        dict(counts), imaging, eligible, tuple(sorted(drugs)) if eligible else (), len(visit.days())
    )


@dataclass(frozen=True)
class Baseline:
    age: float
    female: bool
    bmi: float
    diabetes: bool
    hypertension: bool
    prior_dvt: bool
    phototype: int
    recurrent: bool
    region: int
    compression: bool
    drug: str
    ablation: bool

    @classmethod
    def parse(cls, row: dict[str, Any]) -> "Baseline":
        fields(
            row,
            "age female bmi diabetes hypertension prior_dvt phototype recurrent region compression drug ablation",
        )
        age = quantity(row["age"])
        bmi = quantity(row["bmi"])
        phototype = integer(row["phototype"], 6)
        region = integer(row["region"], 3)
        if min(age, bmi, phototype, region) == 0:
            raise ValueError("Invalid baseline observation")
        if row["drug"] not in ("none", "mpff", "diosmin_hesperidin", "pentoxifylline", "unknown"):
            raise ValueError("Unsupported therapy class")
        return cls(
            age,
            flag(row["female"]),
            bmi,
            flag(row["diabetes"]),
            flag(row["hypertension"]),
            flag(row["prior_dvt"]),
            phototype,
            flag(row["recurrent"]),
            region,
            flag(row["compression"]),
            row["drug"],
            flag(row["ablation"]),
        )

    def subgroups(self) -> tuple[str, ...]:
        membership = {
            "older": self.age >= 75,
            "phototype_V_VI": self.phototype >= 5,
            "diabetes": self.diabetes,
            "recurrent": self.recurrent,
        }
        return tuple(key for key, value in membership.items() if value)


@dataclass(frozen=True)
class Clinical:
    case: Case
    baseline: Baseline

    def __post_init__(self) -> None:
        if (self.case.site == "F") != (self.baseline.region == 3):
            raise ValueError("External region mismatch")


def characteristics(group: Sequence[Clinical]) -> dict[str, Any]:
    if not group:
        raise ValueError("No limbs for baseline table")
    records = [item.baseline for item in group]
    cases = [item.case for item in group]
    labels = [case.target.involved for case in cases]
    data: dict[str, Any] = {
        "limbs": len(group),
        "patients": len({case.cluster for case in cases}),
        "events": sum(labels),
        "prevalence": sum(labels) / len(group),
    }
    for key in (
        "age",
        "bmi",
        "female",
        "diabetes",
        "hypertension",
        "prior_dvt",
        "recurrent",
        "compression",
        "ablation",
    ):
        values = [getattr(item, key) for item in records]
        data[key] = float(np.mean(values))
    data["phototype_V_VI"] = sum(b.phototype >= 5 for b in records) / len(records)
    drug = Counter(item.drug for item in records)
    known = len(group) - drug["unknown"]
    data["therapy_counts"] = dict(drug)
    data["drug_fraction"] = ratio(known - drug["none"], known)
    data["severity"] = {}
    for stage in SEVERITY:
        selected = [case for case in cases if case.severity == stage]
        n = len(selected)
        positives = sum(c.target.involved for c in selected)
        data["severity"][stage] = {"n": n, "involved": positives, "fraction": ratio(positives, n)}
    return data


def baseline_table(group: Sequence[Clinical]) -> dict[str, Any]:
    subsets: dict[str, list[Clinical]] = {}
    regions: dict[str, int] = {}
    for item in group:
        case = item.case
        region = item.baseline.region
        if regions.setdefault(case.site, region) != region:
            raise ValueError("Site crosses regions")
        key = case.cohort.value
        for name in (key, f"{key}.region{region}", f"{key}.{case.site}"):
            subsets.setdefault(name, []).append(item)
    return {name: characteristics(items) for name, items in subsets.items()}


@dataclass(frozen=True)
class Documentation:
    involved: bool
    reported: bool
    stage: str
    list_size: int
    same_operator: bool
    plans: tuple[bool, ...]

    def __post_init__(self) -> None:
        if self.stage not in SEVERITY or self.list_size < 1:
            raise ValueError("Invalid review context")
        if self.gap:
            if len(self.plans) not in (2, 3):
                raise ValueError("Plan review missing")
            if self.plans[0] != self.plans[1] and len(self.plans) < 3:
                raise ValueError("Third surgical review required")
        elif self.plans:
            raise ValueError("Plan review restricted to omissions")

    @property
    def gap(self) -> bool:
        return self.involved and not self.reported


def documentation(records: Sequence[Documentation]) -> dict[str, Any]:
    missing = [item for item in records if item.gap]
    named = [item for item in records if item.involved and item.reported]
    unexpected = sum(item.reported and not item.involved for item in records)
    changes = sum(sum(item.plans) >= 2 for item in missing)
    discordant = sum(item.plans[0] != item.plans[1] for item in missing)

    def context(items: list[Documentation]) -> dict[str, Any]:
        return {
            "count": len(items),
            "C5": ratio(sum(i.stage == "C5" for i in items), len(items)),
            "busy_list": ratio(sum(i.list_size > 12 for i in items), len(items)),
            "different_operator": ratio(sum(not i.same_operator for i in items), len(items)),
        }

    return {
        "omitted": context(missing),
        "documented": context(named),
        "false_reports": unexpected,
        "gap_all": ratio(len(missing), len(records)),
        "gap_involved": ratio(len(missing), len(named) + len(missing)),
        "increment_over_documented": ratio(len(missing), len(named)),
        "plan_changes": changes,
        "discordant": discordant,
    }
