import argparse
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from alignment import verify_update
from attribution import attribution_table, graph_profile
from comparators import Comparator
from duplex import fields, rows
from experiment import Method, crossfit, evaluate, trial
from fit import Training, atomic
from intake import load_cases
from partition import Case, Cohort, by_cohort
from protocol import RESAMPLES, Settings, Variant, settings
from reconcile import reconciliation
from record_review import review_archive
from registers import REGISTERS, analyze, clinical, clinical_subsets
from sensitivity import Stress, matched_stress


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Six-laboratory duplex study analyses")
    root.add_argument("--settings", type=Path, default=Path("laboratory.yaml"))
    root.add_argument("--set", dest="changes", action="append", default=[])
    commands = root.add_subparsers(dest="command", required=True)
    variants = [v.value for v in Variant]
    methods = variants + [c.value for c in Comparator]
    for name in (
        "train",
        "compare",
        "profile",
        "attribute",
        "strata",
        "register",
        "stress",
        "cohorts",
        "review",
        "verify",
    ):
        sub = commands.add_parser(name)
        sub.add_argument("folder", type=Path)
        sub.add_argument("output", type=Path)
        if name == "review":
            sub.add_argument("--minimum", type=int, required=True)
        if name == "train":
            sub.add_argument("--variant", choices=variants, default="full")
            sub.add_argument("--resume", action="store_true")
        if name == "compare":
            sub.add_argument("--methods", nargs="+", choices=methods, default=["full"])
        if name == "stress":
            sub.add_argument("--draws", type=int, required=True)
        if name == "attribute":
            sub.add_argument("--steps", type=int, default=32)
            sub.add_argument("--cohort", choices=["external", "temporal", "silent"], required=True)
        if name == "register":
            sub.add_argument("name", choices=REGISTERS)
    return root


def methods(names: Sequence[str]) -> list[Method]:
    options: dict[str, Method] = {v.value: v for v in Variant}
    options.update({c.value: c for c in Comparator})
    return [options[name] for name in names]


def stratified(folder: Path, cases: Sequence[Case], cfg: Settings) -> dict[str, Any]:
    data = clinical(cases, folder / "baseline.jsonl")
    groups = by_cohort(cases)
    dev = groups[Cohort.DEVELOPMENT]
    local = groups.pop(Cohort.LOCAL, [])
    output = {}
    for key, group in groups.items():
        items = [item for item in data if item.case.cohort == key]
        if key == Cohort.DEVELOPMENT:
            scores = crossfit(Variant.FULL, dev, local, cfg)
        else:
            scores = trial(Variant.FULL, dev, group, local, cfg)
        output[key.value] = clinical_subsets(items, scores, cfg, RESAMPLES)
    return output


def execute(args: argparse.Namespace, cfg: Settings) -> dict[str, Any]:
    if args.command == "register":
        return analyze(args.name, args.folder, cfg)
    cases = load_cases(args.folder)
    if args.command == "review":
        return review_archive(cases, args.minimum, cfg)
    if args.command == "cohorts":
        return reconciliation(cases, args.folder)
    if args.command == "profile":
        return graph_profile(cases)
    if args.command == "compare":
        return evaluate(cases, methods(args.methods), cfg)
    if args.command == "strata":
        return stratified(args.folder, cases, cfg)
    groups = by_cohort(cases)
    dev = groups[Cohort.DEVELOPMENT]
    if args.command == "verify":
        return verify_update(dev, cfg)
    if args.command == "stress":
        grid = []
        for row in rows(args.folder / "stress.jsonl"):
            fields(row, "omit milliseconds millimetres pressure")
            grid.append(Stress(**row))
        left = Training(cfg, Variant.FULL, dev)
        right = Training(cfg, Variant.PLAIN, dev)
        left.run()
        right.run()
        return matched_stress(left, right, groups[Cohort.EXTERNAL], grid, args.draws)
    if args.command == "attribute":
        trained = Training(cfg, Variant.FULL, dev)
        trained.run()
        return attribution_table(trained, groups[Cohort(args.cohort)], args.steps)
    if args.command != "train":
        raise ValueError("Unknown study analysis")
    job = Training(cfg, Variant(args.variant), dev)
    state = args.output.with_suffix(".pt")
    if args.resume:
        job.recover(state)
    elif state.exists():
        raise FileExistsError("Training state already exists")
    job.run(state)
    return {
        "variant": job.variant.value,
        "steps": job.steps,
        "epochs": [asdict(row) for row in job.history],
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.output.suffix != ".json":
        raise ValueError("Select a JSON output")
    cfg = settings(args.settings, tuple(args.changes))
    if args.output.exists() and not (args.command == "train" and args.resume):
        raise FileExistsError("Select a new output")
    result = execute(args, cfg)
    atomic(
        args.output, {"analysis": args.command, "settings": asdict(cfg), "results": result}, False
    )
    logging.info("Study analysis finished")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        main()
    except (KeyError, ValueError, TypeError, ArithmeticError, OSError, RuntimeError) as error:
        logging.error(
            "Analysis interrupted (%s). Check input fields, cohort selection and output permissions.",
            type(error).__name__,
        )
        raise SystemExit(1) from None
