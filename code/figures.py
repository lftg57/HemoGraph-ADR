from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import PercentFormatter

from duplex import DEEP, SURFACE, ZONES, Anatomy, Group

COLORS = ("#01665e", "#8c510a", "#5e3c99", "#a50026", "#4575b4")
COHORT_NAMES = {
    "development": "Development",
    "external": "External F",
    "temporal": "Temporal",
    "silent": "Silent",
}
MODEL_NAMES = {
    "full": "HemoGraph-ADR",
    "without_randomisation": "Without randomisation",
    "text": "Report transformer",
    "boosted": "Boosted trees",
    "logistic": "Logistic rule",
    "consensus": "Reader consensus",
    "pooled": "Pooled measurements",
    "undirected": "Undirected links",
    "binary": "Binary output",
    "without_zone_features": "No zone features",
    "without_transfer": "No transfer",
    "unrefined": "Preliminary labels",
    "features_only": "Feature perturbation",
}


def axes(width: float, height: float, panels: int = 1) -> tuple[Figure, list[Axes]]:
    fig = Figure(figsize=(width, height), layout="constrained")
    plots = []
    for index in range(panels):
        ax = fig.add_subplot(1, panels, index + 1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        plots.append(ax)
    return fig, plots


def save(fig: Figure, path: Path) -> None:
    if path.suffix != ".png":
        raise ValueError("Use PNG for aggregate figures")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        fig.savefig(handle, format="png", dpi=180, metadata={"Software": None})


def column(group: Group) -> int:
    if group in DEEP:
        return 0
    if group in ZONES:
        return 1
    if group in SURFACE:
        return 2
    return 3


def locations(graph: Anatomy) -> dict[int, tuple[float, float]]:
    columns: dict[int, list[int]] = {}
    for i, node in enumerate(graph.nodes):
        columns.setdefault(column(node.group), []).append(i)
    points = {}
    for key, indices in columns.items():
        ordered = sorted(indices, key=lambda j: (graph.nodes[j].level, graph.nodes[j].group))
        for i, index in enumerate(ordered):
            points[index] = (float(key), (i + 1) / (len(ordered) + 1))
    return points


def network(graph: Anatomy) -> Figure:
    positions = locations(graph)
    density = max(sum(column(n.group) == j for n in graph.nodes) for j in range(4))
    fig, plots = axes(12, max(5, density * 0.6))
    ax = plots[0]
    used = set()
    for link in graph.links:
        arrow = FancyArrowPatch(
            positions[link.start],
            positions[link.end],
            arrowstyle="-|>",
            mutation_scale=12,
            shrinkA=9,
            shrinkB=9,
            color=COLORS[link.kind],
            linestyle="-" if link.observed else "--",
            connectionstyle="arc3,rad=0.12",
        )
        ax.add_patch(arrow)
        used.add(link.kind)
    for i, segment in enumerate(graph.nodes):
        x, y = positions[i]
        label = segment.group.name.replace("_", " ").title()
        fill = "#173d52" if segment.observed else "white"
        ax.scatter(x, y, marker="o", s=85, color=fill, edgecolor="#173d52", zorder=3)
        ax.annotate(label, (x, y), xytext=(8, 5), textcoords="offset points", size=8)
    for kind in sorted(used):
        ax.plot([], [], color=COLORS[kind], label=kind.name.title())
    ax.scatter([], [], facecolor="white", edgecolor="#173d52", label="Unmeasured")
    ax.plot([], [], ls="--", color="gray", label="Unobserved link")
    ax.set_xlim(-0.3, 3.6)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(4), ["Deep", "Perforator", "Superficial", "Skin"])
    ax.set_yticks([])
    ax.set_title("Anatomical connections in measurement order")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=4, frameon=False)
    return fig


def discrimination(tables: dict[str, Any]) -> Figure:
    names = [key for key in MODEL_NAMES if key in tables]
    if not names:
        raise ValueError("No model comparisons")
    fig, plots = axes(9, max(3, len(names) * 0.8))
    ax = plots[0]
    drawn = 0
    for i, cohort in enumerate(("development", "external", "temporal")):
        labelled = False
        for j, method in enumerate(names):
            interval = tables[method].get(cohort, {}).get("auroc")
            if not interval:
                continue
            low = interval["lower"]
            high = interval["upper"]
            if not 0 <= low <= high <= 1:
                raise ValueError("Invalid confidence interval")
            y = j + (i - 1) * 0.21
            ax.hlines(y, low, high, color=COLORS[i], linewidth=1.8)
            label = COHORT_NAMES[cohort] if not labelled else None
            ax.scatter(interval["estimate"], y, color=COLORS[i], s=30, label=label, zorder=4)
            labelled = True
            drawn += 1
    if not drawn:
        raise ValueError("No discrimination intervals")
    ax.set_yticks(range(len(names)), [MODEL_NAMES[name] for name in names])
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("Area under the ROC curve with patient-clustered 95% intervals")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False, ncols=3)
    return fig


def operations(weekly: dict[str, Any]) -> Figure:
    if not weekly:
        raise ValueError("No weekly observations")
    fig, plots = axes(11, 4, 2)
    burden, latency = plots
    points = sorted((int(k), v) for k, v in weekly.items())
    weeks = np.arange(points[0][0], points[-1][0] + 1)
    values = dict(points)
    alerts = []
    typical = []
    upper = []
    for week in weeks:
        item = values.get(int(week), {})
        rate = item.get("alerts_per_100")
        alerts.append(float("nan") if rate is None else rate)
        distribution = item.get("latency_seconds") or {}
        typical.append(distribution.get("p50", float("nan")))
        upper.append(distribution.get("p95", float("nan")))
    burden.plot(weeks, alerts, color=COLORS[0], marker="o", markersize=3)
    burden.axhline(40, linestyle="--", color=COLORS[3], label="Prespecified limit")
    burden.set_ylabel("Alerts per 100 scored studies")
    latency.plot(weeks, typical, color=COLORS[1], label="Median")
    latency.plot(weeks, upper, color=COLORS[2], label="95th percentile")
    latency.set_ylabel("Seconds after sign-off")
    for ax in plots:
        ax.set_xlabel("Week in silent window")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    return fig


def calibration_failures(table: dict[str, Any], safety: dict[str, Any]) -> Figure:
    fig, plots = axes(11, 5, 2)
    curve, breakdown = plots
    curve.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
    for j, (cohort, name) in enumerate(COHORT_NAMES.items()):
        bins = table.get(cohort, {}).get("points", [])
        if not bins:
            continue
        ordered = sorted(bins, key=lambda b: b["mean"])
        x = [b["mean"] for b in ordered]
        y = [b["observed"] for b in ordered]
        curve.plot(x, y, color=COLORS[j], label=name, marker="o", ms=4)
    curve.set_xlim(0, 1)
    curve.set_ylim(0, 1)
    curve.set_xlabel("Mean predicted probability")
    curve.set_ylabel("Observed fraction")
    curve.xaxis.set_major_formatter(PercentFormatter(1))
    curve.yaxis.set_major_formatter(PercentFormatter(1))
    curve.legend(frameon=False)
    categories = dict(safety["mechanisms"])
    if safety["unreviewed"]:
        categories["unreviewed"] = safety["unreviewed"]
    if sum(categories.values()) != safety["misses"]:
        raise ValueError("Miss totals are inconsistent")
    labels = [name.replace("_", " ").capitalize() for name in categories]
    bars = breakdown.barh(labels, list(categories.values()), color=COLORS[4])
    breakdown.bar_label(bars, padding=3)
    breakdown.set_xlabel("Unalerted involved limbs")
    breakdown.set_title("Silent window review")
    breakdown.margins(x=0.15)
    return fig


def study_figures(comparison: dict[str, Any], silent: dict[str, Any], folder: Path) -> None:
    tables = comparison["tables"]
    full = dict(tables["full"])
    overall = silent["overall"]
    full["silent"] = overall["performance"]
    plot2 = discrimination(tables)
    plot3 = operations(silent["weekly"])
    plot4 = calibration_failures(full, overall["safety"])
    for name, figure in zip(
        ("discrimination", "operations", "calibration"), (plot2, plot3, plot4), strict=True
    ):
        save(figure, folder / f"{name}.png")
