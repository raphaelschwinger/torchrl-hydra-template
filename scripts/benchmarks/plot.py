#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "rliable>=1.2",
#     "arch>=7.2,<8",           # older arch releases fail to import
#     "pandas>=2.2,<3",         # arch<8 does not run under pandas 3
#     "matplotlib>=3.8",
#     "pyyaml>=6.0",
#     "numpy",
# ]
# ///
"""rliable figures from the committed W&B cache (Agarwal et al., 2021).

Reads ``benchmarks/<name>.yml`` and ``benchmarks/data/<name>.csv`` (written by
``scripts/benchmarks/fetch.py``) and renders, per benchmark:

* ``docs/figures/rliable/<name>.png``: Median, IQM, Mean and Optimality Gap of
  the normalised score, each with a 95% stratified-bootstrap CI, beside the
  performance profile (fraction of runs above a normalised score tau).
* ``docs/figures/rliable/<name>.md``: the same aggregates, plus per-task raw
  scores (mean +/- std over seeds), as a markdown table.

Every statistic goes through ``rliable``: the aggregates are
``rliable.metrics.aggregate_*``, the intervals
``rliable.library.get_interval_estimates`` (resampling runs independently within
each task), the profile ``rliable.library.create_performance_profile``.

Never queries W&B, so it runs anywhere::

    uv run scripts/benchmarks/plot.py            # every benchmark
    uv run scripts/benchmarks/plot.py dmc        # one
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from rliable import library as rly  # noqa: E402
from rliable import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "benchmarks"
DATA_DIR = CONFIG_DIR / "data"
OUT_DIR = ROOT / "docs" / "figures" / "rliable"

# Colour-blind-safe (Okabe-Ito); arms pick by name in their config.
COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#7F7F7F",
    "black": "#000000",
}

# DejaVu ships inside matplotlib, so the PNG does not depend on system fonts.
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
    }
)

METRICS = ["Median", "IQM", "Mean", "Optimality Gap"]


def load(name: str) -> tuple[dict, pd.DataFrame]:
    with open(CONFIG_DIR / f"{name}.yml") as f:
        cfg = yaml.safe_load(f)
    data = pd.read_csv(DATA_DIR / f"{name}.csv")
    return cfg, data


def normaliser(plot: dict, tasks: list[dict]):
    """Returns f(raw (runs, tasks)) -> normalised (runs, tasks)."""
    norm = plot["normalisation"]
    if norm["kind"] == "range":
        low, high = float(norm["low"]), float(norm["high"])
        return lambda raw: (raw - low) / (high - low)
    if norm["kind"] == "reference":
        # Human-normalised score: (score - random) / (human - random).
        low = np.array([t["random"] for t in tasks], dtype=float)
        high = np.array([t["human"] for t in tasks], dtype=float)
        return lambda raw: (raw - low) / (high - low)
    raise SystemExit(f"unknown normalisation kind {norm['kind']!r}")


def matrices(name: str, data: pd.DataFrame, plot: dict) -> tuple[dict, list[dict]]:
    """({arm label: (runs, tasks) raw-score matrix}, tasks used).

    A stratified bootstrap needs the same number of runs on every task, for
    every arm. If one (arm, task, seed) was run more than once (a relaunch), the
    newest finished run counts. With ``drop_incomplete_tasks: true`` a task that
    some arm lacks ``seeds`` runs on is left out of the whole comparison (and
    reported); otherwise it is an error.
    """
    cols = plot["columns"]
    seeds = plot["seeds"]
    data = data.dropna(subset=[cols["score"]])
    data = data.sort_values("created_at").drop_duplicates(
        subset=[cols["arm"], cols["task"], cols["seed"]], keep="last"
    )
    per_arm = {}
    for arm in plot["arms"]:
        rows = data
        for key, value in arm["match"].items():
            rows = rows[rows[key] == value]
        per_arm[arm["label"]] = rows

    tasks, dropped = [], []
    for task in plot["tasks"]:
        counts = {
            label: int((rows[cols["task"]] == task["id"]).sum()) for label, rows in per_arm.items()
        }
        if all(c == seeds for c in counts.values()):
            tasks.append(task)
        elif plot.get("drop_incomplete_tasks"):
            dropped.append(task["id"])
        else:
            raise SystemExit(
                f"{name}: on {task['id']} expected {seeds} run(s) per arm, got {counts}. "
                "Re-fetch, or fix the config's filters."
            )
    if dropped:
        print(f"  {name}: left out {len(dropped)} incomplete task(s): {', '.join(dropped)}")
    if not tasks:
        raise SystemExit(f"{name}: no task has {seeds} runs for every arm")

    out = {}
    for label, rows in per_arm.items():
        out[label] = np.stack(
            [
                rows[rows[cols["task"]] == t["id"]]
                .sort_values(cols["seed"])[cols["score"]]
                .to_numpy(dtype=float)
                for t in tasks
            ],
            axis=1,
        )
    return out, tasks


def estimates(scores: dict[str, np.ndarray], boot: dict):
    """rliable point estimates and stratified-bootstrap CIs for METRICS."""

    def aggregate(m):
        return np.array(
            [
                metrics.aggregate_median(m),
                metrics.aggregate_iqm(m),
                metrics.aggregate_mean(m),
                metrics.aggregate_optimality_gap(m, gamma=1.0),
            ]
        )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="random_state is deprecated")
        # rliable's StratifiedBootstrap draws from numpy's global RNG regardless
        # of `random_state`; seed both so a re-render is byte-identical.
        np.random.seed(boot["seed"])  # noqa: NPY002
        points, cis = rly.get_interval_estimates(
            scores,
            aggregate,
            reps=boot["reps"],
            confidence_interval_size=boot["ci"],
            random_state=np.random.RandomState(boot["seed"]),
        )
    return points, cis


def profiles(scores: dict[str, np.ndarray], taus: np.ndarray, boot: dict):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="random_state is deprecated")
        np.random.seed(boot["seed"])  # noqa: NPY002
        return rly.create_performance_profile(
            scores, taus, reps=boot["profile_reps"], confidence_interval_size=boot["ci"]
        )


def render(name: str, cfg: dict, raw: dict, tasks: list[dict]) -> tuple[dict, dict]:
    plot = cfg["plot"]
    arms = plot["arms"]
    boot = plot["bootstrap"]
    norm = normaliser(plot, tasks)
    scores = {label: norm(m) for label, m in raw.items()}

    points, cis = estimates(scores, boot)
    tau_max = float(plot.get("profile_max", 1.0))
    taus = np.linspace(0.0, tau_max, 101)
    prof, prof_ci = profiles(scores, taus, boot)

    n = len(arms)
    height = 0.42 * n + 1.35
    fig = plt.figure(figsize=(11.0, max(height, 2.6)), layout="constrained")
    grid = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 0.12, 2.0])
    ys = np.arange(n)[::-1]
    unit = plot.get("unit", "normalised score")

    first = None
    for i, metric in enumerate(METRICS):
        ax = fig.add_subplot(grid[0, i], sharey=first)
        first = first or ax
        for y, arm in zip(ys, arms):
            label, color = arm["label"], COLORS.get(arm["color"], arm["color"])
            lo, hi = cis[label][0, i], cis[label][1, i]
            ax.barh(y, hi - lo, left=lo, height=0.6, color=color, alpha=0.75)
            ax.vlines(points[label][i], y - 0.3, y + 0.3, color="black", linewidth=1.5)
        ax.set_title(metric, fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.12)
        ax.set_ylim(-0.6, n - 0.4)
        if i == 0:
            ax.set_yticks(ys)
            ax.set_yticklabels([a["label"] for a in arms])
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    fig.supxlabel(f"{unit}  (95% stratified-bootstrap CI; Optimality Gap: lower is better)",
                  fontsize=9, x=0.33)

    ax = fig.add_subplot(grid[0, 5])
    for arm in arms:
        label, color = arm["label"], COLORS.get(arm["color"], arm["color"])
        ax.plot(taus, prof[label], color=color, linewidth=1.8, label=label)
        ax.fill_between(taus, prof_ci[label][0], prof_ci[label][1], color=color, alpha=0.18)
    ax.set_xlim(0, tau_max)
    ax.set_ylim(0, 1.02)
    ax.set_title("Performance profile", fontsize=10)
    ax.set_xlabel(f"{unit} τ")
    ax.set_ylabel("fraction of runs with score > τ")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85, edgecolor="none")

    seeds = plot["seeds"]
    fig.suptitle(
        f"{plot['title']}: {len(tasks)} tasks × {seeds} seeds", fontsize=11, fontweight="bold"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150, metadata={"Software": None})
    plt.close(fig)
    return points, cis


def table(name: str, cfg: dict, raw: dict, tasks: list, points: dict, cis: dict) -> None:
    plot = cfg["plot"]
    arms = [a["label"] for a in plot["arms"]]
    lines = [f"<!-- Generated by scripts/benchmarks/plot.py from benchmarks/{name}.yml -- do not edit. -->", ""]
    lines.append("| | " + " | ".join(arms) + " |")
    lines.append("|:--|" + "--:|" * len(arms))
    for i, metric in enumerate(METRICS):
        cells = [
            f"{points[a][i]:.3f} [{cis[a][0, i]:.3f}, {cis[a][1, i]:.3f}]" for a in arms
        ]
        lines.append(f"| **{metric}** | " + " | ".join(cells) + " |")
    for t, task in enumerate(tasks):
        cells = [f"{raw[a][:, t].mean():.1f} ± {raw[a][:, t].std():.1f}" for a in arms]
        lines.append(f"| {task.get('label', task['id'])} | " + " | ".join(cells) + " |")
    (OUT_DIR / f"{name}.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="configs under benchmarks/ (default: all)")
    args = parser.parse_args()
    names = args.names or sorted(p.stem for p in CONFIG_DIR.glob("*.yml"))
    for name in names:
        cfg, data = load(name)
        raw, tasks = matrices(name, data, cfg["plot"])
        points, cis = render(name, cfg, raw, tasks)
        table(name, cfg, raw, tasks, points, cis)
        print(f"  {name}: {len(raw)} arms -> {(OUT_DIR / name).relative_to(ROOT)}.{{png,md}}")


if __name__ == "__main__":
    sys.exit(main())
