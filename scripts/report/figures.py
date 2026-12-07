"""Vector figures of the report, drawn from the analysis CSV files."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("pdf")

import matplotlib.pyplot as plt  # noqa: E402

from scripts.report.runs import read_csv  # noqa: E402

# One fixed color per entity; base is the neutral reference.
COLORS = {"base": "#666666", "full": "#257de0", "lora": "#f47230"}
LABELS = {"base": "Base", "full": "Full fine-tuning", "lora": "LoRA"}
# Outcome categories are other entities than the methods, so they use other hues.
CATEGORIES = {
    "finished_correct": ("Finished, correct", "#00b894"),
    "finished_wrong": ("Finished, wrong", "#6a4ce2"),
    "unfinished_looping": ("Unfinished, looping", "#f2a600"),
    "unfinished_not_looping": ("Unfinished, not looping", "#ee7fac"),
}
STYLE = {
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#999999",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def delta_figure(analysis: Path, path: Path) -> bool:
    """Delta from base per run, MATH-500, with question-level bootstrap intervals."""
    rows = [
        r
        for r in read_csv(analysis / "summary.csv")
        if r["benchmark"] == "math500" and r["eval_seed"] == "0" and r.get("delta")
    ]
    if not rows:
        return False
    rows.sort(key=lambda r: (r["method"], r["base"], r["model_id"]), reverse=True)
    figure, axes = plt.subplots(figsize=(5.5, 0.22 * len(rows) + 0.9))
    for position, row in enumerate(rows):
        mean, low, high = (100 * float(row[k]) for k in ("delta", "delta_low", "delta_high"))
        color = COLORS[row["method"]]
        axes.plot([low, high], [position, position], color=color, linewidth=2)
        axes.plot(mean, position, "o", color=color, markersize=5)
    axes.axvline(0, color="#999999", linewidth=1)
    axes.set_yticks(range(len(rows)), [r["model_id"] for r in rows])
    axes.set_xlabel("Accuracy minus base (points, MATH-500)")
    handles = [plt.Line2D([], [], color=COLORS[m], linewidth=2) for m in ("full", "lora")]
    labels = [LABELS["full"], LABELS["lora"]]
    axes.legend(handles, labels, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axes.grid(axis="y", visible=False)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return True


def budget_figure(analysis: Path, path: Path) -> bool:
    rows = [r for r in read_csv(analysis / "budget.csv") if r["group"]]
    if not rows:
        return False
    figure, axes = plt.subplots(figsize=(4.5, 2.8))
    for group in COLORS:
        points = [
            (int(r["budget"]), 100 * float(r["accuracy"])) for r in rows if r["group"] == group
        ]
        if points:
            x, y = zip(*points, strict=True)
            axes.plot(x, y, marker="o", markersize=4, linewidth=2, color=COLORS[group])
            axes.lines[-1].set_label(LABELS[group])
    axes.set_xscale("log", base=2)
    axes.set_xticks([1024, 2048, 4096, 8192, 16384], ["1k", "2k", "4k", "8k", "16k"])
    axes.set_xlabel("Token budget")
    axes.set_ylabel("Accuracy within budget (%)")
    axes.set_ylim(bottom=0)
    axes.legend()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return True


def outcome_figure(analysis: Path, path: Path) -> bool:
    rows = [r for r in read_csv(analysis / "outcomes.csv") if r["group"]]
    if not rows:
        return False
    names = [g for g in COLORS if any(r["group"] == g for r in rows)]
    figure, axes = plt.subplots(figsize=(5.5, 0.45 * len(names) + 1.0))
    left = [0.0] * len(names)
    for category, (label, color) in CATEGORIES.items():
        shares = {r["group"]: 100 * float(r["share"]) for r in rows if r["category"] == category}
        widths = [shares[name] for name in names]
        bars = axes.barh(
            range(len(names)),
            widths,
            left=left,
            height=0.6,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            label=label,
        )
        labels = [f"{width:.0f}" if width >= 6 else "" for width in widths]
        ink = "white" if color == "#6a4ce2" else "#191919"
        axes.bar_label(bars, labels, label_type="center", color=ink, fontsize=7)
        left = [a + b for a, b in zip(left, widths, strict=True)]
    axes.set_yticks(range(len(names)), [LABELS[n] for n in names])
    axes.invert_yaxis()
    axes.set_xlim(0, 100)
    axes.set_xlabel("Share of MATH-500 responses (%)")
    axes.grid(axis="y", visible=False)
    axes.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return True


def training_figure(runs_root: Path, path: Path) -> bool:
    """Validation loss of every 0.5B run."""
    files = sorted(Path(runs_root).glob("*/train/validation.csv"))
    files = [f for f in files if f.parts[-3].split("-")[1].startswith("d")]
    if not files:
        return False
    figure, axes = plt.subplots(figsize=(4.5, 2.8))
    seen = set()
    for file in files:
        method = file.parts[-3].split("-")[0]
        rows = read_csv(file)
        axes.plot(
            [int(r["step"]) for r in rows],
            [float(r["loss"]) for r in rows],
            color=COLORS[method],
            linewidth=1,
            label=None if method in seen else LABELS[method],
        )
        seen.add(method)
    axes.set_xlabel("Step")
    axes.set_ylabel("Validation loss")
    axes.legend()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return True


def draw(analysis: Path, runs_root: Path, out: Path) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    analysis = Path(analysis)
    with plt.rc_context(STYLE):
        made = {
            "delta.pdf": delta_figure(analysis, out / "delta.pdf"),
            "budget.pdf": budget_figure(analysis, out / "budget.pdf"),
            "outcomes.pdf": outcome_figure(analysis, out / "outcomes.pdf"),
            "training.pdf": training_figure(runs_root, out / "training.pdf"),
        }
    return [name for name, ok in made.items() if ok]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("paper/generated"))
    args = parser.parse_args(argv)
    print(", ".join(draw(args.analysis, args.runs, args.out)))


if __name__ == "__main__":
    main()
