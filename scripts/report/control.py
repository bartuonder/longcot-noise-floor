"""Numbers of the short-solution control for the paper (post-hoc).

They come from raw outputs under `results/extra`, which are not part of the release. This
module turns them into small CSV files under `results/analysis` (committed, like the other
analysis files); the macros and the table of the paper are read from those files only, so a
clone without `results/extra` keeps the committed values.

    python -m scripts.report.control [--runs results/runs] [--extra results/extra]
"""

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from eval import short_control
from scripts.tables import read_csv, write_csv

MISSING = r"\textbf{??}"
LAST_STEPS = 100  # steps whose training loss is averaged at the end of a run
FULL_RUNS = ("full-d1-t1", "full-d1-t2")
DECISIONS = {
    "traces_and_style": "the long traces and their style",
    "general_sft": "supervised fine-tuning itself",
    "mixed": "both the traces and supervised fine-tuning",
    "undecided": "neither (undecided)",
}


def curve(folder: Path) -> dict[str, float]:
    """Training loss at the end and the validation loss curve of one run."""
    losses = [float(r["loss"]) for r in read_csv(folder / "metrics.csv")]
    validation = {int(r["step"]): float(r["loss"]) for r in read_csv(folder / "validation.csv")}
    best = min(validation, key=lambda step: validation[step])
    return {
        "train_end": float(np.mean(losses[-LAST_STEPS:])),
        "val_min": validation[best],
        "val_min_step": float(best),
        "val_end": validation[max(validation)],
    }


def mean_curve(folders: Sequence[Path]) -> dict[str, float]:
    curves = [curve(f) for f in folders]
    return {k: float(np.mean([c[k] for c in curves])) for k in curves[0]}


def source_shares(manifest: Mapping) -> dict[str, float]:
    """Share of cn_k12 problems in subset 1 and in the short set (kept plus added)."""
    comparison = manifest["comparison"]
    short = comparison["kept_from_subset1"]["sources"], comparison["added"]["sources"]
    short_total = sum(sum(part.values()) for part in short)
    short_cnk12 = sum(part.get("cn_k12", 0) for part in short)
    first = comparison["subset1"]
    return {
        "share_cnk12_short": short_cnk12 / short_total,
        "share_cnk12_d1": first["sources"]["cn_k12"] / first["examples"],
    }


def control_values(runs: Path, extra: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    result = short_control.analyse(runs, extra / "short", extra / "longmatch")
    comparisons, arms = result["comparisons"], result["arms"]
    values: dict[str, object] = {"decision": result["decision"]}
    values["mix_influential"] = int(result["problem_mix_influential"])
    for name, key in (
        ("base_diff", "i_short_minus_base_four"),
        ("base_seed_diff", "i_short_minus_base_seed0"),
        ("long_diff", "ii_short_minus_longmatch"),
        ("mix_diff", "iii_longmatch_minus_full_d1_t1"),
    ):
        for part in ("mean", "low", "high"):
            values[f"{name}_{part}" if part != "mean" else name] = comparisons[key][part]
    lora = result["descriptive"]
    for part in ("mean", "low", "high"):
        key = "lora_diff" if part == "mean" else f"lora_diff_{part}"
        values[key] = lora["comparisons"]["lora_short_minus_lora_long"][part]
    values["lora_short_acc"] = lora["arms"]["lora_short_both"]["accuracy"]
    values["lora_long_acc"] = lora["arms"]["lora_long_both"]["accuracy"]
    values["base_four_se"] = result["base_se_of_four"]
    for name, arm in (
        ("base_seed", "base_seed0"),
        ("base_four", "base_four"),
        ("short", "short_both"),
        ("longmatch", "longmatch"),
        ("original", "full_d1_t1"),
    ):
        values[f"acc_{name}"] = arms[arm]["accuracy"]
        values[f"tokens_{name}"] = arms[arm]["mean_tokens"]
    short = mean_curve([extra / "short/short-full-d1" / f"train-t{s}" for s in (1, 2)])
    longmatch = curve(extra / "longmatch/train")
    original = mean_curve([runs / run / "train" for run in FULL_RUNS])
    for tag, found in (("short", short), ("longmatch", longmatch), ("original", original)):
        for key, value in found.items():
            values[f"{key}_{tag}"] = value
    manifest = json.loads((extra / "short-data.json").read_text(encoding="utf-8"))
    values["short_kept"] = manifest["subset1"]["kept"]
    values["short_added"] = manifest["continuation"]["added"]
    values |= source_shares(manifest)
    table = [
        ("base_seed0", "Base model, seed-0 evaluation", 1, arms["base_seed0"]),
        ("base_four", "Base model, four evaluations", 4, arms["base_four"]),
        ("short", "Full, short solutions (seeds 1, 2)", 2, arms["short_both"]),
        ("longmatch", "Full, long traces, same problems (seed 1)", 1, arms["longmatch"]),
        ("original", "Full, long traces, subset 1 (seed 1)", 1, arms["full_d1_t1"]),
        ("lora_short", "LoRA, short solutions (seeds 1, 2)", 2, lora["arms"]["lora_short_both"]),
        (
            "lora_long",
            "LoRA, long traces, subset 1 (seeds 1, 2)",
            2,
            lora["arms"]["lora_long_both"],
        ),
    ]
    rows = [{"arm": a, "label": label, "runs": n, **summary} for a, label, n, summary in table]
    return values, rows


def write_control(runs: Path, extra: Path, analysis: Path) -> None:
    values, rows = control_values(runs, extra)
    write_csv(analysis / "control_values.csv", [{"name": k, "value": v} for k, v in values.items()])
    write_csv(analysis / "control_arms.csv", rows)


# ------------------------------------------------------------------------------ macros


def points(value: str) -> str:
    return f"{100 * float(value):.1f}"


def signed(value: str) -> str:
    return f"{100 * float(value):+.1f}"


def thousands(value: str) -> str:
    return f"{float(value):,.0f}"


def loss(value: str) -> str:
    return f"{float(value):.2f}"


def loss3(value: str) -> str:
    return f"{float(value):.3f}"


def step(value: str) -> str:
    return f"{int(float(value)):,}"


# Macro -> (name in control_values.csv, formatter).
CONTROL_MACROS: dict[str, tuple[str, Callable[[str], str]]] = {}
for _macro, _name in (
    ("CtlBaseDiff", "base_diff"),
    ("CtlBaseSeedDiff", "base_seed_diff"),
    ("CtlLongDiff", "long_diff"),
    ("CtlMixDiff", "mix_diff"),
    ("CtlLoraDiff", "lora_diff"),
):
    CONTROL_MACROS[_macro] = (_name, signed)
    CONTROL_MACROS[f"{_macro}Low"] = (f"{_name}_low", signed)
    CONTROL_MACROS[f"{_macro}High"] = (f"{_name}_high", signed)
CONTROL_MACROS |= {
    "CtlAccShort": ("acc_short", points),
    "CtlAccLongmatch": ("acc_longmatch", points),
    "CtlAccOriginal": ("acc_original", points),
    "CtlAccBaseSeed": ("acc_base_seed", points),
    "CtlAccBaseFour": ("acc_base_four", points),
    "CtlLoraShortAcc": ("lora_short_acc", points),
    "CtlLoraLongAcc": ("lora_long_acc", points),
    "CtlTokensShort": ("tokens_short", thousands),
    "CtlTokensLongmatch": ("tokens_longmatch", thousands),
    "CtlTokensOriginal": ("tokens_original", thousands),
    "CtlTrainShort": ("train_end_short", loss),
    "CtlTrainLongmatch": ("train_end_longmatch", loss3),
    "CtlTrainOriginal": ("train_end_original", loss3),
    "CtlValMinShort": ("val_min_short", loss),
    "CtlValMinStepShort": ("val_min_step_short", step),
    "CtlValEndShort": ("val_end_short", loss),
    "CtlValMinLongmatch": ("val_min_longmatch", loss),
    "CtlValEndLongmatch": ("val_end_longmatch", loss),
    "CtlShareCnk12Short": ("share_cnk12_short", lambda v: f"{100 * float(v):.0f}"),
    "CtlShareCnk12Original": ("share_cnk12_d1", lambda v: f"{100 * float(v):.0f}"),
    "CtlKept": ("short_kept", thousands),
    "CtlAdded": ("short_added", thousands),
}

NAMES = (
    *CONTROL_MACROS,
    "CtlDecision",
    "CtlDecisionText",
    "CtlMixVerdict",
)


def _values(analysis: Path) -> dict[str, str]:
    path = analysis / "control_values.csv"
    return {r["name"]: r["value"] for r in read_csv(path)} if path.exists() else {}


def control_macros(analysis: Path) -> dict[str, str]:
    values = _values(analysis)
    result = {
        macro: form(values[name]) if name in values else MISSING
        for macro, (name, form) in CONTROL_MACROS.items()
    }
    decision = values.get("decision")
    result["CtlDecision"] = decision.replace("_", r"\_") if decision else MISSING
    result["CtlDecisionText"] = DECISIONS.get(decision, MISSING) if decision else MISSING
    mix = values.get("mix_influential")
    result["CtlMixVerdict"] = (
        MISSING if mix is None else ("influential" if int(mix) else "not influential")
    )
    return result


def macros(analysis: Path) -> dict[str, str]:
    return control_macros(analysis)


def arms_table(analysis: Path) -> str:
    """Accuracy, accuracy among finished responses, cut-off share and length by arm."""
    path = analysis / "control_arms.csv"
    rows = read_csv(path) if path.exists() else []
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Arm & Runs & Accuracy (\%) & Finished (\%) & Cut off (\%) & Mean tokens \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['label']} & {r['runs']} & {points(r['accuracy'])} & "
            f"{points(r['finished_accuracy'])} & {points(r['cut_off_share'])} & "
            f"{thousands(r['mean_tokens'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--extra", type=Path, default=Path("results/extra"))
    parser.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    args = parser.parse_args(argv)
    if (args.extra / "short").exists() and (args.extra / "longmatch").exists():
        write_control(args.runs, args.extra, args.analysis)
        print("short-solution control: control_values.csv and control_arms.csv written")
    else:
        print("no raw outputs of the short-solution control; the committed CSV files are kept")


if __name__ == "__main__":
    main()
