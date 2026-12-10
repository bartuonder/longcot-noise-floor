"""LaTeX macros and tables from CSV files: no number is typed into the paper by hand."""

import argparse
import json
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from eval.benchmarks import BENCHMARKS
from eval.decisions import SMALLEST_EFFECT
from eval.generate import Sampling
from eval.stats import LEVEL, RESAMPLES
from scripts.report.runs import is_variant
from scripts.tables import read_csv
from src.common.config import load_config
from src.common.files import atomic_write_text
from src.data.template import USER_SUFFIX
from src.train.config import TrainConfig

MISSING = r"\textbf{??}"

SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}


def tied_minus(text: str) -> str:
    """A minus sign before a digit, as `$-$`: a real minus sign that a line cannot end after.

    Text between dollar signs, and a value made with `\\ensuremath`, is already mathematics
    and stays as it is.
    """
    if r"\ensuremath" in text:
        return text
    parts = text.replace(r"\$", "\0").split("$")  # an escaped dollar sign opens no mathematics
    for k in range(0, len(parts), 2):
        parts[k] = re.sub(r"(?<![\w])-(?=\d)", "$-$", parts[k])
    return "$".join(parts).replace("\0", r"\$")


def escape(text: str) -> str:
    return "".join(SPECIAL.get(character, character) for character in text)


def inline(text: str) -> str:
    """Markdown inline code and escaping for one table cell or sentence."""
    parts = text.split("`")
    return "".join(rf"\texttt{{{escape(p)}}}" if i % 2 else escape(p) for i, p in enumerate(parts))


def points(value: str) -> str:
    return f"{100 * float(value):.1f}"


def signed(value: str) -> str:
    return f"{100 * float(value):+.1f}"


def plain(digits: int) -> Callable[[str], str]:
    return lambda value: f"{float(value):.{digits}f}"


def count(value: str) -> str:
    return str(int(float(value)))


# Macro name -> (name in values.csv, formatter).
VALUE_MACROS: dict[str, tuple[str, Callable[[str], str]]] = {
    "BaseAccuracy": ("base_accuracy", points),
    "BaseReplicates": ("base_replicate_count", count),
    "RunsCounted": ("rq1_runs_counted", count),
    "RunsEntering": ("rq4_runs_entering", count),
    "TruncationShare": ("truncation_share", plain(2)),
    "TruncationShareLow": ("truncation_share_low", plain(2)),
    "TruncationShareHigh": ("truncation_share_high", plain(2)),
    "CostlierRuns": ("rq5a_runs_costlier", count),
    "CostRuns": ("rq5a_runs", count),
}
for macro, name in (
    ("DeltaFull", "delta_full"),
    ("DeltaLora", "delta_lora"),
    ("LoraMinusFull", "lora_minus_full"),
    ("DeltaLarge", "delta_large"),
):
    VALUE_MACROS[macro] = (name, signed)
    VALUE_MACROS[f"{macro}Low"] = (f"{name}_low", signed)
    VALUE_MACROS[f"{macro}High"] = (f"{name}_high", signed)

VERDICT_MACROS = {
    "VerdictOne": "rq1",
    "VerdictTwo": "rq2",
    "VerdictThree": "rq3",
    "VerdictFour": "rq4",
    "VerdictFiveCost": "rq5a",
    "VerdictSix": "rq6",
}

DATA_MACROS: dict[str, Callable[[Mapping], int]] = {
    "EligibleProblems": lambda s: s["eligible_problems"],
    "ContaminatedProblems": lambda s: sum(s["contaminated"].values()),
    "ExaminedExamples": lambda s: s["examined"],
    "TooLongExamples": lambda s: s["too_long"],
    "MaxLength": lambda s: s["max_length"],
    "SubsetSize": lambda s: s["splits"]["subset1"]["examples"],
    "ValidationSize": lambda s: s["splits"]["validation"]["examples"],
}


def rate(value: float) -> str:
    mantissa, exponent = f"{value:.0e}".split("e")
    return rf"\ensuremath{{{mantissa}\times 10^{{{int(exponent)}}}}}"


def settings(configs: Path) -> dict[str, str]:
    """Protocol values, read from the files and code that the runs used."""
    placeholders = ["run_id=x", "train_data=x", "validation_data=x", "seed=1"]
    full = load_config(Path(configs) / "full.yaml", TrainConfig, placeholders)
    lora = load_config(Path(configs) / "lora.yaml", TrainConfig, placeholders)
    sampling = Sampling()
    return {
        "FullRate": rate(full.optim.learning_rate),
        "LoraRate": rate(lora.optim.learning_rate),
        "LoraRank": str(lora.lora.rank),
        "LoraAlpha": str(lora.lora.alpha),
        "Epochs": str(full.epochs),
        "BatchSize": str(full.batch_size),
        "WarmupPercent": f"{100 * full.optim.warmup_ratio:.0f}",
        "Temperature": str(sampling.temperature),
        "TopP": str(sampling.top_p),
        "NewTokens": f"{sampling.max_new_tokens:,}",
        "SamplesMath": str(BENCHMARKS["math500"].samples),
        "SamplesOther": str(BENCHMARKS["amc23"].samples),
        "Resamples": f"{RESAMPLES:,}",
        "IntervalLevel": f"{100 * LEVEL:.0f}",
        "SmallestEffect": f"{100 * SMALLEST_EFFECT:.0f}",
        "PromptInstruction": rf"\texttt{{{escape(USER_SUFFIX.strip())}}}",
    }


SETTING_MACROS = (
    "FullRate",
    "LoraRate",
    "LoraRank",
    "LoraAlpha",
    "Epochs",
    "BatchSize",
    "WarmupPercent",
    "Temperature",
    "TopP",
    "NewTokens",
    "SamplesMath",
    "SamplesOther",
    "Resamples",
    "IntervalLevel",
    "SmallestEffect",
    "PromptInstruction",
    "GpuName",
)


def posthoc(name: str) -> str:
    """Mark the serving variants that were added after the results were seen."""
    added = name.endswith(("fp8kvcal", "-recheck", "-recheck.bf16"))
    return f"{name} (post-hoc)" if added else name


def _optional(path: Path) -> list[dict[str, str]]:
    return read_csv(path) if path.exists() else []


def macros(analysis: Path, data_summary: Path) -> dict[str, str]:
    values = {r["name"]: r["value"] for r in _optional(analysis / "values.csv")}
    verdicts = {r["rq"]: r["verdict"] for r in _optional(analysis / "verdicts.csv")}
    result = {
        macro: form(values[name]) if name in values else MISSING
        for macro, (name, form) in VALUE_MACROS.items()
    }
    result |= {
        macro: escape(verdicts[rq]) if rq in verdicts else MISSING
        for macro, rq in VERDICT_MACROS.items()
    }
    summary = json.loads(Path(data_summary).read_text(encoding="utf-8"))
    result |= {macro: f"{read(summary):,}" for macro, read in DATA_MACROS.items()}
    noise = {r["method"]: r for r in _optional(analysis / "noise.csv")}
    ratios = {r["method"]: r for r in _optional(analysis / "sigma_ratio.csv")}
    for method, title in (("full", "Full"), ("lora", "Lora")):
        row, ratio = noise.get(method, {}), ratios.get(method, {})
        for macro, column in (("Analytic", "analytic_sd"), ("Measured", "measured_sd")):
            value = row.get(column)
            result[f"{macro}Noise{title}"] = points(value) if value else MISSING
        for macro, column in (("", "ratio"), ("Low", "ratio_low"), ("High", "ratio_high")):
            value = ratio.get(column)
            result[f"SigmaRatio{title}{macro}"] = f"{float(value):.2f}" if value else MISSING
    gpus = sorted({r["gpu"] for r in _optional(analysis / "training.csv") if r.get("gpu")})
    result["GpuName"] = escape(", ".join(gpus)) if gpus else MISSING
    return result


def head(*lines: str, align: str = "r") -> str:
    """A column title on several lines."""
    return rf"\makecell[{align}]{{" + r" \\ ".join(lines) + "}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> str:
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def runs_table(analysis: Path) -> str:
    rows = [
        r
        for r in _optional(analysis / "summary.csv")
        if r["benchmark"] == "math500" and r["eval_seed"] == "0" and not is_variant(r["model_id"])
    ]
    body = []
    for r in rows:
        delta, interval = MISSING, MISSING
        if r.get("delta"):
            low, high = signed(r["delta_low"]), signed(r["delta_high"])
            delta, interval = signed(r["delta"]), f"[{low}, {high}]"
        elif r["method"] == "none":
            delta, interval = "--", ""
        body.append(
            [
                escape(r["model_id"]),
                points(r["accuracy"]),
                delta,
                interval,
                f"{float(r['mean_tokens']):,.0f}",
                points(r["unfinished_rate"]),
                points(r["loop_rate"]),
            ]
        )
    header = [
        "Model",
        head("Acc.", r"(\%)"),
        head("Change", "(pts)"),
        head("95\\% CI", align="l"),
        "Tokens",
        head("Unfin.", r"(\%)"),
        head("Loop", r"(\%)"),
    ]
    # More space before the two rate columns, so that their titles do not run together.
    spaced = r"@{\hspace{1.2em}}"
    return table(header, body, rf"lrr@{{\hspace{{0.8em}}}}l{spaced}r{spaced}r{spaced}r")


def benchmarks_table(analysis: Path) -> str:
    rows = [
        r
        for r in _optional(analysis / "summary.csv")
        if r["eval_seed"] == "0" and not is_variant(r["model_id"])
    ]
    models: dict[str, dict[str, str]] = {}
    for r in rows:
        models.setdefault(r["model_id"], {})[r["benchmark"]] = r["accuracy"]
    names = ("math500", "amc23", "aime24")
    body = []
    for model, scores in models.items():
        cells = [points(scores[n]) if n in scores else "--" for n in names]
        mean = f"{100 * sum(float(scores[n]) for n in names) / 3:.1f}" if len(scores) == 3 else "--"
        body.append([escape(model), *cells, mean])
    header = [
        "Model",
        head("MATH-500", r"(\%)"),
        head("AMC23", r"(\%)"),
        head("AIME24", r"(\%)"),
        head("Mean", r"(\%)"),
    ]
    return table(header, body, "lrrrr")


def learning_table(analysis: Path) -> str:
    body = []
    for r in _optional(analysis / "learning.csv"):
        low, high = float(r["length_shift_low"]), float(r["length_shift_high"])
        body.append(
            [
                escape(r["run_id"]),
                f"{float(r['final_train_loss']):.3f}",
                f"{float(r['final_validation_loss']):.3f}",
                f"{float(r['mean_tokens']):,.0f}",
                f"{float(r['length_shift']):+,.0f} [{low:+,.0f}, {high:+,.0f}]",
            ]
        )
    header = [
        "Run",
        head("Train", "loss"),
        head("Valid.", "loss"),
        "Tokens",
        head("Change in tokens", r"{[95\% CI]}"),
    ]
    return table(header, body, "lrrrr")


def quantization_table(analysis: Path) -> str:
    body = []
    for r in _optional(analysis / "quantization_accuracy.csv"):
        cells = [escape(r["model_id"]), escape(posthoc(r["scheme"]))]
        for name in ("delta", "long_minus_short"):
            low, high = signed(r[f"{name}_low"]), signed(r[f"{name}_high"])
            cells += [signed(r[name]), f"[{low}, {high}]"]
        cells += [points(r["bf16_short"]), points(r["bf16_long"])]
        body.append(cells)
    header = [
        "Model",
        "Scheme",
        head("Change", "(pts)"),
        head("95\\% CI", align="l"),
        head("Long $-$ short", "(pts)"),
        head("95\\% CI", align="l"),
        head("Short", r"bf16 (\%)"),
        head("Long", r"bf16 (\%)"),
    ]
    return table(header, body, r"llr@{\hspace{0.8em}}lr@{\hspace{0.8em}}lrr")


def nll_table(analysis: Path) -> str:
    """Variants as rows, response positions (first token of each bin) as columns."""
    variants: dict[str, dict[int, str]] = {}
    for r in _optional(analysis / "quantization_nll.csv"):
        variants.setdefault(r["model_id"], {})[int(r["position_from"])] = r["mean_nll"]
    positions = sorted({p for bins in variants.values() for p in bins})
    body = [
        [escape(posthoc(name))]
        + [f"{float(bins[p]):.3f}" if p in bins else "--" for p in positions]
        for name, bins in variants.items()
    ]
    header = ["Variant", *(position_title(p) for p in positions)]
    return table(header, body, "l" + "r" * len(positions))


def position_title(position: int) -> str:
    """0, 1k, 2k, ... for the first token of a bin (1k is 1,024 tokens)."""
    if position % 1024:
        return f"{position:,}"
    return "0" if position == 0 else f"{position // 1024}k"


NLL_NOTE = (
    "Columns give the first token of each response-position bin; 1k is 1,024 tokens. "
    "Cells are mean negative log-likelihood per token.\n"
)


def variance_table(analysis: Path) -> str:
    from scripts.report import detail

    body = []
    for r in _optional(analysis / "variance.csv"):
        # Variances of fractions become variances in points squared.
        cell = f"{1e4 * float(r['variance']):.2f}"
        if r.get("variance_low"):
            cell += (
                f" [{1e4 * float(r['variance_low']):.2f}, {1e4 * float(r['variance_high']):.2f}]"
            )
        if r["estimator"] == "repeat_pair":
            raw = detail.nondeterminism(analysis).get(r["method"])
            if raw and raw[1] < 0:
                cell += f" (unclipped {raw[1]:+.2f})"
        body.append([escape(r["method"]), escape(r["estimator"]), escape(r["component"]), cell])
    return table(["Type", "Estimator", "Component", r"Variance (points$^2$)"], body, "lllr")


def reversal_table(analysis: Path) -> str:
    body = [
        [escape(r["comparison"]), f"{float(r['rate']):.2f}"]
        for r in _optional(analysis / "reversal.csv")
    ]
    return table(["Comparison", "Share of pairs that reverse"], body, "lr")


def marked(row: dict[str, str]) -> dict[str, str]:
    """Label the model of a serving row that was added after the results were seen."""
    if "model_id" not in row:
        return row
    name = row["model_id"] + (f".{row['scheme']}" if "scheme" in row else "")
    if posthoc(name) == name:
        return row
    return {**row, "model_id": f"{row['model_id']} (post-hoc)"}


SHORT_CELL = 17


WRAP = r">{\raggedright\arraybackslash}"


def column_spec(spec: str) -> str:
    """Columns given in a Markdown comment: `l` as is, `X` and `p{width}` ragged and wrapped."""
    return "".join(c if c == "l" else WRAP + c for c in re.findall(r"[lX]|p\{[^}]*\}", spec))


def wrapped_table(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    columns: str | None = None,
    spaced: bool = False,
    breaking: bool = False,
) -> str:
    """A table as wide as the text: short columns keep their width, the others wrap.

    `columns` fixes the columns (see `column_spec`), `spaced` adds a little space
    between the rows and `breaking` lets a table taller than a page continue on the next one.
    """
    if columns:
        align = column_spec(columns)
    else:
        raw = [header, *rows]
        narrow = [max(len(r[i]) for r in raw) <= SHORT_CELL for i in range(len(header))]
        if all(narrow):
            narrow[-1] = False
        align = "".join("l" if short else WRAP + "X" for short in narrow)
    environment = "xltabular" if breaking else "tabularx"
    lines = []
    if breaking:
        # A long table has no caption here, but longtable may still take a table number for
        # it (it does with the TeX Live that Overleaf uses), so the number is put back.
        lines += [r"\edef\tablenumberbefore{\arabic{table}}"]
        lines += [r"\def\theHtable{uncaptioned.\arabic{table}}"]
    lines += [rf"\noindent\begin{{{environment}}}{{\linewidth}}{{{align}}}", r"\toprule"]
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    lines += [r"\endhead"] if breaking else []
    gap = [r"\addlinespace[0.5em]"] if spaced else []
    for k, row in enumerate(rows):
        lines += [" & ".join(row) + r" \\"] + (gap if k < len(rows) - 1 else [])
    lines += [r"\bottomrule", rf"\end{{{environment}}}"]
    lines += [r"\setcounter{table}{\tablenumberbefore}"] if breaking else []
    lines += [""]
    return "\n".join(lines)


# What each decision rule is computed from; the rules themselves are quoted from the
# preregistration, section 8.
STATISTICS = {
    "RQ1": "Per full run: Delta (trained minus base accuracy on MATH-500), mean response "
    "length, change in the unfinished rate.",
    "RQ2": "sigma_run / sigma_samp; reversal rate of pairs of runs.",
    "RQ3": "Mean over matched pairs of LoRA minus full Delta.",
    "RQ4": "Truncation share of the loss, with a paired bootstrap interval.",
    "RQ5": "(a) Tokens per correct answer. (b) Long minus short tercile Delta of "
    "quantized minus bf16.",
    "RQ6": "Delta at 1.5B compared with the 0.5B LoRA run of the same subset and seed.",
}
RULE_VERDICTS = {
    "RQ1": r"\VerdictOne{}",
    "RQ2": r"\VerdictTwo{}",
    "RQ3": r"\VerdictThree{}",
    "RQ4": r"\VerdictFour{}",
    "RQ5": r"(a) \VerdictFiveCost{}. (b) Supported for \QuantPreLongWorse{} of "
    r"\QuantPreVariants{} preregistered variants (and \QuantPostLongWorse{} of "
    r"\QuantPostVariants{} post-hoc).",
    "RQ6": r"\VerdictSix{}",
}


def rule_text(text: str) -> str:
    """Markdown inline code, escaping and the two comparison symbols, for one cell."""
    paragraphs = [" ".join(p.split()) for p in text.strip().split("\n\n")]
    quoted = [
        re.sub(r'"([^"]*)"', "\N{LEFT DOUBLE QUOTATION MARK}\\1\N{RIGHT DOUBLE QUOTATION MARK}", p)
        for p in paragraphs
    ]
    made = r" \par\smallskip{} ".join(inline(p) for p in quoted)
    return made.replace(r"\textless{}=", r"$\leq$").replace(r"\textgreater{}=", r"$\geq$")


def rules_table(prereg: Path) -> str:
    """Decision rules, quoted from section 8 of the preregistration, with their verdicts."""
    text = Path(prereg).read_text(encoding="utf-8")
    section = text[text.index("## 8.") : text.index("## 9.")]
    blocks = re.split(r"(?m)^\*\*(?=RQ\d)", section)[1:]
    rows = []
    for block in blocks:
        heading, _, rule = block.partition("**")
        name = heading.split(".")[0].split()[0]
        rows.append([name, rule_text(STATISTICS[name]), rule_text(rule), RULE_VERDICTS[name]])
    align = (
        r"l>{\hsize=0.6\hsize\raggedright\arraybackslash}X"
        r">{\hsize=1.6\hsize\raggedright\arraybackslash}X"
        r">{\hsize=0.8\hsize\raggedright\arraybackslash}X"
    )
    lines = [rf"\footnotesize\begin{{tabularx}}{{\linewidth}}{{{align}}}", r"\toprule"]
    lines += [r"RQ & Statistic & Decision rule (preregistration) & Verdict \\", r"\midrule"]
    for k, row in enumerate(rows):
        lines += [" & ".join(row) + r" \\"] + (
            [r"\addlinespace[0.6em]"] if k < len(rows) - 1 else []
        )
    lines += [r"\bottomrule", r"\end{tabularx}", ""]
    return "\n".join(lines)


README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"
POSTHOC_START, POSTHOC_END = "<!-- posthoc:start -->", "<!-- posthoc:end -->"


def readme_results(values: Mapping[str, str]) -> str:
    """The results table of the README, filled from the same macros as the paper."""
    v = values

    def span(name: str) -> str:
        return f"{v[name]} [{v[name + 'Low']}, {v[name + 'High']}]"

    rows = [
        (
            "RQ1 degradation",
            v["VerdictOne"],
            f"full {span('DeltaFull')} points, LoRA {span('DeltaLora')} points",
        ),
        (
            "RQ2 run-to-run variation",
            v["VerdictTwo"],
            f"ratio of run-to-run spread to evaluation noise: full "
            f"{span('SigmaRatioFull')}, LoRA {span('SigmaRatioLora')}; share of reversed "
            f"pairs, LoRA against full: {v['ReversalLoraFull']}",
        ),
        (
            "RQ3 LoRA against full",
            v["VerdictThree"],
            f"LoRA minus full {span('LoraMinusFull')} points",
        ),
        (
            "RQ4 truncation",
            v["VerdictFour"],
            f"truncation share of the loss {span('TruncationShare')} (an accounting of where "
            "the wrong answers fall, not a test of longer budgets)",
        ),
        (
            "RQ5 cost per correct answer",
            v["VerdictFiveCost"],
            f"{v['CostRatioLow']} to {v['CostRatioHigh']} times the base model",
        ),
        (
            "RQ5 quantization and length",
            f"supported for {v['QuantPreLongWorse']} of {v['QuantPreVariants']} "
            f"preregistered variants (and {v['QuantPostLongWorse']} of "
            f"{v['QuantPostVariants']} post-hoc)",
            f"4-bit AWQ, base model: {v['QuantBaseAwq']} points",
        ),
        ("RQ6 1.5B (one run)", v["VerdictSix"], f"{span('DeltaLarge')} points"),
    ]
    lines = [
        f"Qwen2.5-0.5B-Instruct on MATH-500, base accuracy {v['BaseAccuracy']}%. "
        f"Differences are in percentage points; intervals are {v['IntervalLevel']}%.",
        "",
        "| Question | Verdict | Key numbers |",
        "| --- | --- | --- |",
        *(f"| {q} | {verdict} | {numbers} |" for q, verdict, numbers in rows),
        "",
        f"Repeated evaluations of the base model have a standard deviation of "
        f"{v['NoiseBaseSd']} points, against {v['AnalyticNoiseFull']} expected from sampling "
        f"alone; those of the one trained model evaluated repeatedly have "
        f"{v['NoiseTrainedSd']} points. The pooled value, {v['MeasuredNoiseFull']} points, is "
        "mostly that of the base model.",
    ]
    return "\n".join(lines)


def readme_posthoc(values: Mapping[str, str]) -> str:
    """The post-hoc analyses in the README, with the numbers and the limits of the paper."""
    v = {name: value.replace(r"\_", "_") for name, value in values.items()}
    # The sentences below word these outcomes; another outcome needs other sentences.
    if (v["CtlDecision"], v["CtlMixVerdict"]) != ("general_sft", "influential"):
        raise ValueError("the README text does not fit the outcome of the short-solution control")

    def span(name: str) -> str:
        return f"{v[name]} [{v[name + 'Low']}, {v[name + 'High']}]"

    arms = (
        ("Base model, seed-0 evaluation", v["CtlAccBaseSeed"]),
        ("Base model, mean of four evaluations", v["CtlAccBaseFour"]),
        ("Full, short solutions (two seeds)", v["CtlAccShort"]),
        ("Full, long traces, same problems (one seed)", v["CtlAccLongmatch"]),
        ("Full, long traces, subset 1 (seed 1)", v["CtlAccOriginal"]),
    )
    lines = [
        "These analyses were added after the main results (post-hoc, exploratory) and change no "
        "verdict of the preregistration. Their plans and decision rule are in "
        "[`docs/deviations.md`](docs/deviations.md).",
        "",
        "### Short chain-of-thought control and matched long traces",
        "",
        "Full fine-tuning on the short NuminaMath solutions instead of the long traces, and a "
        "matched run on the long traces of the same problems. Accuracy on MATH-500:",
        "",
        "| Arm | Accuracy (%) |",
        "| --- | --- |",
        *(f"| {arm} | {accuracy} |" for arm, accuracy in arms),
        "",
        f"The short arm ends {span('CtlBaseDiff')} points from the mean of the four base "
        f"evaluations (the reference of the rule fixed beforehand), {span('CtlBaseSeedDiff')} "
        f"from the seed-0 evaluation and {span('CtlLongDiff')} from the matched long arm, below "
        "it. By the rule, the long traces add no further loss in this recipe beyond that seen "
        "after fine-tuning on short solutions, which lowers the accuracy as well. The matched "
        f"long arm minus the original run on subset 1 is {span('CtlMixDiff')} points, so by the "
        "rule the problem mix counts as influential.",
        "",
        f"With LoRA (two seeds, outside the rule) the short solutions reach "
        f"{v['CtlLoraShortAcc']}% against {v['CtlLoraLongAcc']}% for LoRA on the long traces of "
        f"subset 1, {span('CtlLoraDiff')} points: the opposite direction to full fine-tuning, on "
        "a different problem set.",
        "",
        "Limits:",
        "",
        "- The short arm overfits heavily; its accuracy is that of the last checkpoint.",
        f"- The short set is {v['CtlShareCnkShort']}% problems of one source "
        f"(`{v['CtlSourceName']}`), against {v['CtlShareCnkOriginal']}% in subset 1.",
        "- The contrast is long R1 traces against short solutions with everything that comes "
        "with them (style, think tags, self-correction, number of target tokens; mean response "
        f"length {v['CtlTokensShort']} against {v['CtlTokensLongmatch']} tokens). It does not "
        "isolate trace length.",
        "- The matched long arm is a single run, with full fine-tuning only.",
        "- Nothing here says what happens with other data recipes or sizes.",
        "",
        f"### Continuation to {v['ExtLimit']} tokens",
        "",
        f"Responses of the base model and of the six full and six LoRA main runs that stopped at "
        f"{v['NewTokens']} tokens and did not end in a repeated block were continued to "
        f"{v['ExtLimit']} tokens, prompt included, and graded again. Of {v['ExtAllContinued']} "
        f"continued responses {v['ExtAllFinished']} finished and {v['ExtAllCorrect']} of those "
        f"are correct; {v['ExtAllLost']} that were correct before stopped being correct. "
        f"Accuracy changed by {v['ExtFullDiff']} points on average over the full runs "
        f"({v['ExtFullDiffMin']} to {v['ExtFullDiffMax']} per run), {v['ExtLoraDiff']} over the "
        f"LoRA runs and {v['ExtBaseDiff']} for the base model, against differences from the "
        f"base model of {v['DeltaFull']} (full) and {v['DeltaLora']} (LoRA) points at "
        f"{v['NewTokens']} tokens.",
        "",
        "Limits:",
        "",
        "- The models were trained on shorter sequences, so what lies beyond that length is "
        "outside the training distribution; nothing is said about a model trained on longer "
        "sequences.",
        "- Looping responses were not continued, and no budget beyond this one doubling was tried.",
        f"- In a hand check of {v['AuditCorrectN']} responses that are correct after the "
        "continuation, reading the end of each rather than every step, "
        f"{v['AuditCorrectFalsePositive']} was graded correct although it concludes that three "
        "values are solutions. A derivation that leads to the answer could be followed in only "
        f"{v['AuditCorrectConsistent']} of the {v['AuditCorrectN']}; in the others the response "
        "contradicts itself or says that the problem is flawed and then gives an answer. In "
        "this sample, then, part of the gain is answers that were not derived.",
        f"- The main evaluation grades by the same rule. Of its {v['AuditBoxedCorrect']} correct "
        f"responses (base model and twelve main runs), {v['AuditBoxedMulti']} "
        f"({v['AuditBoxedShare']}%) name more than one different boxed value after the closing "
        "think tag. This bounds the uncertainty of the rule from above; it is not a "
        "false-positive rate.",
    ]
    return "\n".join(lines)


def _replace_block(text: str, start: str, end: str, block: str, path: Path) -> str:
    if start not in text or end not in text:
        raise ValueError(f"{path} lacks the {start} and {end} markers")
    head, _, rest = text.partition(start)
    _, _, tail = rest.partition(end)
    return f"{head}{start}\n{block}\n{end}{tail}"


def update_readme(path: Path, values: Mapping[str, str]) -> bool:
    """Replace the blocks between the markers; True if the file changed."""
    text = Path(path).read_text(encoding="utf-8")
    new = _replace_block(text, README_START, README_END, readme_results(values), path)
    # The second block is optional, and needs the control and continuation values.
    if POSTHOC_START in text:
        new = _replace_block(new, POSTHOC_START, POSTHOC_END, readme_posthoc(values), path)
    if new == text:
        return False
    atomic_write_text(Path(path), new)
    return True


def markdown_tables(path: Path) -> str:
    """The headings and tables of a Markdown file, for the appendix."""
    blocks: list[str] = []
    rows: list[list[str]] = []
    options: dict[str, str] = {}

    def flush() -> None:
        if len(rows) > 2:
            header, body = rows[0], rows[2:]
            table = wrapped_table(
                [inline(c) for c in header],
                [[inline(c) for c in r] for r in body],
                columns=options.get("columns"),
                spaced="spaced" in options,
                breaking="breaking" in options,
            )
            blocks.append(r"{\small" + "\n" + table + "}\n")
            options.clear()
        rows.clear()

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
            continue
        flush()
        found = re.fullmatch(r"<!-- tex: (.*) -->", line.strip())
        if found:
            for part in found[1].split(";"):
                key, _, value = part.strip().partition("=")
                options[key] = value
        if line.startswith("> "):
            blocks.append(
                r"\par\smallskip{\footnotesize\noindent " + inline(line[2:]) + r"\par}" + "\n"
            )
        if line.startswith("## "):
            heading = rf"\medskip\noindent\textbf{{{inline(line[3:])}}}\par\nobreak\smallskip"
            blocks.append(heading + "\n")
    flush()
    return "\n".join(blocks)


QUANT_MODELS = {"base-0.5b": "Base", "lora-d1-t1": "Lora", "full-d1-t1": "Full"}
QUANT_SCHEMES = {"fp8": "Weights", "fp8kv": "Kv", "fp8kvcal": "KvCal", "awq": "Awq"}
VALIDATION_NAMES = (
    "ValidationRiseStep",
    "ValidationRiseEpoch",
    "ValidationFullBefore",
    "ValidationFullEnd",
    "ValidationLoraBefore",
    "ValidationLoraEnd",
)
REVERSAL_NAMES = (
    "ReversalLoraFull",
    "ReversalVsBaseFull",
    "ReversalVsBaseLora",
    "ReversalSubsetsLow",
    "ReversalSubsetsHigh",
    "ReversalFullSubsetsLow",
    "ReversalFullSubsetsHigh",
    "ReversalLoraSubsetsLow",
    "ReversalLoraSubsetsHigh",
)
DERIVED_NAMES = (
    *REVERSAL_NAMES,
    *VALIDATION_NAMES,
    "BaseTokensPerCorrect",
    "TrainedTokensPerCorrectLow",
    "TrainedTokensPerCorrectHigh",
    "CostRatioLow",
    "CostRatioHigh",
    *(f"Quant{m}{s}" for m in QUANT_MODELS.values() for s in QUANT_SCHEMES.values()),
)


def validation_macros(analysis: Path, epochs: int) -> dict[str, str]:
    """Validation loss around the largest rise of full fine-tuning, and at the end, by method.

    Means over the six runs of each method. The step is the one before the largest rise
    between two evaluations of the mean full curve; the epoch is the one that follows it.
    """
    curves: dict[str, dict[int, list[float]]] = {"full": {}, "lora": {}}
    for r in _optional(analysis / "validation.csv"):
        method, _, rest = r["run_id"].partition("-d")
        if method in curves and "repeat" not in r["run_id"] and rest[:1].isdigit():
            curves[method].setdefault(int(r["step"]), []).append(float(r["loss"]))
    if not curves["full"] or not curves["lora"]:
        return {}
    mean = {m: {s: sum(v) / len(v) for s, v in c.items()} for m, c in curves.items()}
    steps = sorted(mean["full"])
    before = max(
        steps[:-1], key=lambda s: mean["full"][steps[steps.index(s) + 1]] - mean["full"][s]
    )
    end = steps[-1]
    return {
        "ValidationRiseStep": f"{before:,}",
        "ValidationRiseEpoch": str(before * epochs // end + 1),
        "ValidationFullBefore": f"{mean['full'][before]:.3f}",
        "ValidationFullEnd": f"{mean['full'][end]:.3f}",
        "ValidationLoraBefore": f"{mean['lora'][before]:.3f}",
        "ValidationLoraEnd": f"{mean['lora'][end]:.3f}",
    }


def reversal_macros(analysis: Path) -> dict[str, str]:
    """Reversal rates the text quotes: matched LoRA against full, and between data subsets."""
    rates = {r["comparison"]: float(r["rate"]) for r in _optional(analysis / "reversal.csv")}
    if not rates:
        return {}

    def span(method: str) -> list[float]:
        return [v for k, v in rates.items() if k.startswith(f"{method}_subset")]

    both = span("full") + span("lora")
    values = {
        "ReversalLoraFull": rates["lora_vs_full_matched"],
        "ReversalVsBaseFull": rates["full_vs_base"],
        "ReversalVsBaseLora": rates["lora_vs_base"],
        "ReversalSubsetsLow": min(both),
        "ReversalSubsetsHigh": max(both),
        "ReversalFullSubsetsLow": min(span("full")),
        "ReversalFullSubsetsHigh": max(span("full")),
        "ReversalLoraSubsetsLow": min(span("lora")),
        "ReversalLoraSubsetsHigh": max(span("lora")),
    }
    return {name: f"{value:.2f}" for name, value in values.items()}


def derived(analysis: Path) -> dict[str, str]:
    """Cost of a correct answer and the quantization effects, as the text quotes them."""
    values = dict.fromkeys(DERIVED_NAMES, MISSING)
    summary = [
        r
        for r in _optional(analysis / "summary.csv")
        if r["benchmark"] == "math500" and r["eval_seed"] == "0"
    ]
    cost = {r["model_id"]: float(r["tokens_per_correct"]) for r in summary}
    bases = {r["run_id"]: r["base"] for r in _optional(analysis / "learning.csv")}
    if bases and all(run in cost and base in cost for run, base in bases.items()):
        ratios = [cost[run] / cost[base] for run, base in bases.items()]
        small = [cost[run] for run, base in bases.items() if base == "base-0.5b"]
        values |= {
            "BaseTokensPerCorrect": f"{cost['base-0.5b']:,.0f}",
            "TrainedTokensPerCorrectLow": f"{min(small):,.0f}",
            "TrainedTokensPerCorrectHigh": f"{max(small):,.0f}",
            "CostRatioLow": f"{min(ratios):.1f}",
            "CostRatioHigh": f"{max(ratios):.1f}",
        }
    values |= reversal_macros(analysis)
    quant = _optional(analysis / "quantization_accuracy.csv")
    for r in quant:
        model, scheme = QUANT_MODELS.get(r["model_id"]), QUANT_SCHEMES.get(r["scheme"])
        if model and scheme:
            low, high = signed(r["delta_low"]), signed(r["delta_high"])
            values[f"Quant{model}{scheme}"] = f"{signed(r['delta'])} [{low}, {high}]"
    return values


def build(analysis: Path, results: Path, docs: Path, out: Path) -> dict[str, str]:
    """Write numbers.tex, the tables and the deviations appendix into `out`."""
    from scripts.report import control, detail, system

    analysis, out = Path(analysis), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    values = macros(analysis, Path(results) / "data/summary.json")
    values |= derived(analysis)
    values |= system.macros(Path(results))
    values |= settings(Path(docs).parent / "configs/train")
    values |= validation_macros(analysis, int(values["Epochs"]))
    values |= detail.macros(analysis, Path(results), Path(docs).parent)
    values |= control.macros(analysis)
    lines = [
        rf"\newcommand{{\{name}}}{{{tied_minus(value)}}}" for name, value in sorted(values.items())
    ]
    atomic_write_text(out / "numbers.tex", "\n".join(lines) + "\n")
    tables = {
        "runs": runs_table,
        "benchmarks": benchmarks_table,
        "learning": learning_table,
        "quantization_accuracy": quantization_table,
        "nll": nll_table,
        "variance": variance_table,
        "reversal": reversal_table,
        "quantization_terciles": detail.terciles_table,
        "control": control.arms_table,
        "extension": control.extension_table,
    }
    for name, make in tables.items():
        atomic_write_text(out / f"table_{name}.tex", tied_minus(make(analysis)))
    notes = {
        "quantization_accuracy": detail.quantization_note(analysis),
        "quantization_terciles": detail.terciles_note(analysis),
        "variance": detail.variance_note(analysis),
        "nll": NLL_NOTE,
    }
    for name, note in notes.items():
        atomic_write_text(out / f"table_{name}-note.tex", tied_minus(note))
    for stale in out.glob("system_*.tex"):
        stale.unlink()
    for path in sorted((Path(results) / "system").glob("*.csv")):
        for suffix, body, note in system.system_tables(path):
            atomic_write_text(out / f"system_{path.stem}{suffix}.tex", tied_minus(body))
            atomic_write_text(out / f"system_{path.stem}{suffix}-note.tex", tied_minus(note) + "\n")
    if (Path(results) / "system" / "distributed.csv").exists():
        atomic_write_text(out / "system_summary.tex", system.distributed_summary(Path(results)))
    atomic_write_text(out / "table_rules.tex", tied_minus(rules_table(Path(docs) / "prereg.md")))
    atomic_write_text(
        out / "deviations.tex", tied_minus(markdown_tables(Path(docs) / "deviations.md"))
    )
    return values


def used_macros(source: str) -> set[str]:
    """Names of generated macros a LaTeX source refers to."""
    from scripts.report import control, detail, system

    names = set(VALUE_MACROS) | set(VERDICT_MACROS) | set(DATA_MACROS) | set(SETTING_MACROS)
    names |= set(DERIVED_NAMES) | set(system.NAMES) | set(detail.NAMES) | set(control.NAMES)
    names |= {f"{m}Noise{t}" for m in ("Analytic", "Measured") for t in ("Full", "Lora")}
    names |= {f"SigmaRatio{t}{m}" for t in ("Full", "Lora") for m in ("", "Low", "High")}
    return {m for m in re.findall(r"\\([A-Za-z]+)", source) if m in names}


def package(paper: Path, archive: Path) -> Path:
    """Zip the paper folder; it can be uploaded to Overleaf as it is."""
    return Path(shutil.make_archive(str(archive), "zip", paper))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    parser.add_argument("--out", type=Path, default=Path("paper/generated"))
    parser.add_argument("--zip", type=Path, help="also write ZIP.zip of the paper folder")
    parser.add_argument("--readme", type=Path, help="fill the result table of this README")
    args = parser.parse_args(argv)
    values = build(args.analysis, args.results, args.docs, args.out)
    missing = sorted(name for name, value in values.items() if value == MISSING)
    print(f"{len(values) - len(missing)} macros filled, {len(missing)} still missing")
    if args.readme:
        update_readme(args.readme, values)
    paper = args.out.parent
    if args.zip:
        print(package(paper, args.zip))
    if shutil.which("latexmk"):
        command = ["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"]
        subprocess.run(command, cwd=paper, check=True)


if __name__ == "__main__":
    main()
