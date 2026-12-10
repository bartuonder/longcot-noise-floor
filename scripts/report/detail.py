"""Numbers behind the detailed statements of the paper, all derived from stored results.

Nothing is typed into the text: counts, rates and differences come from the analysis tables
(`results/analysis`), the system measurements, the data summary, the pinned requirements and
the cost ledger. A missing input leaves its macros open (MISSING), as in `tex.macros`.
"""

import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

from eval.decisions import SMALLEST_EFFECT
from eval.reference import LUO_REPORTED, REPORTED_MATH, SANITY_BAND
from eval.stats import LEVEL
from scripts.report import tex

MODELS = {"base-0.5b": "Base", "lora-d1-t1": "Lora", "full-d1-t1": "Full"}
RUNS = {"full-d1-t1": "Full", "lora-d1-t1": "Lora"}
TERCILES = {"short": "Short", "middle": "Middle", "long": "Long"}
# Schemes whose relative loss and NLL difference the text quotes.
QUOTED = {"awq": "Awq", "fp8kv": "Kv"}
POSTHOC_SCHEMES = ("fp8kvcal",)

NAMES = (
    "ReportedMathSmall",
    "ReportedMathLarge",
    "SanityLow",
    "SanityHigh",
    "BaseLargeAccuracy",
    "BaseSeedMean",
    "BaseSeedGap",
    "BaseRecheckAccuracy",
    "NgramSize",
    "JaccardThreshold",
    "RatioThreshold",
    "ContamExact",
    "ContamNgram",
    "ContamRatio",
    "FinishedWrongBase",
    "FinishedWrongFull",
    "FinishedWrongLora",
    "FinishedWrongChangeFull",
    "FinishedWrongChangeLora",
    "BudgetBaseAtEight",
    "BudgetBaseAtSixteen",
    "BudgetFullAtEight",
    "BudgetFullAtSixteen",
    "BudgetLoraAtEight",
    "BudgetLoraAtSixteen",
    "BudgetGainFull",
    "BudgetGainLora",
    "TruncationShareLora",
    "TruncationShareLoraLow",
    "TruncationShareLoraHigh",
    *(f"Single{m}{s}" for m in RUNS.values() for s in ("", "Low", "High")),
    "SigmaRunFull",
    "SigmaRunLora",
    "NondetDiffFull",
    "NondetRoundedFull",
    "NondetRoundedLora",
    "ReportLargeRelation",
    "LuoVersion",
    "LuoDate",
    "NoiseBaseEvals",
    "NoiseBaseDf",
    "NoiseBasePods",
    "NoiseBaseSd",
    "NoiseTrainedEvals",
    "NoiseTrainedDf",
    "NoiseTrainedPods",
    "NoiseTrainedSd",
    "NoisePooledDf",
    "NoiseTrainedRatioFull",
    "NoiseTrainedRatioFullLow",
    "NoiseTrainedRatioFullHigh",
    "NoiseTrainedRatioLora",
    "NoiseTrainedRatioLoraLow",
    "NoiseTrainedRatioLoraHigh",
    "NoiseLeastPooled",
    "NoiseLeastTrained",
    "RelLossSmall",
    "RelLossSmallLow",
    "RelLossSmallHigh",
    "RelLossSix",
    "RelLossSixLow",
    "RelLossSixHigh",
    "RelLossLarge",
    "RelLossLargeLow",
    "RelLossLargeHigh",
    "RelLossGap",
    "RelLossGapLow",
    "RelLossGapHigh",
    "LuoBaseMean",
    "LuoMeanAtFull",
    "LuoNumbersAt",
    "LuoUpTo",
    "LuoGemmaLeft",
    "LuoRelAtFull",
    "LuoRelMathFull",
    "LuoRelMathLora",
    "LuoRelThreeFull",
    "LuoRelThreeLora",
    "LuoEpochs",
    "LuoBatchSize",
    "LuoRate",
    "MathMeanFull",
    "MathMeanLora",
    "ThreeBase",
    "ThreeFull",
    "ThreeLora",
    "AdapterExclusion",
    "FinAccBase",
    "FinAccFull",
    "FinAccLora",
    "FinShareBase",
    "FinShareFull",
    "FinShareLora",
    "FinDiffFull",
    "FinDiffFullLow",
    "FinDiffFullHigh",
    "FinDiffLora",
    "FinDiffLoraLow",
    "FinDiffLoraHigh",
    "FinQuestionsFull",
    "FinQuestionsLora",
    "NondetDiffLora",
    "NondetRawFull",
    "NondetRawLora",
    *(
        f"Quant{g}{c}"
        for g in ("Pre", "Post")
        for c in ("Variants", "LongWorse", "Undetermined", "ShortWorse")
    ),
    "QuantLongFloorLow",
    "QuantLongFloorHigh",
    *(
        f"QuantRel{m}{s}{t}"
        for m in MODELS.values()
        for s in QUOTED.values()
        for t in TERCILES.values()
    ),
    *(f"NllAwq{m}{w}" for m in MODELS.values() for w in ("First", "Last")),
    *(f"NllSlope{s}{m}" for s in QUOTED.values() for m in MODELS.values()),
    *(f"KvCalMinusKv{m}" for m in MODELS.values()),
    "PodDiff",
    "VllmVersion",
    "LigerVersion",
)


def is_posthoc(row: Mapping[str, str]) -> bool:
    return row["scheme"] in POSTHOC_SCHEMES


NO_CORRECTION = (
    f"The intervals are not corrected for multiple comparisons: each is a separate "
    f"{100 * LEVEL:.0f}\\% interval, so with so many of them some may exclude zero by chance."
)


def one_decimal(value: float) -> str:
    """One decimal, halves rounded up as in the tables: 1.15 is 1.2, not 1.1."""
    exact = Decimal(repr(round(value, 9)))
    return str(exact.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def reference(analysis: Path) -> dict[str, str]:
    rows = [r for r in tex._optional(analysis / "summary.csv") if r["benchmark"] == "math500"]
    made = {
        "ReportedMathSmall": one_decimal(REPORTED_MATH["0.5b"]),
        "ReportedMathLarge": one_decimal(REPORTED_MATH["1.5b"]),
        "SanityLow": f"{SANITY_BAND[0]:.0f}",
        "SanityHigh": f"{SANITY_BAND[1]:.0f}",
    }
    evaluations = [float(r["accuracy"]) for r in rows if r["model_id"] == "base-0.5b"]
    if evaluations:
        made["BaseSeedMean"] = tex.points(str(sum(evaluations) / len(evaluations)))
        first = [
            float(r["accuracy"])
            for r in rows
            if r["model_id"] == "base-0.5b" and r["eval_seed"] == "0"
        ]
        made["BaseSeedGap"] = tex.points(str(sum(evaluations) / len(evaluations) - first[0]))
    large = [r for r in rows if r["model_id"] == "base-1.5b" and r["eval_seed"] == "0"]
    if large:
        made["BaseLargeAccuracy"] = tex.points(large[0]["accuracy"])
        agrees = made["BaseLargeAccuracy"] == made["ReportedMathLarge"]
        made["ReportLargeRelation"] = "the same as" if agrees else "different from"
    return made


def contamination(results: Path) -> dict[str, str]:
    from src.data.contamination import JACCARD_THRESHOLD, NGRAM, RATIO_THRESHOLD

    made = {
        "NgramSize": str(NGRAM),
        "JaccardThreshold": f"{JACCARD_THRESHOLD:.1f}",
        "RatioThreshold": f"{RATIO_THRESHOLD:.0f}",
    }
    path = Path(results) / "data/summary.json"
    if path.exists():
        found = json.loads(path.read_text(encoding="utf-8"))["contaminated"]
        for rule in ("exact", "ngram", "ratio"):
            made[f"Contam{rule.capitalize()}"] = str(found.get(rule, 0))
    return made


def outcomes(analysis: Path) -> dict[str, str]:
    """Where the responses of the trained models fall, and the accuracy within a budget."""
    made: dict[str, str] = {}
    wrong = {
        r["group"]: float(r["share"])
        for r in tex._optional(analysis / "outcomes.csv")
        if r["category"] == "finished_wrong"
    }
    for group, title in (("base", "Base"), ("full", "Full"), ("lora", "Lora")):
        if group in wrong:
            made[f"FinishedWrong{title}"] = tex.points(str(wrong[group]))
            if group != "base" and "base" in wrong:
                made[f"FinishedWrongChange{title}"] = tex.signed(str(wrong[group] - wrong["base"]))
    budget = {(r["group"], int(r["budget"])): float(r["accuracy"]) for r in budget_rows(analysis)}
    for group, title in (("base", "Base"), ("full", "Full"), ("lora", "Lora")):
        for size, word in ((8192, "Eight"), (16384, "Sixteen")):
            if (group, size) in budget:
                made[f"Budget{title}At{word}"] = tex.points(str(budget[group, size]))
        if group != "base" and (group, 8192) in budget:
            gain = budget[group, 16384] - budget[group, 8192]
            made[f"BudgetGain{title}"] = tex.points(str(gain))
    values = {r["name"]: r["value"] for r in tex._optional(analysis / "values.csv")}
    for suffix in ("", "_low", "_high"):
        name = f"truncation_share_lora{suffix}"
        if name in values:
            made[f"TruncationShareLora{suffix.title().replace('_', '')}"] = tex.plain(2)(
                values[name]
            )
    return made


def budget_rows(analysis: Path) -> list[dict[str, str]]:
    return [r for r in tex._optional(analysis / "budget.csv") if r["group"]]


def single_runs(analysis: Path) -> dict[str, str]:
    """Question-level bootstrap interval of one run of each type (as in Table 2)."""
    made = {}
    for r in tex._optional(analysis / "summary.csv"):
        title = RUNS.get(r["model_id"])
        if title and r["benchmark"] == "math500" and r["eval_seed"] == "0":
            made[f"Single{title}"] = tex.signed(r["delta"])
            made[f"Single{title}Low"] = tex.signed(r["delta_low"])
            made[f"Single{title}High"] = tex.signed(r["delta_high"])
    return made


def run_spread(analysis: Path) -> dict[str, str]:
    """Standard deviation between the six runs of a type, in points: ratio times noise."""
    noise = {r["method"]: float(r["used_sd"]) for r in tex._optional(analysis / "noise.csv")}
    made = {}
    for r in tex._optional(analysis / "sigma_ratio.csv"):
        if r["method"] in noise:
            made[f"SigmaRun{r['method'].title()}"] = one_decimal(
                100 * float(r["ratio"]) * noise[r["method"]]
            )
    return made


def nondeterminism(analysis: Path) -> dict[str, tuple[float, float]]:
    """Per type: difference of a run and its repeat, and the estimate before clipping.

    Both in points; the estimate is (difference squared over two) minus the variance of the
    evaluation noise, which `eval.stats.nondeterminism_variance` clips at zero.
    """
    accuracy = {
        r["model_id"]: float(r["accuracy"])
        for r in tex._optional(analysis / "summary.csv")
        if r["benchmark"] == "math500" and r["eval_seed"] == "0"
    }
    noise = {r["method"]: float(r["used_sd"]) for r in tex._optional(analysis / "noise.csv")}
    made = {}
    for method in ("full", "lora"):
        first, repeat = accuracy.get(f"{method}-d1-t1"), accuracy.get(f"{method}-d1-t1-repeat")
        if first is not None and repeat is not None and method in noise:
            difference = 100 * abs(first - repeat)
            made[method] = (difference, difference**2 / 2 - (100 * noise[method]) ** 2)
    return made


def displayed_difference(analysis: Path, method: str) -> str:
    """Difference of a run and its repeat between the accuracies as Table 2 prints them."""
    accuracy = {
        r["model_id"]: tex.points(r["accuracy"])
        for r in tex._optional(analysis / "summary.csv")
        if r["benchmark"] == "math500" and r["eval_seed"] == "0"
    }
    first, repeat = accuracy[f"{method}-d1-t1"], accuracy[f"{method}-d1-t1-repeat"]
    return str(abs(Decimal(first) - Decimal(repeat)))


def repeats(analysis: Path) -> dict[str, str]:
    made = {}
    for method, (difference, raw) in nondeterminism(analysis).items():
        made[f"NondetDiff{method.title()}"] = one_decimal(difference)
        made[f"NondetRaw{method.title()}"] = f"{raw:+.2f}"
        made[f"NondetRounded{method.title()}"] = displayed_difference(analysis, method)
    return made


def counts(rows: Sequence[Mapping[str, str]]) -> dict[str, int]:
    low = [float(r["long_minus_short_low"]) for r in rows]
    high = [float(r["long_minus_short_high"]) for r in rows]
    return {
        "Variants": len(rows),
        "LongWorse": sum(h < 0 for h in high),
        "ShortWorse": sum(v > 0 for v in low),
        "Undetermined": sum(a <= 0 <= b for a, b in zip(low, high, strict=True)),
    }


def quantization(analysis: Path, results: Path) -> dict[str, str]:
    rows = tex._optional(analysis / "quantization_accuracy.csv")
    made: dict[str, str] = {}
    if rows:
        groups = {
            "Pre": [r for r in rows if not is_posthoc(r)],
            "Post": [r for r in rows if is_posthoc(r)],
        }
        for group, chosen in groups.items():
            made |= {f"Quant{group}{k}": str(v) for k, v in counts(chosen).items()}
        floor = [float(r["bf16_long"]) for r in rows]
        made["QuantLongFloorLow"] = tex.points(str(min(floor)))
        made["QuantLongFloorHigh"] = tex.points(str(max(floor)))
        change = {(r["model_id"], r["scheme"]): float(r["delta"]) for r in rows}
        for model, title in MODELS.items():
            if (model, "fp8kvcal") in change and (model, "fp8kv") in change:
                gap = change[model, "fp8kvcal"] - change[model, "fp8kv"]
                made[f"KvCalMinusKv{title}"] = tex.signed(str(gap))
    for r in tex._optional(analysis / "quantization_terciles.csv"):
        scheme, model = QUOTED.get(r["scheme"]), MODELS.get(r["model_id"])
        if scheme and model:
            made[f"QuantRel{model}{scheme}{TERCILES[r['tercile']]}"] = (
                f"{100 * float(r['relative_change']):+.0f}"
            )
    made |= nll_differences(analysis)
    accuracy = {
        (r["model_id"], r["scheme"]): float(r["accuracy"])
        for r in tex._optional(Path(results) / "system/quantization.csv")
    }
    if ("base-0.5b", "bf16") in accuracy and ("base-0.5b-recheck", "bf16") in accuracy:
        gap = accuracy["base-0.5b", "bf16"] - accuracy["base-0.5b-recheck", "bf16"]
        made["PodDiff"] = one_decimal(100 * abs(gap))
        made["BaseRecheckAccuracy"] = tex.points(str(accuracy["base-0.5b-recheck", "bf16"]))
    return made


def nll_differences(analysis: Path) -> dict[str, str]:
    """NLL of a quantized variant minus bf16, by response position: ends and slope.

    The slope is a least-squares line over the position bins, in NLL per 1,024 tokens.
    """
    curves: dict[str, dict[int, float]] = {}
    for r in tex._optional(analysis / "quantization_nll.csv"):
        curves.setdefault(r["model_id"], {})[int(r["position_from"])] = float(r["mean_nll"])
    made = {}
    for model, title in MODELS.items():
        reference = curves.get(f"{model}.bf16")
        for scheme, short in QUOTED.items():
            variant = curves.get(f"{model}.{scheme}")
            if not reference or not variant:
                continue
            positions = sorted(set(reference) & set(variant))
            gap = [variant[p] - reference[p] for p in positions]
            slope = np.polyfit(np.array(positions) / 1024, gap, 1)[0]
            slope = round(float(slope), 4) + 0.0  # no negative zero
            made[f"NllSlope{short}{title}"] = f"{slope:+.4f}"
            if scheme == "awq":
                made[f"NllAwq{title}First"] = f"{gap[0]:.3f}"
                made[f"NllAwq{title}Last"] = f"{gap[-1]:.3f}"
    return made


def versions(root: Path) -> dict[str, str]:
    made = {}
    for name, file, package in (
        ("VllmVersion", "requirements-vllm.lock", "vllm"),
        ("LigerVersion", "requirements-gpu.lock", "liger-kernel"),
    ):
        path = Path(root) / file
        if path.exists():
            found = re.search(rf"(?m)^{package}==([\w.]+)", path.read_text(encoding="utf-8"))
            if found:
                made[name] = found[1]
    return made


def noise_sources(analysis: Path) -> dict[str, str]:
    """Where the measured evaluation noise comes from, and the RQ2 ratio without the base model."""
    made = {}
    models = tex._optional(analysis / "noise_models.csv")
    if models:
        made["NoisePooledDf"] = str(sum(int(r["df"]) for r in models))
    for r in models:
        title = "Base" if r["model_id"].startswith("base") else "Trained"
        made[f"Noise{title}Evals"] = str(int(r["evaluations"]))
        made[f"Noise{title}Df"] = str(int(r["df"]))
        made[f"Noise{title}Pods"] = str(int(r["pods"]))
        made[f"Noise{title}Sd"] = tex.points(r["measured_sd"])
    for r in tex._optional(analysis / "noise_sensitivity.csv"):
        title = r["method"].title()
        if r["source"] == "pooled" and title == "Full":
            made["NoiseLeastPooled"] = f"{float(r['least_detectable_ratio']):.1f}"
        if r["source"] == "trained":
            made[f"NoiseTrainedRatio{title}"] = f"{float(r['ratio']):.2f}"
            made[f"NoiseTrainedRatio{title}Low"] = f"{float(r['ratio_low']):.2f}"
            made[f"NoiseTrainedRatio{title}High"] = f"{float(r['ratio_high']):.2f}"
            made["NoiseLeastTrained"] = f"{float(r['least_detectable_ratio']):.1f}"
    return made


def relative(before: float, after: float) -> float:
    """Loss as a percentage of the starting value."""
    return 100 * (before - after) / before


def luo_comparison(analysis: Path) -> dict[str, str]:
    """Numbers written in Luo et al., next to our mean accuracy over the three benchmarks."""
    rate = f"{LUO_REPORTED['learning_rate']:.0e}".split("e")
    made = {
        "LuoBaseMean": one_decimal(LUO_REPORTED["base_mean"]).removesuffix(".0"),
        "LuoNumbersAt": "Section 2.3",
        "LuoUpTo": one_decimal(LUO_REPORTED["abstract_loss_at_8k"]).removesuffix(".0"),
        "LuoGemmaLeft": one_decimal(LUO_REPORTED["gemma_share_of_baseline_at_8k"]).removesuffix(
            ".0"
        ),
        "LuoRelAtFull": f"{relative(LUO_REPORTED['base_mean'], LUO_REPORTED['mean_at_220k']):.0f}",
        "LuoMeanAtFull": one_decimal(LUO_REPORTED["mean_at_220k"]).removesuffix(".0"),
        "LuoEpochs": str(LUO_REPORTED["epochs_8k"]),
        "LuoBatchSize": str(LUO_REPORTED["batch_size_8k"]),
        "LuoRate": f"\\ensuremath{{{rate[0]}\\times 10^{{{int(rate[1])}}}}}",
    }
    means: dict[str, dict[str, float]] = {}
    for r in tex._optional(analysis / "summary.csv"):
        if r["eval_seed"] == "0" and r["model_id"].count("1.5b") == 0:
            means.setdefault(r["model_id"], {})[r["benchmark"]] = float(r["accuracy"])
    three = {m: np.mean(list(v.values())) for m, v in means.items() if len(v) == 3}
    base_math = means.get("base-0.5b", {}).get("math500")
    for method in ("full", "lora"):
        math = [v["math500"] for m, v in means.items() if re.fullmatch(rf"{method}-d\d-t\d", m)]
        if math:
            made[f"MathMean{method.title()}"] = tex.points(str(np.mean(math)))
            if base_math:
                made[f"LuoRelMath{method.title()}"] = f"{relative(base_math, np.mean(math)):.0f}"
    if "base-0.5b" in three:
        made["ThreeBase"] = tex.points(str(three["base-0.5b"]))
    for method in ("full", "lora"):
        runs = [v for m, v in three.items() if re.fullmatch(rf"{method}-d\d-t\d", m)]
        if runs:
            made[f"Three{method.title()}"] = tex.points(str(np.mean(runs)))
            if "base-0.5b" in three:
                made[f"LuoRelThree{method.title()}"] = (
                    f"{relative(three['base-0.5b'], np.mean(runs)):.0f}"
                )
    return made


def relative_loss(analysis: Path) -> dict[str, str]:
    """RQ6: change of accuracy relative to the base model of the same size (post-hoc)."""
    names = {
        "0.5B LoRA subset 1 seed 1": "RelLossSmall",
        "0.5B LoRA six runs": "RelLossSix",
        "1.5B LoRA subset 1 seed 1": "RelLossLarge",
        "1.5B minus 0.5B, LoRA subset 1 seed 1": "RelLossGap",
    }
    made = {}
    for r in tex._optional(analysis / "relative_loss.csv"):
        name = names[r["comparison"]]
        made[name] = tex.signed(r["relative_change"])
        made[f"{name}Low"] = tex.signed(r["relative_low"])
        made[f"{name}High"] = tex.signed(r["relative_high"])
    return made


def adapter_exclusion(analysis: Path) -> dict[str, str]:
    """RQ3: which effects of the smallest size the interval of LoRA minus full excludes."""
    values = {r["name"]: r["value"] for r in tex._optional(analysis / "values.csv")}
    if "lora_minus_full_high" not in values:
        return {}
    low, high = float(values["lora_minus_full_low"]), float(values["lora_minus_full_high"])
    effect = SMALLEST_EFFECT
    text = ""
    if high < effect:
        text += (
            f"The upper limit of the interval ({tex.signed(str(high))} points) is below the "
            f"smallest effect of interest ({100 * effect:.0f} points), so an advantage of LoRA of "
            "that size is excluded for these runs. "
        )
    else:
        text += "The interval does not exclude an advantage of LoRA of the smallest effect. "
    if low > -effect:
        text += (
            f"The lower limit ({tex.signed(str(low))} points) is above minus the smallest effect, "
            "so a disadvantage of that size is excluded as well."
        )
    return {"AdapterExclusion": text.strip()}


def finished_accuracy(analysis: Path) -> dict[str, str]:
    """Accuracy among finished responses (post-hoc): `finished.csv` of `scripts.report.extra`."""
    made = {}
    for r in tex._optional(analysis / "finished.csv"):
        if r["group"] == "base":
            made["FinAccBase"] = tex.points(r["finished_accuracy"])
            made["FinShareBase"] = tex.points(r["finished_share"])
        elif r["run_id"] == "mean":
            title = r["group"].title()
            made[f"FinAcc{title}"] = tex.points(r["finished_accuracy"])
            made[f"FinShare{title}"] = tex.points(r["finished_share"])
            made[f"FinDiff{title}"] = tex.signed(r["difference"])
            made[f"FinDiff{title}Low"] = tex.signed(r["difference_low"])
            made[f"FinDiff{title}High"] = tex.signed(r["difference_high"])
            made[f"FinQuestions{title}"] = str(int(float(r["questions_paired"]) + 0.5))
    return made


def luo_version(root: Path) -> dict[str, str]:
    """The arXiv version of the replicated study that was read, from the verification log."""
    path = Path(root) / "docs" / "verification.md"
    if not path.exists():
        return {}
    found = re.search(
        r"arxiv\.org/abs/2506\.07712>? \((v\d+), (\d+ [A-Z][a-z]{2} \d{4})\)",
        path.read_text(encoding="utf-8"),
    )
    if not found:
        return {}
    day = datetime.strptime(found[2], "%d %b %Y")
    return {"LuoVersion": found[1], "LuoDate": f"{day.day} {MONTHS[day.month - 1]} {day.year}"}


MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def macros(analysis: Path, results: Path, root: Path) -> dict[str, str]:
    values = dict.fromkeys(NAMES, tex.MISSING)
    for part in (
        reference(analysis),
        contamination(results),
        outcomes(analysis),
        single_runs(analysis),
        run_spread(analysis),
        repeats(analysis),
        finished_accuracy(analysis),
        noise_sources(analysis),
        adapter_exclusion(analysis),
        relative_loss(analysis),
        luo_comparison(analysis),
        quantization(analysis, results),
        versions(root),
        luo_version(root),
    ):
        values |= part
    return values


# ---------------------------------------------------------------------------- tables


def terciles_table(analysis: Path) -> str:
    """Relative change in accuracy of each length tercile under quantization (post-hoc)."""
    body = []
    for r in tex._optional(analysis / "quantization_terciles.csv"):
        if r["tercile"] == "short":
            body.append([tex.escape(r["model_id"]), tex.escape(tex.posthoc(r["scheme"]))])
            body[-1] += [""] * 3
        cell = f"{100 * float(r['relative_change']):+.0f}"
        low, high = (f"{100 * float(r[f'relative_{n}']):+.0f}" for n in ("low", "high"))
        body[-1][2 + list(TERCILES).index(r["tercile"])] = f"{cell} [{low}, {high}]"
    header = [
        "Model",
        "Scheme",
        *(tex.head(title, r"change (\%) {[95\% CI]}") for title in TERCILES.values()),
    ]
    return tex.table(header, body, "llrrr")


def terciles_note(analysis: Path) -> str:
    """How the table is made, and the bf16 accuracy each tercile starts from."""
    start: dict[str, dict[str, float]] = {}
    for r in tex._optional(analysis / "quantization_terciles.csv"):
        start.setdefault(r["model_id"], {})[r["tercile"]] = float(r["bf16"])
    text = (
        "Post-hoc. Change in accuracy of each third of the questions (by bf16 response length) "
        "divided by its bf16 accuracy, with a bootstrap interval over the questions of that "
        "third. bf16 accuracy (\\%) of the short, middle and long third: "
    )
    text += "; ".join(
        f"{tex.escape(model)} "
        + ", ".join(tex.points(str(accuracy[t])) for t in TERCILES if t in accuracy)
        for model, accuracy in start.items()
    )
    return text + ". " + NO_CORRECTION + "\n"


def quantization_note(analysis: Path) -> str:
    """Note of the accuracy table: the rule, and its counts for the two groups of rows."""
    rows = tex._optional(analysis / "quantization_accuracy.csv")
    text = (
        "Change: accuracy against the bf16 model of the same type. Long $-$ short: accuracy "
        "change of the longest minus the shortest third of questions (by bf16 response "
        "length). Short and long bf16: accuracy of those thirds in bf16. "
    )
    if not rows:
        return text + NO_CORRECTION + "\n"
    text += (
        "The preregistered rule supports the hypothesis for a row if the long $-$ short "
        "interval lies below zero. "
    )
    for label, chosen in (
        ("Preregistered rows", [r for r in rows if not is_posthoc(r)]),
        ("Rows marked post-hoc", [r for r in rows if is_posthoc(r)]),
    ):
        n = counts(chosen)
        text += (
            f"{label} ({n['Variants']}): interval below zero in {n['LongWorse']}, includes "
            f"zero in {n['Undetermined']}, above zero in {n['ShortWorse']}. "
        )
    return text.rstrip() + " " + NO_CORRECTION + "\n"


def variance_note(analysis: Path) -> str:
    """Definition of the repeat-pair estimate and why it is zero."""
    spread = nondeterminism(analysis)
    noise = {r["method"]: float(r["used_sd"]) for r in tex._optional(analysis / "noise.csv")}
    text = (
        "Components are variances in points$^2$; an estimate below zero is set to zero. "
        "Repeat pair: nondeterminism is the squared difference between a run and its repeat "
        "(same data, seed and settings), divided by two, minus the variance of the evaluation "
        "noise, from one pair per type (one degree of freedom); it includes differences between "
        "machines."
    )
    if spread:
        text += " Run and repeat differ by " + " and ".join(
            f"{one_decimal(d)} points ({tex.escape(m)})" for m, (d, _) in spread.items()
        )
        text += (
            f", against an evaluation noise of {one_decimal(100 * max(noise.values()))} points "
            "(standard deviation); the unclipped estimates are "
            + " and ".join(f"{raw:+.2f} ({tex.escape(m)})" for m, (_, raw) in spread.items())
            + ", so the zero is a clipped estimate: the repeats differ by less than evaluation "
            "noise alone would produce, and one pair per type cannot separate nondeterminism "
            "from it."
        )
        text += (
            r" The accuracies of Table~\ref{tab:table_runs} are rounded to one decimal, so "
            r"a run and its repeat differ there by \NondetRoundedFull{} (full) and "
            r"\NondetRoundedLora{} (LoRA) points, while the unrounded differences used here "
            r"are \NondetDiffFull{} and \NondetDiffLora{}."
        )
    return text + "\n"
