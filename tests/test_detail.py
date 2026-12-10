"""Numbers behind the detailed statements of the paper, and the records they rely on."""

import csv
import subprocess
from pathlib import Path

import pytest

from eval.reference import REPORTED_MATH, SANITY_BAND
from scripts.report import detail, system

REPO = Path(__file__).resolve().parents[1]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantization_rows() -> list[dict]:
    rows = []
    for model in ("base-0.5b", "lora-d1-t1", "full-d1-t1"):
        for scheme, (low, high) in {
            "fp8": (-0.01, 0.02),
            "fp8kv": (0.01, 0.05),
            "awq": (0.02, 0.06),
            "fp8kvcal": (0.02, 0.07),
        }.items():
            rows.append(
                {
                    "model_id": model,
                    "scheme": scheme,
                    "delta": -0.05 if scheme == "awq" else -0.01,
                    "long_minus_short": 0.03,
                    "long_minus_short_low": low,
                    "long_minus_short_high": high,
                    "bf16_short": 0.5,
                    "bf16_long": 0.1 if model == "base-0.5b" else 0.02,
                }
            )
    return rows


def test_liger_chunks_follow_from_the_ratio_of_vocabulary_to_hidden_size():
    assert system.liger_chunks(2048, 151_936, 896) == (16, 128)
    assert system.liger_chunks(16384, 151_936, 896) == (128, 128)


def test_preregistered_and_post_hoc_rows_are_counted_apart(tmp_path):
    write(tmp_path / "quantization_accuracy.csv", quantization_rows())
    made = detail.quantization(tmp_path, tmp_path)
    assert (made["QuantPreVariants"], made["QuantPostVariants"]) == ("9", "3")
    # fp8 includes zero, the other preregistered schemes lie above it; the post-hoc one too.
    assert (made["QuantPreUndetermined"], made["QuantPreShortWorse"]) == ("3", "6")
    assert (made["QuantPostUndetermined"], made["QuantPostShortWorse"]) == ("0", "3")
    assert made["QuantPreLongWorse"] == made["QuantPostLongWorse"] == "0"
    assert (made["QuantLongFloorLow"], made["QuantLongFloorHigh"]) == ("2.0", "10.0")
    note = detail.quantization_note(tmp_path)
    assert (
        "Preregistered rows (9): interval below zero in 0, includes zero in 3, above zero" in note
    )
    assert "Rows marked post-hoc (3): interval below zero in 0, includes zero in 0" in note


def test_repeat_pair_estimates_are_reported_before_clipping(tmp_path):
    summary = [
        {"model_id": m, "benchmark": "math500", "eval_seed": "0", "accuracy": a}
        for m, a in (
            ("full-d1-t1", 0.1475),
            ("full-d1-t1-repeat", 0.136),
            ("lora-d1-t1", 0.1385),
            ("lora-d1-t1-repeat", 0.1445),
        )
    ]
    write(tmp_path / "summary.csv", summary)
    write(
        tmp_path / "noise.csv",
        [{"method": m, "used_sd": 0.0115} for m in ("full", "lora")],
    )
    found = detail.nondeterminism(tmp_path)
    assert found["full"][0] == pytest.approx(1.15)
    assert found["full"][1] == pytest.approx(1.15**2 / 2 - 1.15**2)
    assert found["full"][1] < 0 and found["lora"][1] < 0
    made = detail.repeats(tmp_path)
    assert made["NondetDiffLora"] == "0.6" and made["NondetRawFull"].startswith("-")
    assert "clipped" in detail.variance_note(tmp_path)


def test_relative_loss_table_and_nll_slopes(tmp_path):
    rows = []
    for model, short, long in (("base-0.5b", -0.4, -0.5), ("lora-d1-t1", -0.6, -0.5)):
        for scheme in ("awq", "fp8kv"):
            for name, change in (("short", short), ("middle", -0.3), ("long", long)):
                rows.append(
                    {
                        "model_id": model,
                        "scheme": scheme,
                        "tercile": name,
                        "questions": 166,
                        "bf16": 0.5,
                        "quantized": 0.3,
                        "relative_change": change,
                        "relative_low": change - 0.1,
                        "relative_high": change + 0.1,
                    }
                )
    write(tmp_path / "quantization_terciles.csv", rows)
    made = detail.quantization(tmp_path, tmp_path)
    assert made["QuantRelBaseAwqShort"] == "-40" and made["QuantRelLoraKvLong"] == "-50"
    table = detail.terciles_table(tmp_path)
    assert "-40 [-50, -30]" in table and table.count(" \\\\\n") == 1 + 4
    nll = []
    for model, gap in (("base-0.5b", 0.01), ("lora-d1-t1", 0.0)):
        for position in range(0, 4096, 1024):
            nll.append(
                {
                    "model_id": f"{model}.bf16",
                    "position_from": position,
                    "mean_nll": 1.0,
                }
            )
            nll.append(
                {
                    "model_id": f"{model}.awq",
                    "position_from": position,
                    "mean_nll": 1.1 + gap * position / 1024,
                }
            )
    write(tmp_path / "quantization_nll.csv", nll)
    made = detail.nll_differences(tmp_path)
    assert made["NllSlopeAwqBase"] == "+0.0100" and made["NllSlopeAwqLora"] == "+0.0000"
    assert (made["NllAwqBaseFirst"], made["NllAwqBaseLast"]) == ("0.100", "0.130")


def test_outcomes_and_budgets_come_from_the_analysis_tables(tmp_path):
    outcomes = [
        {"group": g, "category": "finished_wrong", "share": s}
        for g, s in (("base", 0.6), ("full", 0.5), ("lora", 0.4))
    ]
    write(tmp_path / "outcomes.csv", outcomes)
    budget = [
        {"group": g, "budget": b, "accuracy": a}
        for g, values in (("base", (0.3, 0.3)), ("full", (0.12, 0.13)), ("lora", (0.12, 0.125)))
        for b, a in zip((8192, 16384), values, strict=True)
    ]
    write(tmp_path / "budget.csv", budget)
    write(
        tmp_path / "values.csv",
        [{"name": "truncation_share_lora", "value": 2.04}, {"name": "x", "value": 1}],
    )
    made = detail.outcomes(tmp_path)
    assert made["FinishedWrongChangeLora"] == "-20.0" and made["BudgetGainFull"] == "1.0"
    assert made["BudgetBaseAtEight"] == made["BudgetBaseAtSixteen"] == "30.0"
    assert made["TruncationShareLora"] == "2.04"


def test_reference_values_are_in_the_records():
    verification = (REPO / "docs/verification.md").read_text(encoding="utf-8")
    prereg = (REPO / "docs/prereg.md").read_text(encoding="utf-8")
    assert f"{REPORTED_MATH['0.5b']}" in verification and f"{REPORTED_MATH['1.5b']}" in verification
    band = f"between {SANITY_BAND[0]:.0f} and {SANITY_BAND[1]:.0f} points"
    assert band in prereg


def test_versions_are_read_from_the_pinned_requirements():
    made = detail.versions(REPO)
    assert made["VllmVersion"] == "0.11.0" and made["LigerVersion"] == "0.6.2"


def test_contamination_macros_use_the_code_constants(tmp_path):
    made = detail.contamination(REPO / "results")
    assert made["NgramSize"] == "5" and made["RatioThreshold"] == "90"
    assert all(made[f"Contam{r}"].isdigit() for r in ("Exact", "Ngram", "Ratio"))


def test_the_price_note_names_the_ledger_price(tmp_path):
    write(tmp_path / "cost_ledger.csv", [{"pod_id": "a", "price_per_hour": "0.89"}])
    note = system.price_note(tmp_path, [{"pod_id": "a"}, {"pod_id": "a"}])
    assert r"\$0.89 per hour" in note and "cost" in note
    assert system.price_note(tmp_path, [{"pod_id": "unknown"}]) == ""


def test_the_main_quantization_table_leaves_pod_ids_to_the_appendix():
    main, main_note = system.system_table(REPO / "results/system/quantization.csv", "quantization")
    serving, serving_note = system.system_table(
        REPO / "results/system/quantization.csv", "quantization_serving"
    )
    assert "Pods:" in main_note and "tab:system_quantization_serving" in main_note
    assert r"\$" in main_note
    assert "(base-0.5b" in serving_note and main


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def tags_available() -> bool:
    try:
        return "prereg-v1.3" in git("tag").split()
    except (OSError, subprocess.CalledProcessError):
        return False


@pytest.mark.skipif(not tags_available(), reason="needs the git tags")
def test_the_amendments_listed_in_the_appendix_match_the_git_tags():
    text = (REPO / "docs/deviations.md").read_text(encoding="utf-8")
    for tag in ("prereg-v1.1", "prereg-v1.2", "prereg-v1.3"):
        commit = git("rev-list", "-n", "1", tag)
        row = next(line for line in text.splitlines() if f"`{tag}`" in line and "`" in line[20:])
        assert any(
            f"`{short}`" in row for short in (commit[:7], git("rev-parse", "--short", commit))
        ), tag
        stamp = git("log", "-1", "--format=%ad", "--date=format:%Y-%m-%d %H:%M", tag + "^{commit}")
        assert stamp in text, (tag, stamp)


def test_markdown_tables_take_columns_spacing_and_notes(tmp_path):
    from scripts.report import tex

    source = tmp_path / "deviations.md"
    source.write_text(
        "## Heading\n\n<!-- tex: columns=l X p{2cm}; spaced -->\n"
        "| A | B | C |\n| --- | --- | --- |\n| 1 | long | Yes |\n| 2 | longer | No |\n\n"
        "> Note on `x`: text.\n\n| D | E |\n| --- | --- |\n| 3 | 4 |\n",
        encoding="utf-8",
    )
    made = tex.markdown_tables(source)
    first, second = made.split(r"\begin{tabularx}")[1:3]
    assert r"{l>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{2cm}}" in first
    assert r"\addlinespace" in first and first.count(r"\addlinespace") == 1
    assert r"\footnotesize\noindent Note on \texttt{x}: text." in made
    assert r"\addlinespace" not in second  # the options belong to the first table only


def test_rounded_repeat_difference_and_the_report_comparison(tmp_path):
    rows = [
        {"model_id": m, "benchmark": "math500", "eval_seed": "0", "accuracy": a}
        for m, a in (
            ("lora-d1-t1", "0.1385"),
            ("lora-d1-t1-repeat", "0.1445"),
            ("base-1.5b", "0.552"),
        )
    ]
    write(tmp_path / "summary.csv", rows)
    # Table 2 prints 13.9 and 14.4, so the difference there is 0.5; unrounded it is 0.6.
    assert detail.displayed_difference(tmp_path, "lora") == "0.5"
    assert detail.reference(tmp_path)["ReportLargeRelation"] == "the same as"


def test_the_arxiv_version_comes_from_the_verification_log():
    made = detail.luo_version(REPO)
    assert made["LuoVersion"].startswith("v") and made["LuoDate"].split()[-1].isdigit()
    assert detail.luo_version(REPO / "no-such-folder") == {}


def test_minus_signs_in_text_cannot_end_a_line():
    from scripts.report import tex

    assert tex.tied_minus("[-18.4, -16.6] points") == "[$-$18.4, $-$16.6] points"
    assert tex.tied_minus("full-d1-t1 on 2026-12-07 and $10^{-5}$") == (
        "full-d1-t1 on 2026-12-07 and $10^{-5}$"
    )
    assert tex.tied_minus(r"\ensuremath{5\times 10^{-5}}") == r"\ensuremath{5\times 10^{-5}}"
    assert tex.tied_minus("Long $-$ short") == "Long $-$ short"


def test_finished_macros_read_the_group_rows(tmp_path):
    rows = [
        {
            "group": "base",
            "run_id": "base-0.5b",
            "finished_share": "0.95",
            "finished_accuracy": "0.32",
        },
        {
            "group": "full",
            "run_id": "mean",
            "finished_share": "0.7",
            "finished_accuracy": "0.2",
            "questions_paired": "481.5",
            "difference": "-0.15",
            "difference_low": "-0.17",
            "difference_high": "-0.12",
        },
    ]
    for r in rows:
        for key in ("questions_paired", "difference", "difference_low", "difference_high"):
            r.setdefault(key, "")
    write(tmp_path / "finished.csv", rows)
    made = detail.finished_accuracy(tmp_path)
    assert made["FinAccBase"] == "32.0" and made["FinShareFull"] == "70.0"
    assert made["FinDiffFull"] == "-15.0" and made["FinQuestionsFull"] == "482"


def test_noise_source_macros(tmp_path):
    write(
        tmp_path / "noise_models.csv",
        [
            {
                "model_id": "base-0.5b",
                "evaluations": "4",
                "pods": "2",
                "df": "3",
                "measured_sd": "0.016",
            },
            {
                "model_id": "full-d1-t1",
                "evaluations": "4",
                "pods": "2",
                "df": "3",
                "measured_sd": "0.003",
            },
        ],
    )
    sensitivity = [
        {
            "source": s,
            "method": m,
            "noise_df": "6" if s == "pooled" else "",
            "ratio": "1.286",
            "ratio_low": "0.8",
            "ratio_high": "3.15",
            "least_detectable_ratio": "2.4469",
        }
        for s in ("pooled", "trained")
        for m in ("full", "lora")
    ]
    write(tmp_path / "noise_sensitivity.csv", sensitivity)
    made = detail.noise_sources(tmp_path)
    assert made["NoiseBaseSd"] == "1.6" and made["NoiseTrainedSd"] == "0.3"
    assert made["NoisePooledDf"] == "6" and made["NoiseLeastPooled"] == "2.4"
    assert made["NoiseTrainedRatioFull"] == "1.29" and made["NoiseTrainedRatioLoraHigh"] == "3.15"


def test_adapter_exclusion_names_what_the_interval_excludes(tmp_path):
    def note(low: float, high: float) -> str:
        rows = [
            {"name": "lora_minus_full_low", "value": str(low)},
            {"name": "lora_minus_full_high", "value": str(high)},
        ]
        write(tmp_path / "values.csv", rows)
        return detail.adapter_exclusion(tmp_path)["AdapterExclusion"]

    both = note(-0.017, 0.005)
    assert "advantage of LoRA of that size is excluded" in both and "disadvantage" in both
    wide = note(-0.05, 0.03)
    assert "does not exclude an advantage" in wide and "disadvantage" not in wide


def test_tables_of_intervals_say_they_are_not_corrected(tmp_path):
    assert "not corrected for multiple comparisons" in detail.quantization_note(tmp_path)
    assert "not corrected for multiple comparisons" in detail.terciles_note(tmp_path)


def test_relative_loss_macros(tmp_path):
    rows = [
        {
            "comparison": "0.5B LoRA subset 1 seed 1",
            "relative_change": "-0.55",
            "relative_low": "-0.61",
            "relative_high": "-0.49",
        },
        {
            "comparison": "0.5B LoRA six runs",
            "relative_change": "-0.57",
            "relative_low": "-0.61",
            "relative_high": "-0.52",
        },
        {
            "comparison": "1.5B LoRA subset 1 seed 1",
            "relative_change": "-0.23",
            "relative_low": "-0.27",
            "relative_high": "-0.18",
        },
        {
            "comparison": "1.5B minus 0.5B, LoRA subset 1 seed 1",
            "relative_change": "0.32",
            "relative_low": "0.25",
            "relative_high": "0.39",
        },
    ]
    write(tmp_path / "relative_loss.csv", rows)
    made = detail.relative_loss(tmp_path)
    assert made["RelLossSmall"] == "-55.0" and made["RelLossLargeLow"] == "-27.0"
    assert made["RelLossGap"] == "+32.0"


def test_liger_versus_naive_reads_speed_and_memory_from_the_rows():
    def rows(liger_seconds: dict[int, float]) -> list[dict[str, str]]:
        return [
            {
                "method": method,
                "length": str(length),
                "head_gradient": head,
                "median_seconds": str(liger_seconds[length] if method == "liger" else 1.0),
                "extra_memory_gib": "1" if method == "liger" else "2",
            }
            for method in ("naive", "liger")
            for length in (1000, 2000)
            for head in ("True", "False")
        ]

    text = system.liger_versus_naive(rows({1000: 2.0, 2000: 0.5}))
    assert "is never faster" not in text.split("; ")[1]
    assert "faster than the naive loss only at 2,000 tokens" in text
    assert text.count("less extra memory at every length") == 2


def test_luo_comparison_quotes_written_numbers_and_means_three_benchmarks(tmp_path):
    rows = [
        {"model_id": m, "eval_seed": "0", "benchmark": b, "accuracy": a}
        for m, values in (
            ("base-0.5b", (0.3, 0.1, 0.02)),
            ("full-d1-t1", (0.15, 0.06, 0.0)),
            ("full-d1-t1-repeat", (0.9, 0.9, 0.9)),
        )
        for b, a in zip(("math500", "amc23", "aime24"), map(str, values), strict=True)
    ]
    write(tmp_path / "summary.csv", rows)
    made = detail.luo_comparison(tmp_path)
    assert made["LuoBaseMean"] == "14" and made["LuoMeanAtFull"] == "11"
    assert made["LuoEpochs"] == "4" and made["LuoRate"] == "\\ensuremath{5\\times 10^{-5}}"
    assert made["ThreeBase"] == "14.0" and made["ThreeFull"] == "7.0"
    assert made["MathMeanFull"] == "15.0"
    assert made["LuoRelMathFull"] == "50" and made["LuoRelThreeFull"] == "50"
    assert made["LuoRelAtFull"] == "21" and "LuoRelMathLora" not in made
    assert made["LuoUpTo"] == "75" and made["LuoGemmaLeft"] == "25"
