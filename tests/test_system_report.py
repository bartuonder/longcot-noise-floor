"""Readable tables, table notes and result macros of the system measurements."""

import re
from pathlib import Path

import pytest

from scripts.report import system, tex
from scripts.tables import read_csv

REPO = Path(__file__).resolve().parents[1]
SYSTEM = REPO / "results" / "system"


def test_wide_markdown_tables_wrap_inside_the_text_width():
    header = ["Date", "Change", "Reason"]
    rows = [["2026-12-07", "a long sentence " * 8, "another long sentence " * 8]]
    made = tex.wrapped_table(header, rows)
    assert r"\begin{tabularx}{\linewidth}{l>{\raggedright\arraybackslash}X" in made
    assert "p{" not in made
    only_short = tex.wrapped_table(["A", "B"], [["x", "y"]])
    assert only_short.count("X") == 1  # the last column wraps when all are short


def test_negative_numbers_get_a_real_minus_sign_but_names_keep_their_hyphen():
    body = r"base-0.5b & -15.9 & [-18.3, +0.9] & \$0.89 & 2026-12-07 & $x^{-1}$ & -2 \\"
    made = tex.tied_minus(body)
    assert made.count("$-$") == 3 and "base-0.5b" in made and "2026-12-07" in made
    assert r"\$0.89" in made and "$x^{-1}$" in made
    assert r"$-$15.9" in made and r"[$-$18.3" in made and r"& $-$2" in made


def test_a_breaking_table_can_continue_on_the_next_page():
    made = tex.wrapped_table(["Date", "Change"], [["2026-12-07", "text"]], breaking=True)
    assert r"\begin{xltabular}{\linewidth}" in made and r"\end{xltabular}" in made
    assert made.index(r"\midrule") < made.index(r"\endhead") < made.index("2026-12-07")
    assert "tabularx}" not in made.replace("xltabular}", "")


def test_a_breaking_table_does_not_take_a_table_number():
    made = tex.wrapped_table(["Date", "Change"], [["2026-12-07", "text"]], breaking=True)
    saved = made.index(r"\edef\tablenumberbefore{\arabic{table}}")
    restored = made.index(r"\setcounter{table}{\tablenumberbefore}")
    assert saved < made.index(r"\begin{xltabular}") < made.index(r"\end{xltabular}") < restored
    plain = tex.wrapped_table(["Date", "Change"], [["2026-12-07", "text"]])
    assert "tablenumberbefore" not in plain


def test_system_table_has_units_in_headers_and_the_pod_in_the_note():
    body, note = system.system_table(SYSTEM / "quantization.csv", "quantization")
    assert r"\makecell[r]{Accuracy \\ (\%)}" in body and "tokens/s" in body
    assert "Weights" not in body and "KV pool" not in body  # these are in the serving table
    assert "pod_id" not in body and "gpu" not in body.lower().split("\\midrule")[0]
    rows = read_csv(SYSTEM / "quantization.csv")
    # The pods are named in the note of the serving table, the price in this one.
    assert all(pod not in note for pod in {r["pod_id"] for r in rows})
    assert r"\$0.89 per hour" in note and "tab:system_quantization_serving" in note
    assert note.endswith("use 8 samples per question, while the main results are avg@4.")
    _, serving_note = system.system_table(SYSTEM / "quantization.csv", "quantization_serving")
    assert all(pod in serving_note for pod in {r["pod_id"] for r in rows})
    assert "30.3" in body and "0.303" not in body  # accuracy is shown in percent
    _, single = system.system_table(SYSTEM / "throughput.csv")
    assert single.count("Pod:") == 1 and "steps: 22" in single
    _, gpus = system.system_table(SYSTEM / "distributed.csv")
    assert r"4 $\times$ NVIDIA A40" in gpus


def test_wide_system_csv_files_are_split_into_narrow_tables():
    kernel = {
        suffix: (body, note) for suffix, body, note in system.system_tables(SYSTEM / "kernel.csv")
    }
    assert set(kernel) == {"_head", "_nohead"}
    rows = read_csv(SYSTEM / "kernel.csv")
    for suffix, flag in (("_head", "True"), ("_nohead", "False")):
        body, note = kernel[suffix]
        assert body.count(" \\\\\n") == 1 + sum(r["head_gradient"] == flag for r in rows)
        assert "trainable head: " + ("yes" if flag == "True" else "no") in note
    serving = {s: b for s, b, _ in system.system_tables(SYSTEM / "quantization.csv")}["_serving"]
    assert "Weights" in serving and "KV pool" in serving


def test_numeric_columns_are_right_aligned_and_titles_break_before_the_unit():
    body, _ = system.system_table(SYSTEM / "attention.csv")
    assert r"\begin{tabular}{lrlrrr}" in body
    assert r"\makecell[r]{Peak memory \\ (GiB)}" in body


def test_response_positions_are_titled_in_thousands_of_tokens():
    assert [tex.position_title(p) for p in (0, 1024, 7168)] == ["0", "1k", "7k"]
    assert tex.position_title(500) == "500"


def test_the_paper_logs_the_scale_of_every_table_and_warns_below_85_percent():
    source = (REPO / "paper" / "main.tex").read_text(encoding="utf-8")
    assert r"\typeout{TABLE #1 scale=\tabscale}" in source
    assert r"\ifdim\tabscale pt<0.85pt\PackageWarning" in source
    assert r"\usepackage[section]{placeins}" in source
    assert source.count("[!htbp]") == 2  # figures and tables
    assert r"\begin{table}[ht]" not in source


def test_the_summary_table_puts_both_gpu_types_side_by_side():
    made = system.distributed_summary(REPO / "results")
    assert "A40 \\\\ 2 GPUs" in made and "A100-SXM4-80GB \\\\ 4 GPUs" in made
    assert made.count(" \\\\\n") == 6  # the header and five rows


def test_system_macros_come_from_the_csv_files():
    values = system.macros(REPO / "results")
    assert values["AttnEagerLong"] == "ran out of memory"
    assert values["TputPacked"] == "10,012" and values["InfRatioTop"] == "5.8"
    assert values["ProfOpOne"] == r"\texttt{aten::mm}"
    assert not [n for n, v in values.items() if v == tex.MISSING]
    assert all(re.fullmatch(r"[A-Za-z]+", name) for name in values)
    empty = system.macros(REPO / "no-such-folder")
    assert set(empty) == set(values) and set(empty.values()) == {tex.MISSING}


def test_cost_and_quantization_macros_summarise_the_analysis_tables():
    values = tex.derived(REPO / "results" / "analysis")
    assert float(values["CostRatioLow"]) > 1
    assert float(values["CostRatioLow"]) <= float(values["CostRatioHigh"])
    from scripts.report import detail

    made = detail.quantization(REPO / "results" / "analysis", REPO / "results")
    for group in ("Pre", "Post"):
        names = ("LongWorse", "ShortWorse", "Undetermined")
        assert sum(int(made[f"Quant{group}{n}"]) for n in names) == int(
            made[f"Quant{group}Variants"]
        )
    assert (made["QuantPreVariants"], made["QuantPostVariants"]) == ("9", "3")
    assert re.fullmatch(r"[-+]\d+\.\d \[[-+]\d+\.\d, [-+]\d+\.\d\]", values["QuantBaseAwq"])


def test_every_table_and_figure_is_referred_to_before_it_appears():
    source = (REPO / "paper" / "main.tex").read_text(encoding="utf-8")
    body = source[source.index(r"\begin{document}") :]
    floats = re.findall(r"\\(tableif|figureif)\{([^}]+)\}", body)
    assert len(floats) >= 20
    for kind, name in floats:
        prefix = "tab" if kind == "tableif" else "fig"
        call = body.index(rf"\{kind}{{{name}}}")
        label = re.escape(f"{prefix}:{name}")
        refs = [m.start() for m in re.finditer(r"\\ref\{" + label + r"\}", body)]
        assert refs, f"{prefix}:{name} is never referred to"
        assert min(refs) < call, f"{prefix}:{name} is referred to only after it appears"


def test_the_readme_results_table_is_the_one_the_report_would_write(tmp_path):
    values = tex.build(REPO / "results/analysis", REPO / "results", REPO / "docs", tmp_path)
    readme = REPO / "README.md"
    text = readme.read_text(encoding="utf-8")
    block = text.split(tex.README_START)[1].split(tex.README_END)[0].strip("\n")
    assert block == tex.readme_results(values)
    assert values["DeltaFull"] in block and values["CostRatioHigh"] in block
    posthoc = text.split(tex.POSTHOC_START)[1].split(tex.POSTHOC_END)[0].strip("\n")
    assert posthoc == tex.readme_posthoc(values)
    assert values["ExtAllContinued"] in posthoc and "\\" not in posthoc
    with pytest.raises(ValueError, match="outcome"):
        tex.readme_posthoc({**values, "CtlDecision": "undecided"})
    copy = tmp_path / "README.md"
    copy.write_text(f"before\n{tex.README_START}\nold\n{tex.README_END}\nafter\n", encoding="utf-8")
    assert tex.update_readme(copy, values) is True
    assert tex.update_readme(copy, values) is False
    assert copy.read_text(encoding="utf-8").startswith("before\n")
    assert copy.read_text(encoding="utf-8").endswith(f"{tex.README_END}\nafter\n")


def test_the_total_cost_in_the_readme_is_that_of_the_ledger():
    total = sum(float(r["cost_usd"]) for r in read_csv(REPO / "results/cost_ledger.csv"))
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert f"The total cost was about ${total:.0f};" in text
