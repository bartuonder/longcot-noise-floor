"""Readable tables, table notes and result macros of the system measurements."""

import re
from pathlib import Path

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


def test_system_table_has_units_in_headers_and_the_pod_in_the_note():
    body, note = system.system_table(SYSTEM / "quantization.csv")
    assert r"Accuracy (\%)" in body and "Output (tokens/s)" in body and "Weights (GiB)" in body
    assert "pod_id" not in body and "gpu" not in body.lower().split("\\midrule")[0]
    rows = read_csv(SYSTEM / "quantization.csv")
    assert all(pod in note for pod in {r["pod_id"] for r in rows})
    assert "30.3" in body and "0.303" not in body  # accuracy is shown in percent
    _, single = system.system_table(SYSTEM / "throughput.csv")
    assert single.count("Pod:") == 1 and "steps: 22" in single
    _, gpus = system.system_table(SYSTEM / "distributed.csv")
    assert r"4 $\times$ NVIDIA A40" in gpus


def test_the_summary_table_puts_both_gpu_types_side_by_side():
    made = system.distributed_summary(REPO / "results")
    assert "A40, 2 GPUs" in made and "A100-SXM4-80GB, 4 GPUs" in made
    assert made.count(r"\\") == 6  # the header and five rows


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
    parts = [int(values[n]) for n in ("QuantLongWorse", "QuantShortWorse", "QuantUndetermined")]
    assert sum(parts) == int(values["QuantVariants"])
    assert re.fullmatch(r"[-+]\d+\.\d \[[-+]\d+\.\d, [-+]\d+\.\d\]", values["QuantBaseAwq"])
