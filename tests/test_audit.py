"""The independent audit of the paper's numbers: its own helpers, and the rules table."""

import numpy as np

from scripts import audit_numbers as audit
from scripts.report import tex


def test_the_audit_reads_numbers_out_of_table_cells():
    assert audit.number("-16.9 [-17.7, -16.0]") == -16.9
    assert audit.numbers("+7,513 [+7,119, +7,910]") == [7513.0, 7119.0, 7910.0]
    assert audit.number(r"\ensuremath{5\times 10^{-5}}") == 5.0


def test_the_audit_detects_a_repeated_block_in_the_last_tokens():
    block = list(range(100, 112))
    assert audit.has_loop(list(range(300)) + block * 4)
    assert not audit.has_loop(list(range(300)) + block * 3)
    assert not audit.has_loop(list(np.random.default_rng(0).integers(0, 50_000, 2000)))


def test_the_audit_reversal_rate_and_interval_match_their_definitions():
    assert audit.reversal([3.0, 1.0, 4.0], [2.0, 2.0, 2.0], matched=True) == 1 / 3
    assert audit.reversal([3.0, 4.0], [1.0, 2.0], matched=False) == 0.0
    mean, low, high = audit.t_interval([1.0, 2.0, 3.0])
    assert (mean, round(low, 3), round(high, 3)) == (2.0, -0.484, 4.484)


def test_the_rules_table_quotes_the_preregistration_and_uses_verdict_macros(tmp_path):
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        "## 8. Questions\n\n"
        "**RQ1. Is it below base?** A run counts if (a) it is below 0.\n"
        "Supported: at least 5 of 6 runs count.\n\n"
        '**RQ6 (exploratory). Smaller?** Appears if "below" 0 and `x` <= 2.\n\n'
        "## 9. Priority\n",
        encoding="utf-8",
    )
    # Only RQ1 and RQ6 are present, which is enough to see the layout.
    made = tex.rules_table(prereg)
    assert r"RQ1 &" in made and r"\VerdictOne{}" in made and r"\VerdictSix{}" in made
    assert "at least 5 of 6 runs count" in made
    assert r"\texttt{x}" in made and r"$\leq$" in made
    assert "\N{LEFT DOUBLE QUOTATION MARK}below\N{RIGHT DOUBLE QUOTATION MARK}" in made


def test_reversal_macros_are_ranges_over_the_subset_comparisons(tmp_path):
    (tmp_path / "reversal.csv").write_text(
        "comparison,rate\nlora_vs_full_matched,0.5\nfull_vs_base,0.0\nlora_vs_base,0.0\n"
        "full_subset1_vs_subset2,0.25\nfull_subset2_vs_subset3,0.0\n"
        "lora_subset1_vs_subset2,0.25\nlora_subset1_vs_subset3,0.5\n",
        encoding="utf-8",
    )
    made = tex.reversal_macros(tmp_path)
    assert made["ReversalLoraFull"] == "0.50"
    assert (made["ReversalSubsetsLow"], made["ReversalSubsetsHigh"]) == ("0.00", "0.50")
    assert (made["ReversalFullSubsetsLow"], made["ReversalFullSubsetsHigh"]) == ("0.00", "0.25")
    assert (made["ReversalLoraSubsetsLow"], made["ReversalLoraSubsetsHigh"]) == ("0.25", "0.50")
    assert tex.reversal_macros(tmp_path / "missing") == {}


def test_validation_macros_find_the_largest_rise_and_the_epoch_after_it(tmp_path):
    rows = ["run_id,step,loss"]
    for method, drop, rise in (("full", 0.0, 0.06), ("lora", 0.0, 0.016)):
        for run in (f"{method}-d1-t1", f"{method}-d2-t1", f"{method}-d1-t1-repeat"):
            for step, loss in ((1000, 0.7), (2000, 0.63), (3000, 0.62 + drop), (4000, 0.62 + rise)):
                rows.append(f"{run},{step},{loss}")
    rows.append("lora-1.5b-d1-t1,4000,0.1")
    (tmp_path / "validation.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    made = tex.validation_macros(tmp_path, epochs=4)
    assert (made["ValidationRiseStep"], made["ValidationRiseEpoch"]) == ("3,000", "4")
    assert (made["ValidationFullBefore"], made["ValidationFullEnd"]) == ("0.620", "0.680")
    assert (made["ValidationLoraBefore"], made["ValidationLoraEnd"]) == ("0.620", "0.636")
    assert tex.validation_macros(tmp_path / "missing", epochs=4) == {}


def test_the_audit_skips_the_raw_data_that_is_not_in_the_repository(tmp_path, capsys):
    audit.SKIPPED.clear()
    audit.audit_control(None, tmp_path, {})
    assert audit.audit_extension(tmp_path, {}) == {}
    audit.audit_hand_check(tmp_path, {}, {})
    assert audit.SKIPPED == [
        "short-solution control",
        "32k continuation",
        "hand check of the 32k grading",
    ]
    assert "raw data not in repo" in capsys.readouterr().out
    audit.SKIPPED.clear()


def test_the_audit_skips_the_source_shares_without_the_training_sets(tmp_path, capsys):
    audit.SKIPPED.clear()
    audit.audit_source_shares(tmp_path, {})
    assert audit.SKIPPED == ["source shares of the short set"]
    assert "training data not in repo" in capsys.readouterr().out
    audit.SKIPPED.clear()


def test_the_audit_says_when_the_generations_are_missing(tmp_path, capsys):
    assert audit.main(["--repo", str(tmp_path)]) == 2
    assert "raw data not in repo" in capsys.readouterr().out


def test_several_different_boxed_values_are_counted_in_the_final_part_only():
    from scripts.report import boxed

    text = r"think \boxed{1} \boxed{2} </think> so \boxed{ 3 } and \boxed{3}"
    assert not boxed.is_multi(text)
    assert boxed.is_multi(r"</think> \boxed{\frac{1}{2}} then \boxed{1/2}")
    assert not boxed.is_multi(r"no tag \boxed{4}")
    assert audit.boxed_values(r"\boxed{a{b}c} \boxed{ d e }") == ["a{b}c", "de"]
    assert audit.boxed_values(text) == boxed.boxed_values(text)
