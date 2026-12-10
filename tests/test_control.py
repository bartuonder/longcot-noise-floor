from pathlib import Path

from scripts.report import control
from scripts.tables import write_csv


def run_folder(folder: Path, losses: list[float], validation: dict[int, float]) -> Path:
    folder.mkdir(parents=True)
    write_csv(folder / "metrics.csv", [{"step": i, "loss": v} for i, v in enumerate(losses)])
    write_csv(folder / "validation.csv", [{"step": k, "loss": v} for k, v in validation.items()])
    return folder


def test_curve_reads_the_end_of_training_and_the_validation_minimum(tmp_path):
    losses = [1.0] * 50 + [0.2] * 100
    folder = run_folder(tmp_path / "r", losses, {250: 0.7, 500: 0.6, 750: 0.9})
    found = control.curve(folder)
    assert abs(found.pop("train_end") - 0.2) < 1e-12
    assert found == {"val_min": 0.6, "val_min_step": 500.0, "val_end": 0.9}


def test_mean_curve_averages_runs(tmp_path):
    folders = [
        run_folder(tmp_path / "a", [0.1] * 100, {250: 0.5, 500: 0.8}),
        run_folder(tmp_path / "b", [0.3] * 100, {250: 0.7, 500: 1.0}),
    ]
    found = control.mean_curve(folders)
    assert abs(found["train_end"] - 0.2) < 1e-12
    assert abs(found["val_end"] - 0.9) < 1e-12


def test_source_shares_count_kept_and_added_problems():
    manifest = {
        "comparison": {
            "subset1": {"examples": 10, "sources": {"cn_k12": 6, "olympiads": 4}},
            "kept_from_subset1": {"examples": 6, "sources": {"cn_k12": 6}},
            "added": {"examples": 4, "sources": {"cn_k12": 3, "aops_forum": 1}},
        }
    }
    found = control.source_shares(manifest)
    assert found == {"share_cnk12_short": 0.9, "share_cnk12_d1": 0.6}


def test_control_macros_format_the_numbers_and_mark_what_is_missing(tmp_path):
    rows = {
        "decision": "general_sft",
        "mix_influential": "1",
        "base_diff": "-0.236125",
        "base_diff_low": "-0.269",
        "base_diff_high": "-0.2028",
        "train_end_short": "0.0825",
        "val_min_step_short": "2000.0",
    }
    write_csv(tmp_path / "control_values.csv", [{"name": k, "value": v} for k, v in rows.items()])
    found = control.control_macros(tmp_path)
    assert found["CtlBaseDiff"] == "-23.6"
    assert found["CtlBaseDiffLow"] == "-26.9"
    assert found["CtlTrainShort"] == "0.08"
    assert found["CtlValMinStepShort"] == "2,000"
    assert found["CtlDecision"] == r"general\_sft"
    assert found["CtlDecisionText"] == "supervised fine-tuning itself"
    assert found["CtlMixVerdict"] == "influential"
    assert found["CtlLongDiff"] == control.MISSING


def test_without_files_every_macro_is_missing(tmp_path):
    found = control.macros(tmp_path)
    assert set(found) == set(control.NAMES)
    assert found["CtlBaseDiff"] == control.MISSING
    assert found["ExtFullDiff"] == control.MISSING
    assert found["ExtRunsExpected"] == "13"


def test_extension_macros_follow_the_runs_that_are_present(tmp_path):
    def row(run_id, before, after, continued, finished, looping, unfinished):
        return {
            "run_id": run_id,
            "accuracy_16k": before,
            "accuracy_32k": after,
            "continued": continued,
            "continued_finished": finished,
            "continued_looping": looping,
            "continued_unfinished": unfinished,
        }

    write_csv(
        tmp_path / "extension.csv",
        [
            row("base-0.5b", 0.3, 0.3, 38, 1, 1, 36),
            row("full-d1-t1", 0.1475, 0.1505, 387, 158, 67, 162),
            row("full-d1-t2", 0.135, 0.1365, 422, 134, 79, 209),
        ],
    )
    found = control.extension_macros(tmp_path)
    assert found["ExtRunsDone"] == "3"
    assert found["ExtFullRuns"] == "2"
    assert found["ExtFullDiff"] == "+0.23"
    assert found["ExtFullDiffMin"] == "+0.15"
    assert found["ExtFullDiffMax"] == "+0.30"
    assert found["ExtFullContinued"] == "809"
    assert found["ExtFullFinished"] == "292"
    assert found["ExtLoraRuns"] == control.MISSING
    assert found["ExtAllContinued"] == control.MISSING  # the file has no counts of correct answers

    write_csv(
        tmp_path / "extension.csv",
        [
            row("full-d1-t1", 0.1475, 0.1505, 387, 158, 67, 162)
            | {"continued_correct": 5, "continued_gained": 6, "continued_lost": 1},
            row("lora-d1-t1", 0.13, 0.13, 300, 40, 90, 170)
            | {"continued_correct": 2, "continued_gained": 2, "continued_lost": 0},
        ],
    )
    found = control.extension_macros(tmp_path)
    assert found["ExtAllContinued"] == "687" and found["ExtAllFinished"] == "198"
    assert found["ExtAllCorrect"] == "7" and found["ExtAllGained"] == "8"
    assert found["ExtAllLost"] == "1"


def test_arms_table_has_one_row_per_arm(tmp_path):
    write_csv(
        tmp_path / "control_arms.csv",
        [
            {
                "arm": "short",
                "label": "Full, short solutions",
                "runs": 2,
                "accuracy": 0.0805,
                "finished_accuracy": 0.0822,
                "cut_off_share": 0.0205,
                "mean_tokens": 818.6,
            }
        ],
    )
    text = control.arms_table(tmp_path)
    assert "Full, short solutions & 2 & 8.1 & 8.2 & 2.1 & 819" in text
    assert text.count(r"\\") == 2  # header and one row


def test_audit_macros_count_the_hand_check(tmp_path):
    def row(group, graded, extracted, in_continuation, equals, consistent, flips="yes"):
        return {
            "set": group,
            "graded": graded,
            "extracted": extracted,
            "answer_in_continuation": in_continuation,
            "answer_equals_gold": equals,
            "derivation_consistent": consistent,
            "swap_flips_grade": flips,
        }

    write_csv(
        tmp_path / "audit_continuation.csv",
        [
            row("correct", "correct", "3", "yes", "yes", "yes"),
            row("correct", "correct", "2", "yes", "no", "no"),
            row("finished", "wrong", "5", "yes", "no", "no"),
            row("finished", "no_answer", "", "none", "none", "na", "no"),
        ],
    )
    found = control.audit_macros(tmp_path)
    assert found["AuditCorrectN"] == "2" and found["AuditCorrectMatch"] == "1"
    assert found["AuditCorrectConsistent"] == "1" and found["AuditCorrectFalsePositive"] == "1"
    assert found["AuditFinishedN"] == "2" and found["AuditFromContinuation"] == "1"
    assert found["AuditNoAnswer"] == "1" and found["AuditWrongConfirmed"] == "2"
    assert found["AuditSwapN"] == "4" and found["AuditSwapFlipped"] == "3"
    assert control.audit_macros(tmp_path / "none")["AuditSwapN"] == control.MISSING


def test_the_limit_of_the_continuation_is_the_one_that_was_run():
    from eval import extend

    assert control.EXTENSION_LIMIT == extend.TOTAL_LIMIT
    assert control.extension_macros(Path("none"))["ExtLimit"] == "32,768"


def test_extension_table_has_one_row_per_run(tmp_path):
    write_csv(
        tmp_path / "extension.csv",
        [
            {
                "run_id": "full-d1-t1",
                "continued": 387,
                "continued_finished": 158,
                "continued_looping": 67,
                "continued_unfinished": 162,
                "accuracy_16k": 0.1475,
                "accuracy_32k": 0.1505,
            }
        ],
    )
    body = control.extension_table(tmp_path)
    assert "full-d1-t1 & 387 & 158 & 67 & 162 & 14.8 & 15.0 & +0.30 \\\\" in body
    assert control.extension_table(tmp_path / "none").count("\\\\") == 1


def test_the_report_says_which_steps_it_skipped_without_the_raw_outputs(tmp_path, capsys):
    from scripts.report import control

    control.main(
        ["--runs", str(tmp_path), "--extra", str(tmp_path / "extra"), "--analysis", str(tmp_path)]
    )
    out = capsys.readouterr().out
    assert control.NOTE_CONTROL in out and control.NOTE_EXTENSION in out


def test_the_boxed_macros_count_correct_responses_with_several_values(tmp_path):
    from scripts.tables import write_csv

    write_csv(
        tmp_path / "boxed_ambiguity.csv",
        [
            {"run_id": "a", "correct": 600, "multi_boxed": 1},
            {"run_id": "b", "correct": 300, "multi_boxed": 5},
        ],
    )
    from scripts.report import control

    found = control.boxed_macros(tmp_path)
    assert found["AuditBoxedCorrect"] == "900" and found["AuditBoxedMulti"] == "6"
    assert found["AuditBoxedShare"] == "0.7"
    assert (found["AuditBoxedMultiLow"], found["AuditBoxedMultiHigh"]) == ("1", "5")
    assert control.boxed_macros(tmp_path / "none") == {}
