"""The short chain-of-thought control and the 32k continuation (post-hoc jobs)."""

from eval.extend import TOTAL_LIMIT, needs_continuation, room
from scripts.make_jobs import extension_job, longmatch_job, short_job
from scripts.pod.supervisor import fill
from src.common.config import load_config
from src.data.short import check_answers, problem_key
from src.train.config import TrainConfig


def row(finish: str, tokens: list[int]) -> dict:
    return {"finish_reason": finish, "token_ids": tokens}


def test_only_unfinished_responses_without_a_loop_are_continued():
    varied = list(range(2000))
    assert needs_continuation(row("length", varied))
    assert not needs_continuation(row("stop", varied))
    assert not needs_continuation(row("length", [1, 2, 3, 4, 5, 6, 7, 8] * 200))


def test_room_counts_the_prompt_and_the_stored_response():
    assert room(100, row("length", [0] * 16384)) == TOTAL_LIMIT - 100 - 16384
    assert room(100, row("length", [0] * 16384), total=16484) == 0


def test_short_jobs_match_the_long_runs_except_for_the_data():
    for method, learning_rate in (("full", 5e-5), ("lora", 2e-4)):
        job = short_job(method, "G", 1.0)
        stages = {s.name: s.command for s in job.stages}
        for seed in (1, 2):
            command = fill(stages[f"train-t{seed}"], {"volume": "/v", "out": "/o"})
            overrides = command[command.index("--set") + 1 :]
            config = load_config(command[command.index("--config") + 1], TrainConfig, overrides)
            assert config.run_id == f"{method}-short-d1-t{seed}"
            assert (config.method, config.seed, config.epochs) == (method, seed, 4)
            assert config.train_data == "/v/data/short_subset1.parquet"
            assert config.validation_data == "/v/data/short_validation.parquet"
            assert config.optim.learning_rate == learning_rate
            export = stages[f"export-t{seed}"]
            evaluation = stages[f"eval-t{seed}"]
            assert evaluation[evaluation.index("--model") + 1] == export[-1]


def test_extension_job_reads_each_run_and_writes_under_the_job_folder():
    job = extension_job("x", ["base-0.5b", "lora-d1-t1", "full-d1-t1"], "G", 1.0)
    stages = {s.name: s.command for s in job.stages}
    assert "export-lora-d1-t1" in stages and "export-full-d1-t1" not in stages
    assert stages["extend-base-0.5b"][stages["extend-base-0.5b"].index("--source") + 1].startswith(
        "{volume}/inputs/base-eval/generations/base-0.5b/"
    )
    for name, command in stages.items():
        if name.startswith("extend-"):
            assert command[command.index("--out") + 1] == "{out}/extend"


def test_answer_check_keeps_only_boxed_solutions_that_agree_with_the_answer():
    rows = [
        {"solution": r"so \boxed{4}", "answer": "4"},
        {"solution": "so 4", "answer": "4"},
        {"solution": r"so \boxed{5}", "answer": "4"},
        {"solution": r"so \boxed{4}", "answer": ""},
    ]
    assert check_answers(rows, workers=1) == ["ok", "no_boxed", "mismatch", "no_answer"]


def test_problem_key_ignores_spacing():
    assert problem_key("Find  x.\n") == problem_key("Find x.")


def test_longmatch_job_is_full_d1_t1_on_the_matched_long_traces():
    job = longmatch_job("G", 1.0)
    command = fill({s.name: s.command for s in job.stages}["train"], {"volume": "/v", "out": "/o"})
    overrides = command[command.index("--set") + 1 :]
    config = load_config(command[command.index("--config") + 1], TrainConfig, overrides)
    assert config.run_id == "full-longmatch-d1-t1"
    assert (config.method, config.seed, config.epochs) == ("full", 1, 4)
    assert config.train_data == "/v/data/longmatch_subset1.parquet"
    assert config.validation_data == "/v/data/validation.parquet"
    assert config.optim.learning_rate == 5e-5
