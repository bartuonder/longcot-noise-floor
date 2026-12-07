"""The generated training jobs match the preregistered run set."""

from collections import Counter

from scripts.make_jobs import run_matrix, training_jobs
from scripts.pod.supervisor import fill
from src.common.config import load_config
from src.train.config import TrainConfig


def test_run_set_is_the_preregistered_one():
    runs = run_matrix()
    assert len({r.run_id for r in runs}) == len(runs) == 15
    assert Counter((r.method, r.base) for r in runs) == {
        ("full", "base-0.5b"): 7,
        ("lora", "base-0.5b"): 7,
        ("lora", "base-1.5b"): 1,
    }
    for method in ("full", "lora"):
        cells = Counter(
            (r.subset, r.seed) for r in runs if r.method == method and r.base == "base-0.5b"
        )
        assert cells == {(s, t): 2 if (s, t) == (1, 1) else 1 for s in (1, 2, 3) for t in (1, 2)}
    assert [r.run_id for r in runs if r.replicates] == ["full-d1-t1"]


def test_every_job_trains_with_a_valid_config_and_evaluates_what_it_served():
    jobs = training_jobs("G")
    for job, run in zip(jobs, run_matrix(), strict=True):
        stages = {s.name: s.command for s in job.stages}
        train = fill(stages["train"], {"volume": "/v", "out": "/o"})
        overrides = train[train.index("--set") + 1 :]
        config = load_config(train[train.index("--config") + 1], TrainConfig, overrides)
        assert (config.run_id, config.method, config.seed) == (run.run_id, run.method, run.seed)
        assert config.train_data == f"/v/data/subset{run.subset}.parquet"
        assert config.optim.learning_rate == (5e-5 if run.method == "full" else 2e-4)
        assert config.stop_after_steps is None and config.epochs == 4
        served = stages["export"][-1]
        assert stages["eval"][stages["eval"].index("--model") + 1] == served
        assert served.startswith("{out}/") == (run.method == "full")
        assert job.stages[-1].name == "checksums" and job.after_upload == "delete"
    assert [j.run_id for j in jobs if any(s.name == "gpu-tests" for s in j.stages)] == [
        "lora-d1-t1"
    ]
