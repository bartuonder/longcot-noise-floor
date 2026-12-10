"""The upload of the raw outputs of the post-hoc analyses: what is selected, and when it stops."""

import json
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import HfHubHTTPError

from scripts import upload_extras as up


def write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def results(tmp_path):
    root = tmp_path / "results"
    write(root / "system/kernel.csv", "a,b\n")
    write(root / "extra/short-data.json", "{}")
    arm = root / "extra/longmatch"
    run = arm / "generations/full-longmatch-d1-t1"
    for name in ("math500.jsonl", "math500.raw.jsonl", "summary.csv"):
        write(run / name)
    meta = {"git": {"commit": "c"}, "hardware": {"host": "h", "pod_id": "p"}, "packages": ["a"]}
    write(run / "meta.json", json.dumps(meta))
    write(arm / "train/metrics.csv")
    write(arm / "train/meta.json", json.dumps(meta))
    write(arm / "logs/train.log", "pod log")
    write(arm / "model/model.safetensors", "weights")
    write(arm / "train/final/model.safetensors", "weights")
    write(arm / "telemetry.csv")
    write(arm / "state.json")
    write(root / "extra/extend/all/full-d1-t1/math500.extend.jsonl")
    write(root / "extra/extend/summary-all.csv")
    write(root / "runs/full-d1-t1/generations/full-d1-t1/math500.raw.jsonl")
    return root


def test_only_raw_outputs_summaries_and_system_files_are_selected(results):
    paths = {i.path for i in up.plan(results)}
    assert "extra/longmatch/generations/full-longmatch-d1-t1/math500.jsonl" in paths
    assert "extra/longmatch/generations/full-longmatch-d1-t1/math500.raw.jsonl" not in paths
    assert "runs/full-d1-t1/generations/full-d1-t1/math500.raw.jsonl" in paths
    assert "system/kernel.csv" in paths and "extra/extend/summary-all.csv" in paths
    assert not [p for p in paths if "log" in p or "model" in p or "final" in p]
    assert not [p for p in paths if p.endswith(("telemetry.csv", "state.json"))]
    assert up.refused(up.plan(results)) == []


def test_a_denied_path_is_refused_even_if_selected():
    item = up.Item("extra/longmatch/model/model.safetensors", up.Path(__file__))
    assert up.refused([item]) == [item.path]
    assert up.refused([up.Item("extra/x/logs/train.log", up.Path(__file__))])


def test_run_records_are_reduced_to_their_public_fields(results):
    item = next(
        i for i in up.plan(results) if i.path.endswith("generations/full-longmatch-d1-t1/meta.json")
    )
    record = json.loads(item.data())
    assert record["hardware"] == {
        "gpus": None,
        "pod_id": "p",
        "torch": None,
        "cuda": None,
        "driver": None,
    }
    assert "packages" not in record


def test_the_manifest_catches_a_changed_or_extra_file(results, tmp_path):
    items = up.plan(results)
    rows = up.measure(items)
    manifest = tmp_path / "m.csv"
    up.write_manifest(rows, manifest)
    assert up.verify(rows, up.read_manifest(manifest)) == []
    write(results / "system/kernel.csv", "changed")
    changed = up.measure(up.plan(results))
    assert any("differs" in p for p in up.verify(changed, up.read_manifest(manifest)))
    assert up.verify(rows, {}) == ["no manifest: run with --write-manifest and commit it"]


def test_a_credential_in_a_file_is_found(results):
    write(results / "system/kernel.csv", "hf_" + "a" * 34)
    assert up.scan(up.plan(results))


def test_the_dry_run_sends_nothing_and_needs_a_clean_manifest(results, tmp_path, capsys):
    class Api:
        def upload_file(self, **kwargs):
            raise AssertionError("a dry run must not send")

    manifest = tmp_path / "m.csv"
    args = ["--results", str(results), "--manifest", str(manifest)]
    assert up.main([*args, "--write-manifest"], api=Api()) == 0
    assert up.main(args, api=Api()) == 0
    assert "dry run: nothing sent" in capsys.readouterr().out
    manifest.unlink()
    assert up.main([*args, "--upload"], api=Api()) == 1


def test_the_upload_stops_at_the_first_client_error(results):
    calls = []

    class Api:
        def upload_file(self, **kwargs):
            calls.append(kwargs["path_in_repo"])
            response = SimpleNamespace(status_code=403, headers={}, text="", request=None)
            raise HfHubHTTPError("limit", response=response)

    with pytest.raises(SystemExit, match="HTTP 403"):
        up.send(Api(), up.plan(results))
    assert len(calls) == 1


def test_without_raw_data_it_says_so(tmp_path, capsys):
    assert up.main(["--results", str(tmp_path)]) == 1
    assert "raw data not in repo" in capsys.readouterr().out
