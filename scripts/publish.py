"""Stage the models and generations for the Hugging Face Hub, then upload them.

Without `--confirm` this only builds the staging folders, scans them and lists
what would be sent. Uploads create private repositories unless `--public` is set.
Numbers on the model cards come from the analysis tables.
"""

import argparse
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval.generate import Sampling
from scripts.make_jobs import Run, run_matrix
from scripts.tables import read_csv
from src.common.files import atomic_write_text

OWNER = "Bartu0nder"
DATASET = f"{OWNER}/longcot-noise-floor-generations"
CODE = "https://github.com/bartuonder/longcot-noise-floor"
DOI_LINE = (
    "Paper: https://doi.org/10.5281/zenodo.25069535. Code: https://doi.org/10.5281/zenodo.25068432"
)
TRAINING_DATA = "open-r1/OpenR1-Math-220k"
BASES = {
    "base-0.5b": ("0.5b", "Qwen/Qwen2.5-0.5B-Instruct"),
    "base-1.5b": ("1.5b", "Qwen/Qwen2.5-1.5B-Instruct"),
}
# Fields of a run record that are published; the rest describes the build machine.
META_FIELDS = (
    "git",
    "config",
    "config_hash",
    "seeds",
    "data_sha256",
    "price_per_hour_usd",
    "started_at",
    "finished_at",
)
HARDWARE_FIELDS = ("gpus", "pod_id", "torch", "cuda", "driver")
SECRETS = re.compile(r"\b(hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|rpa_[A-Za-z0-9]{30,})\b")
QWEN_NOTICE = "Copyright 2024 Alibaba Cloud"
QWEN_CITATION = (
    "The Qwen2.5 card invites a citation of the Qwen2.5 Technical Report "
    "(arXiv:2412.15115) from users of the model."
)
SOURCES = (
    "The OpenR1-Math-220k card says the problems come from NuminaMath 1.5 "
    "(https://huggingface.co/datasets/AI-MO/NuminaMath-1.5, Apache-2.0 on its card, which "
    "gives no license per source) and that the traces were produced by DeepSeek-R1 "
    "(https://huggingface.co/deepseek-ai/DeepSeek-R1; MIT License, Copyright (c) 2023 "
    "DeepSeek, as its model card and LICENSE file state; the card says the series allows "
    "derivative works, including distillation for training other LLMs)."
)
WARNING = (
    "**Research output. Do not use this for anything but studying it.** It comes from a "
    "replication of the loss of accuracy that small models show after fine-tuning on long "
    "reasoning traces, so it may be deliberately degraded compared with its base model."
)


def repository(run: Run) -> str:
    size, _ = BASES[run.base]
    name = run.run_id.replace("lora-1.5b-", "lora-")
    return f"{OWNER}/longcot-qwen2.5-{size}-{name}"


def public_meta(path: Path) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    result = {key: record[key] for key in META_FIELDS if key in record}
    hardware = record.get("hardware", {})
    result["hardware"] = {key: hardware.get(key) for key in HARDWARE_FIELDS}
    return result


def place(source: Path, target: Path) -> None:
    """Hard link where possible, so staging full models costs no disk space."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def stage_training(run_dir: Path, target: Path) -> dict[str, Any]:
    meta = public_meta(run_dir / "train" / "meta.json")
    atomic_write_text(target / "meta.json", json.dumps(meta, indent=2) + "\n")
    for name in ("metrics.csv", "validation.csv"):
        place(run_dir / "train" / name, target / name)
    return meta


def score_lines(summary: Sequence[Mapping[str, str]], model_id: str) -> list[str]:
    rows = [r for r in summary if r["model_id"] == model_id and r["eval_seed"] == "0"]
    if not any(r["benchmark"] == "math500" for r in rows):
        raise SystemExit(f"no MATH-500 result for {model_id}; run the analysis first")
    lines = [
        "| Benchmark | Samples per question | Accuracy | Minus base [95%] |",
        "|---|---|---|---|",
    ]
    for row in rows:
        delta = "-"
        if row.get("delta"):
            values = [100 * float(row[k]) for k in ("delta", "delta_low", "delta_high")]
            delta = f"{values[0]:+.1f} [{values[1]:+.1f}, {values[2]:+.1f}] points"
        accuracy = f"{100 * float(row['accuracy']):.1f}%"
        lines.append(f"| {row['benchmark']} | {row['samples']} | {accuracy} | {delta} |")
    return lines


def intro(summary: Sequence[Mapping[str, str]], model_id: str) -> str:
    """The opening sentence; it states a loss, so it is refused unless the table shows one."""
    row = next(
        r
        for r in summary
        if r["model_id"] == model_id and r["eval_seed"] == "0" and r["benchmark"] == "math500"
    )
    if not row.get("delta_high") or float(row["delta_high"]) >= 0:
        raise SystemExit(f"{model_id}: MATH-500 accuracy is not below the base model's")
    return (
        "Research output, not intended for use beyond studying it. Fine-tuning on long "
        "reasoning traces lowered this model's MATH-500 accuracy well below its base model "
        "(see the table below)."
    )


def rate(value: float) -> str:
    """2e-4 rather than 0.0002."""
    return f"{value:.0e}".replace("e-0", "e-")


def usage(run: Run, base: str, revision: str) -> list[str]:
    repo = repository(run)
    if run.method == "full":
        code = [
            "from transformers import AutoModelForCausalLM, AutoTokenizer",
            "",
            f'tokenizer = AutoTokenizer.from_pretrained("{repo}")',
            f'model = AutoModelForCausalLM.from_pretrained("{repo}", torch_dtype="bfloat16")',
        ]
    else:
        code = [
            "from peft import PeftModel",
            "from transformers import AutoModelForCausalLM, AutoTokenizer",
            "",
            f'base, revision = "{base}", "{revision}"',
            "tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)",
            "model = AutoModelForCausalLM.from_pretrained(",
            '    base, revision=revision, torch_dtype="bfloat16"',
            ")",
            f'model = PeftModel.from_pretrained(model, "{repo}")',
        ]
    sampling = Sampling()
    return [
        "## Usage",
        "",
        "```python",
        *code,
        "```",
        "",
        f"The evaluation sampled with temperature {sampling.temperature} and top-p "
        f"{sampling.top_p}, with top-k and the repetition penalty switched off (the base "
        "model's `generation_config.json` sets top-k 20 and a penalty of 1.1), and allowed up "
        f"to {sampling.max_new_tokens:,} new tokens.",
        "",
    ]


def sampling_line(summary: Sequence[Mapping[str, str]], model_id: str) -> str:
    sampling = Sampling()
    row = next(
        r
        for r in summary
        if r["model_id"] == model_id and r["eval_seed"] == "0" and r["benchmark"] == "math500"
    )
    return (
        f"Sampled with temperature {sampling.temperature} and top-p {sampling.top_p}, at most "
        f"{sampling.max_new_tokens:,} new tokens. {100 * float(row['unfinished_rate']):.1f}% of "
        "the MATH-500 responses did not finish within that limit."
    )


def model_card(
    run: Run, meta: Mapping[str, Any], data: Mapping[str, Any], summary: Sequence[Mapping[str, str]]
) -> str:
    config = meta["config"]
    _, base = BASES[run.base]
    lora = run.method == "lora"
    split = data["splits"][f"subset{run.subset}"]
    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {base}",
        f"base_model_relation: {'adapter' if lora else 'finetune'}",
        f"datasets:\n- {TRAINING_DATA}",
        f"library_name: {'peft' if lora else 'transformers'}",
        "language:\n- en",
        "tags:\n- research\n- math",
        "---",
        f"# {repository(run).split('/')[1]}",
        "",
        intro(summary, run.run_id),
        "",
        "## Training",
        "",
        f"- Base model: `{base}` at revision `{config['model_revision']}`",
        f"- Method: {'LoRA adapter' if lora else 'full fine-tuning'}",
    ]
    if lora:
        settings = config["lora"]
        lines.append(f"- Rank {settings['rank']}, alpha {settings['alpha']}")
    lines += [
        f"- Learning rate {rate(config['optim']['learning_rate'])}, {config['epochs']} epochs, "
        f"global batch {config['batch_size']}, maximum length {config['max_length']}",
        f"- Training seed {config['seed']}, data subset {run.subset}",
        f"- Code commit `{meta['git']['commit']}`, GPU {', '.join(meta['hardware']['gpus'])}",
        "",
        *usage(run, base, config["model_revision"]),
        "## Data",
        "",
        f"{split['examples']:,} traces of `{TRAINING_DATA}` at revision "
        f"`{data['dataset_revision']}`. Their identifiers are in `training_ids.csv` "
        f"(sha256 of the id list: `{split['ids_sha256']}`).",
        "",
        "## Evaluation",
        "",
        *score_lines(summary, run.run_id),
        "",
        sampling_line(summary, run.run_id),
        "",
        f"The generations are in [{DATASET}](https://huggingface.co/datasets/{DATASET}).",
        "",
        "## Licenses and links",
        "",
        f"This model is a modified version of `{base}` ({QWEN_NOTICE}, Apache-2.0; license at "
        f"https://huggingface.co/{base}/blob/main/LICENSE), "
        f"{'an adapter trained' if lora else 'fine-tuned'} by Bartu Önder. It is released under "
        "Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0).",
        "",
        f"The training traces come from `{TRAINING_DATA}` (Apache-2.0 on its card). " + SOURCES,
        "",
        QWEN_CITATION,
        "",
        f"Code, preregistration and paper source: {CODE}. {DOI_LINE}",
        "",
        "Author: Bartu Önder.",
    ]
    return "\n".join(lines) + "\n"


def dataset_card(model_ids: Sequence[str]) -> str:
    return (
        "\n".join(
            [
                "---",
                "license: apache-2.0",
                "language:\n- en",
                "tags:\n- research\n- math\n- evaluation",
                "---",
                f"# {DATASET.split('/')[1]}",
                "",
                WARNING.replace("It comes", "The responses come").replace(
                    "it may be", "they may be"
                ),
                "",
                "Model responses of every evaluation in the study, with grades, run records",
                "and training logs. Benchmark problems and reference answers are **not**",
                "included: each row carries the question id of the pinned benchmark revision.",
                "MATH-500 states no license on its card (the upstream MATH dataset is MIT),",
                "`math-ai/amc23` states none and `math-ai/aime24` states Apache-2.0.",
                "",
                "Names: `dN-tM` is data subset N with training seed M, `-repeat` repeats a run",
                "with the same settings, and a suffix such as `.fp8`, `.fp8kv` or `.awq` is the",
                "quantized serving of that model (`.bf16` is the unquantized reference run on",
                "the same pods). `.fp8kvcal` and `-recheck` were added after results were seen",
                "(post-hoc). `lr-pilot` holds the learning-rate pilot and re-evaluations of the",
                "base model.",
                "",
                "Layout (the same as the `results/` folder of the code repository): `runs/` holds",
                "the graded generations, run records and training logs, with the raw token ids of",
                "the runs that were continued to the 32k limit; `system/` the system measurements;",
                "`extra/` the raw outputs of the post-hoc analyses (short-solution control, its",
                "matched long arm, the 32k continuation, the responses read for the hand check).",
                "Checksums of `system/` and `extra/` are in `results/extras-manifest.csv` of the",
                "code repository.",
                "",
                f"Models: {', '.join(f'`{m}`' for m in model_ids)}.",
                "",
                "## Licenses and attribution",
                "",
                "The responses are outputs of Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct ("
                + QWEN_NOTICE
                + ", Apache-2.0) and",
                "of models fine-tuned from them on traces of `"
                + TRAINING_DATA
                + "` (Apache-2.0 on its card).",
                "The training problems are referred to by identifier only. " + SOURCES,
                "",
                QWEN_CITATION,
                "",
                "",
                f"Rebuild the tables and figures with `make reproduce-analysis`; see {CODE}. "
                + DOI_LINE,
                "",
                "Author: Bartu Önder.",
            ]
        )
        + "\n"
    )


def stage_models(
    runs_root: Path, results: Path, staging: Path, runs: Sequence[Run]
) -> dict[str, Path]:
    data = json.loads((results / "data" / "summary.json").read_text(encoding="utf-8"))
    summary = read_csv(results / "analysis" / "summary.csv")
    folders = {}
    for run in runs:
        source = runs_root / run.run_id
        target = staging / repository(run).split("/")[1]
        shutil.rmtree(target, ignore_errors=True)
        weights = source / ("train/final" if run.method == "lora" else "model")
        files = [p for p in weights.iterdir() if p.is_file() and p.name != "README.md"]
        if not any(p.suffix == ".safetensors" for p in files):
            raise SystemExit(f"{weights} holds no weights")
        for path in files:
            place(path, target / path.name)
        meta = stage_training(source, target / "training")
        place(results / "data" / f"subset{run.subset}.ids.csv", target / "training_ids.csv")
        atomic_write_text(target / "README.md", model_card(run, meta, data, summary))
        folders[repository(run)] = target
    return folders


def stage_dataset(runs_root: Path, staging: Path) -> Path:
    target = staging / DATASET.split("/")[1]
    shutil.rmtree(target, ignore_errors=True)
    model_ids = set()
    for meta_path in sorted(runs_root.glob("*/*/*/meta.json")):
        folder = meta_path.parent
        if not any(folder.glob("*.jsonl")):  # a throughput benchmark, not an evaluation
            continue
        out = target / "runs" / folder.relative_to(runs_root)
        model_ids.add(folder.name)
        meta = public_meta(meta_path)
        atomic_write_text(out / "meta.json", json.dumps(meta, indent=2) + "\n")
        for path in folder.iterdir():
            graded = path.suffix == ".jsonl" and not path.name.endswith(".raw.jsonl")
            if graded or path.suffix == ".csv":
                place(path, out / path.name)
    for metrics in sorted(runs_root.glob("*/train/metrics.csv")):
        run_dir = metrics.parents[1]
        stage_training(run_dir, target / "runs" / run_dir.name / "train")
    atomic_write_text(target / "README.md", dataset_card(sorted(model_ids)))
    return target


def scan(folder: Path, phrases: Sequence[str]) -> list[str]:
    """Credentials anywhere, and forbidden phrases outside model responses."""
    problems = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix == ".safetensors":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        name = path.relative_to(folder).as_posix()
        if SECRETS.search(text):
            problems.append(f"{name}: looks like a credential")
        if path.suffix != ".jsonl" and path.name not in ("tokenizer.json", "vocab.json"):
            lowered = text.lower()
            problems += [
                f"{name}: contains a forbidden phrase" for p in phrases if p.lower() in lowered
            ]
    return problems


def upload(api: Any, folders: Mapping[str, Path], *, public: bool) -> None:
    for repo_id, folder in folders.items():
        kind = "dataset" if repo_id == DATASET else "model"
        api.create_repo(repo_id, repo_type=kind, private=True, exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type=kind, folder_path=folder)
        if public:
            api.update_repo_settings(repo_id, repo_type=kind, private=False)


def upload_cards(api: Any, folders: Mapping[str, Path]) -> None:
    """Replace only the card of each existing repository; weights and data stay as they are."""
    for repo_id, folder in folders.items():
        kind = "dataset" if repo_id == DATASET else "model"
        api.upload_file(
            path_or_fileobj=folder / "README.md",
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type=kind,
            commit_message="Update the card",
        )


def main(argv: Sequence[str] | None = None, api: Any = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--staging", type=Path, default=Path("results/publish"))
    parser.add_argument("--phrases", type=Path, help="forbidden phrases, one per line")
    parser.add_argument("--confirm", action="store_true", help="upload; default is a dry run")
    parser.add_argument("--public", action="store_true", help="make the repositories public")
    parser.add_argument("--cards-only", action="store_true", help="upload only the cards")
    args = parser.parse_args(argv)
    if args.confirm and not args.phrases:
        raise SystemExit("--confirm needs --phrases")
    phrases = []
    if args.phrases:
        lines = args.phrases.read_text(encoding="utf-8").splitlines()
        phrases = [line.strip() for line in lines if line.strip()]

    folders = stage_models(args.runs, args.results, args.staging, run_matrix())
    folders[DATASET] = stage_dataset(args.runs, args.staging)
    problems = [f"{repo}: {p}" for repo, folder in folders.items() for p in scan(folder, phrases)]
    if problems:
        raise SystemExit("nothing was uploaded:\n" + "\n".join(problems))
    for repo_id, folder in folders.items():
        size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        print(f"{repo_id}: {size / 1e9:.2f} GB from {folder}")
    if not args.confirm:
        print("dry run: nothing was uploaded")
        return
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    if args.cards_only:
        upload_cards(api, folders)
    else:
        upload(api, folders, public=args.public)


if __name__ == "__main__":
    main()
