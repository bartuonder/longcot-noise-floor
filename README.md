# Long-CoT Degradation in Small Models

How much is seed noise, truncation, and adapter choice?

Bartu Önder, independent researcher

A preregistered, multi-seed replication of long chain-of-thought degradation in small
instruction-tuned models (Luo et al., [arXiv:2506.07712](https://arxiv.org/abs/2506.07712)).
Qwen2.5-0.5B-Instruct is fine-tuned on long reasoning traces from OpenR1-Math-220k, with full
fine-tuning and with LoRA, on three data subsets and two training seeds each. The study asks
how large the degradation is, whether run-to-run variation exceeds evaluation noise, whether
LoRA degrades less than full fine-tuning, how much of the loss comes from responses that never
finish, and what a correct answer costs, also under quantization. It also reports system
measurements (attention, compilation, fused loss, multi-GPU scaling, serving). No new method
is proposed.

## Results

The table is filled from the same generated values as the paper by `make report`; nothing in
it is typed by hand.

<!-- results:start -->
Qwen2.5-0.5B-Instruct on MATH-500, base accuracy 30.8%. Differences are in percentage points; intervals are 95%.

| Question | Verdict | Key numbers |
| --- | --- | --- |
| RQ1 degradation | supported | full -16.9 [-17.7, -16.0] points, LoRA -17.5 [-18.4, -16.6] points |
| RQ2 run-to-run variation | partly | ratio of run-to-run spread to evaluation noise: full 0.70 [0.29, 1.86], LoRA 0.74 [0.30, 1.94]; share of reversed pairs, LoRA against full: 0.33 |
| RQ3 LoRA against full | not supported | LoRA minus full -0.6 [-1.7, +0.5] points |
| RQ4 truncation | truncation-dominated | truncation share of the loss 1.52 [1.30, 1.80] (an accounting of where the wrong answers fall, not a test of longer budgets) |
| RQ5 cost per correct answer | 15 of 15 runs costlier than base | 11.9 to 18.1 times the base model |
| RQ5 quantization and length | supported for 0 of 9 preregistered variants (and 0 of 3 post-hoc) | 4-bit AWQ, base model: -15.9 [-18.3, -13.7] points |
| RQ6 1.5B (one run) | appears, smaller | -12.6 [-15.3, -9.8] points |

Repeated evaluations of the base model have a standard deviation of 1.6 points, against 0.6 expected from sampling alone; those of the one trained model evaluated repeatedly have 0.3 points. The pooled value, 1.2 points, is mostly that of the base model.
<!-- results:end -->

Full discussion, tables and limitations are in the paper (`paper/`).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and make.

```
make setup                 # CPU environment from requirements.lock
make lint test             # lint and CPU tests; tests marked gpu are left out
make reproduce-analysis    # released generations -> analysis, figures, tables, paper zip
.venv/bin/python -m scripts.audit_numbers   # recompute the paper numbers from the raw files
```

On Windows the interpreter is `.venv/Scripts/python`.

On the CPU (no GPU needed): the data checks, the CPU tests, the statistics and decision rules, the
figures, the LaTeX tables and macros, the Overleaf zip and the number audit.
`make reproduce-analysis` first downloads the released generations (the dataset repository
below), then runs `make report`. It downloads about 9 GB and takes about 20 minutes.

On rented GPUs only (RunPod; one A40 per training run and its evaluation): training,
generation with vLLM, quantization and the system measurements. Job files are in `jobs/`;
the launcher in `scripts/runpod/` makes a dry run unless told otherwise, because it spends
money. Numbers measured on a local GPU never enter a result.

## Compute

All experiments ran on rented GPUs (RunPod). The total cost was about $109; the source is
[`results/cost_ledger.csv`](results/cost_ledger.csv).

## Layout

- `src/common/`: config loading, run metadata, logging and git guards
- `src/data/`: trace selection, contamination filter, subsets and tokenization
- `src/train/`: training loop, packing, checkpoints and model export
- `eval/`: verifier, benchmarks, generation, metrics, statistics and decision rules
- `bench/`, `src/kernels/`: training-side system measurements and the Triton kernel
- `serve/`: KV cache, inference throughput and quantization measurements
- `scripts/report/`: analysis tables, figures, LaTeX macros and tables, README table
- `scripts/audit_numbers.py`: independent recomputation of the numbers in the paper
- `scripts/publish.py`, `scripts/visibility.py`: model cards and the guarded Hugging Face upload
- `scripts/upload_extras.py`: guarded upload of the raw outputs of the post-hoc analyses (dry run by default)
- `scripts/pod/`, `scripts/runpod/`: pod supervisor, launcher and cost ledger
- `configs/`, `jobs/`: run configurations and pod job files
- `docker/`: the environment scripts of the pods
- `scripts/check_pdf_cells.py`: checks that long table cells are not clipped in a compiled PDF
- `results/`: id lists of the subsets, analysis tables, system measurements, cost ledger
- `paper/`: LaTeX source (`main.tex`, `refs.bib`); `paper/generated/` is built by `make report`
- `docs/`: preregistration, verification notes, deviations, design and system measurements
- `tests/`: CPU tests

## Paper

The paper is available as a PDF: [`paper/longcot-noise-floor-paper.pdf`](paper/longcot-noise-floor-paper.pdf).
The source is in [`paper/`](paper). `make report` writes `paper-overleaf.zip`, which can be
uploaded to Overleaf as it is. Every number in the text comes from a generated macro. The
audit script recomputes them from the raw generations, training logs and system measurements;
it does not repeat the grading, the REML variance components or the teacher-forced NLL.

## Preregistration

The decision rules were fixed before any trained model was evaluated:
[`docs/prereg.md`](docs/prereg.md). Git tags mark the states: `prereg-v1` (approved), the
amendments `prereg-v1.1` to `prereg-v1.3`, and `train-v1` (the code used for training). Later
additions are labelled post-hoc in [`docs/deviations.md`](docs/deviations.md).

## Hugging Face

All repositories are under [huggingface.co/Bartu0nder](https://huggingface.co/Bartu0nder):

- dataset [`longcot-noise-floor-generations`](https://huggingface.co/datasets/Bartu0nder/longcot-noise-floor-generations).
  Its layout is that of the `results/` folder, so `make reproduce-analysis` (which downloads it
  into `results/`) puts every file where the report and the audit look for it:
  - `runs/`: graded generations, run records and training logs of every run; the raw token ids
    of the runs that were continued to the 32k limit are added here
  - `system/`: the system measurements
  - `extra/`: raw outputs of the post-hoc analyses (the short-solution control and its matched
    long arm, the 32k continuation, the responses read for the hand check)
  - checksums: `results/extras-manifest.csv` in this repository lists `system/` and `extra/`
    (and the added token ids) with sizes and sha256; `scripts/upload_extras.py` checks it
    (dry run by default)
  - what they rebuild: `extra/short*`, `extra/longmatch*` and `extra/short-control.*` the
    short-solution control table; `extra/extend` with the added token ids the 32k continuation
    table and its audit; `system/` the system tables
  - without the files under `extra/`, the audit skips those steps, counts them and prints
    "raw data not in repo"
- models `longcot-qwen2.5-0.5b-{full,lora}-d{1,2,3}-t{1,2}`, the repeats
  `longcot-qwen2.5-0.5b-{full,lora}-d1-t1-repeat`, and `longcot-qwen2.5-1.5b-lora-d1-t1`
  (`d` is the data subset, `t` the training seed). They are research outputs, not intended
  for use beyond studying them: each scores below its base model on MATH-500.

## Citation

See [CITATION.cff](CITATION.cff).

## License

The code is MIT, see [LICENSE](LICENSE). The models and the generated dataset are
Apache-2.0, as stated on their Hugging Face cards.

Upstream licenses, checked on the official pages: Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct
(`license: apache-2.0`, copyright 2024 Alibaba Cloud), `open-r1/OpenR1-Math-220k`
(`license: apache-2.0`; its card says the problems come from NuminaMath 1.5 and the traces were
produced by DeepSeek-R1), `AI-MO/NuminaMath-1.5` (`license: apache-2.0`, no license per
source given) and DeepSeek-R1 (`license: mit` on its model card; the LICENSE file is the MIT
License, Copyright (c) 2023 DeepSeek; the card says the series allows derivative works, including
distillation for training other LLMs). The OpenR1 card itself states no license for
DeepSeek-R1; the license above is from the DeepSeek page and file. The model and dataset cards name the base model, say that the models are modified versions of it,
and name these sources; Apache-2.0 asks for a copy of the license and for notices of changes,
which the cards give as a link and a sentence, and the Qwen2.5 card invites a citation of its
technical report.
