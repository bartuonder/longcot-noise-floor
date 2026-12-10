# Long-CoT Degradation in Small Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25068432.svg)](https://doi.org/10.5281/zenodo.25068432)

Paper (preprint): https://doi.org/10.5281/zenodo.25069535 · PDF: [paper/longcot-noise-floor-paper.pdf](paper/longcot-noise-floor-paper.pdf)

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

## Post-hoc analyses

<!-- posthoc:start -->
These analyses were added after the main results (post-hoc, exploratory) and change no verdict of the preregistration. Their plans and decision rule are in [`docs/deviations.md`](docs/deviations.md).

### Short chain-of-thought control and matched long traces

Full fine-tuning on the short NuminaMath solutions instead of the long traces, and a matched run on the long traces of the same problems. Accuracy on MATH-500:

| Arm | Accuracy (%) |
| --- | --- |
| Base model, seed-0 evaluation | 30.8 |
| Base model, mean of four evaluations | 31.7 |
| Full, short solutions (two seeds) | 8.1 |
| Full, long traces, same problems (one seed) | 12.2 |
| Full, long traces, subset 1 (seed 1) | 14.8 |

The short arm ends -23.6 [-26.9, -20.3] points from the mean of the four base evaluations (the reference of the rule fixed beforehand), -22.8 [-25.9, -19.6] from the seed-0 evaluation and -4.2 [-6.9, -1.5] from the matched long arm, below it. By the rule, the long traces add no further loss in this recipe beyond that seen after fine-tuning on short solutions, which lowers the accuracy as well. The matched long arm minus the original run on subset 1 is -2.5 [-5.4, +0.4] points, so by the rule the problem mix counts as influential.

With LoRA (two seeds, outside the rule) the short solutions reach 16.7% against 12.8% for LoRA on the long traces of subset 1, +3.9 [+1.6, +6.2] points: the opposite direction to full fine-tuning, on a different problem set.

Limits:

- The short arm overfits heavily; its accuracy is that of the last checkpoint.
- The short set is 92% problems of one source (`cn_k12`), against 56% in subset 1.
- The contrast is long R1 traces against short solutions with everything that comes with them (style, think tags, self-correction, number of target tokens; mean response length 819 against 8,394 tokens). It does not isolate trace length.
- The matched long arm is a single run, with full fine-tuning only.
- Nothing here says what happens with other data recipes or sizes.

### Continuation to 32,768 tokens

Responses of the base model and of the six full and six LoRA main runs that stopped at 16,384 tokens and did not end in a repeated block were continued to 32,768 tokens, prompt included, and graded again. Of 4,538 continued responses 1,095 finished and 39 of those are correct; 0 that were correct before stopped being correct. Accuracy changed by +0.27 points on average over the full runs (+0.15 to +0.65 per run), +0.06 over the LoRA runs and +0.00 for the base model, against differences from the base model of -16.9 (full) and -17.5 (LoRA) points at 16,384 tokens.

Limits:

- The models were trained on shorter sequences, so what lies beyond that length is outside the training distribution; nothing is said about a model trained on longer sequences.
- Looping responses were not continued, and no budget beyond this one doubling was tried.
- In a hand check of 10 responses that are correct after the continuation, reading the end of each rather than every step, 1 was graded correct although it concludes that three values are solutions. A derivation that leads to the answer could be followed in only 1 of the 10; in the others the response contradicts itself or says that the problem is flawed and then gives an answer. In this sample, then, part of the gain is answers that were not derived.
- The main evaluation grades by the same rule. Of its 3,882 correct responses (base model and twelve main runs), 26 (0.7%) name more than one different boxed value after the closing think tag. This bounds the uncertainty of the rule from above; it is not a false-positive rate.
<!-- posthoc:end -->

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
below), then runs `make report`. The download is 8.9 GB and its time depends on the connection
(35 minutes in our check); the analysis took 10 minutes, so about 45 minutes together. Setup, the
tests and the audit added about 10 minutes.

At least 16 GB of RAM is recommended. On the 16 GB Windows machine used for the check the
analysis step used all of the free memory (peak 12.3 GiB resident, 25 GiB committed), so keep
the page file or swap enabled and close other large programs.

In a fresh clone the audit skips one check and says so: the source shares of the training sets
are read from `data/processed/`, which is built locally and not committed.

Optional, for the download: `uv pip install --python .venv "hf_xet<2"` after `make setup`.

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

The code archive:

```bibtex
@software{onder_longcot_2026,
  author    = {{\"O}nder, Bartu},
  title     = {Long-{CoT} Degradation in Small Models},
  year      = {2026},
  version   = {1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25068432},
  url       = {https://github.com/bartuonder/longcot-noise-floor}
}
```

This DOI covers all versions; the one of v1.0 alone is
[10.5281/zenodo.25068433](https://doi.org/10.5281/zenodo.25068433).

The paper (preprint):

```bibtex
@misc{onder_longcot_paper_2026,
  author    = {{\"O}nder, Bartu},
  title     = {Long-{CoT} Degradation in Small Models: How Much Is Seed Noise, Truncation, and Adapter Choice?},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25069535},
  note      = {Preprint}
}
```

[CITATION.cff](CITATION.cff) names the paper as the preferred citation.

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
