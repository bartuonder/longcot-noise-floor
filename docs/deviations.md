# Deviations

## From the replicated paper

| # | Paper | This project | Reason |
| --- | --- | --- | --- |
| 1 | LLaMA-Factory on 8 GPUs | Own training loop, 1 GPU per run | Study of the training stack; per-run isolation. |
| 2 | Batch size 8, scope not stated | Read as global batch 8 | Ambiguity resolved before any run. |
| 3 | Weight decay, betas, clipping not stated | 0.0, 0.9/0.999, 1.0 | Must be fixed; chosen before any run. |
| 4 | bf16 precision, master weights not stated | fp32 master weights, bf16 autocast | Updates at 5e-5 can round away in bf16 weights. |
| 5 | Qwen2.5-Math and UltraEval grading | Math-Verify | Maintained symbolic verifier with unit tests. |
| 6 | Top-k and repetition penalty not stated | Disabled | The model defaults would otherwise apply silently. |
| 7 | One correct trace per problem | Also requires complete, closed reasoning and no `length` finish | Truncated traces would teach non-termination. |
| 8 | No contamination filter described | Benchmark matches removed before sampling | Avoid inflated benchmark scores. |

## From the preregistration

<!-- tex: columns=l l l X p{2.5cm}; spaced -->
| Date (UTC+3) | Tag | Commit | Change | Made before a trained model was evaluated? |
| --- | --- | --- | --- | --- |
| 2026-12-07 16:44 | `prereg-v1.1` | `e6a9da7` | Eligible-trace rule: a missing finish reason is accepted (`length` is still rejected) and exactly one closing `</think>` is required, instead of finish reason `stop`; repeated problems are merged. The finish reason is empty in 93% of rows. | Yes |
| 2026-12-07 19:19 | `prereg-v1.2` | `9e9f103` | Sanity band for the accuracy of the base 0.5B model on MATH-500 (note on `prereg-v1.2`). | Yes (post-hoc check) |
| 2026-12-07 20:49 | `prereg-v1.3` | `b3ecd7b` | Measured-noise rule for RQ2 and the variance components (note on `prereg-v1.3`). | Yes |

> Note on `prereg-v1.2`: only the base model had been evaluated, and the only training was short throughput runs. The band was chosen after the first base results were seen, so it is a check and not a test; no decision rule uses it.
>
> Note on `prereg-v1.3`: repeated evaluations of the base model varied more than independent sampling predicts, so the noise of RQ2 and of the variance components is the larger of the analytic and the measured value; the interval of the ratio of standard deviations comes from the F distribution. It was made after the repeated base evaluations that showed the extra variation and before any evaluation of a trained model.

## Order of the amendments and the first trained-model evaluation

| Event | Date (UTC+3) |
| --- | --- |
| `prereg-v1` | 2026-12-07 16:20 |
| `prereg-v1.1` | 2026-12-07 16:44 |
| `prereg-v1.2` | 2026-12-07 19:19 |
| `prereg-v1.3` | 2026-12-07 20:49 |
| First evaluation of a trained 0.5B model on MATH-500 (`full-d1-t1`) | 2026-12-08 01:25 |

## Compute

| Date | Rule | Effect on results |
| --- | --- | --- |
| 2026-12-07 | Training, evaluation and measurements run only on rented GPUs. A local consumer GPU may run short tests and debugging with small models. | None: no number from the local GPU enters a result, a table or the report. |
| 2026-12-08 | The `full-d1-t1` pod reached its 9.75 h limit during the third repeated MATH-500 evaluation; the job time estimate was too low and the logs show no error. The files were uploaded from the stopped pod's disk, and a second A40 pod finished the repeat: 573 of 2000 samples kept, the other 1427 sampled under the same per-sample seed rule. | Training, main evaluation and repeats 1-2 are unaffected. The evaluation code is unchanged. `replicate-3` metadata and timing describe the second pod only. |

## Post-hoc additions

| Date | Addition | Status of the result |
| --- | --- | --- |
| 2026-12-07 | The base-model sanity band of `prereg-v1.2`. | Chosen after the first base evaluations were seen, so post-hoc; a plausibility check that no decision rule uses. |
| 2026-12-09 | `fp8kvcal`: FP8 KV cache with per-layer key and value scales calibrated by llm-compressor on 256 training traces, for the base model, one LoRA and one full model. The uncalibrated `fp8kv` results stay. | Decided after the quantization results were seen, so exploratory. Paired with the earlier bf16 runs, which used other RTX 4090 pods; the base bf16 run is repeated to show the difference between pods. |
| 2026-12-09 | vLLM 0.11.0's Triton backend writes an FP8 cache with the scales but does not apply them when it reads it with an FP8 query; `serve/kv_scales.py` applies them around the kernel. | A changed serving path for `fp8kvcal` only; at scale 1 it computes what stock vLLM computes, so `fp8kv` is unaffected. The query is still quantized to FP8 without a scale, as in `fp8kv`. |
| 2026-12-09 | The DDP and FSDP measurement repeated on 4 x A100-SXM4-80GB with GPU peer-to-peer transfer; the A40 table is kept. | The A40 run had peer-to-peer transfer disabled. Another GPU type, so the two tables are not comparable row by row. |
| 2026-12-09 | The truncation share of RQ4 computed for the LoRA runs, with the preregistered rule for the full runs unchanged. | Not preregistered; exploratory. |
| 2026-12-09 | Relative change of accuracy per length tercile under quantization, and the slope of the NLL difference with response position. | Not preregistered; descriptive, from the existing evaluations. |
| 2026-12-09 | Accuracy among the responses that finish, and its per-question paired difference to the base model (questions with a finished sample in both), for the base model and the twelve runs of the 0.5B model. | Not preregistered; descriptive, from the existing evaluations. It shows a loss of accuracy among finished responses; the truncation share and its verdict are unchanged. |
| 2026-12-09 | Provenance of the measured evaluation noise (models, evaluations, seeds, pods, degrees of freedom), the RQ2 ratio with the noise of the trained model alone, and the smallest ratio the interval could exclude one for. | Not preregistered; recomputed from the existing evaluations, with the decision rule and the verdict unchanged (partly). The ratio intervals include one for every choice of noise, so the data cannot distinguish run-to-run variation from evaluation noise with six runs. |
| 2026-12-10 | Reading the RQ3 interval of LoRA minus full against the smallest effect of interest: an advantage (and a disadvantage) of that size is excluded. | Not preregistered as a reading; the interval and the verdict (not supported) are the preregistered ones. It concerns the tested settings of the 0.5B model only. |
| 2026-12-10 | RQ6: relative change of accuracy against the base model of the same size for the 1.5B LoRA run and for the 0.5B LoRA runs, and the paired difference of the two relative changes. | Not preregistered; descriptive, from the existing evaluations. Question-level bootstrap only, one 1.5B run; the exploratory verdict of RQ6 is unchanged. |
