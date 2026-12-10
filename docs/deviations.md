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

<!-- tex: breaking -->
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
| 2026-12-10 | Plan, written before the runs (post-hoc, exploratory), rewritten at 02:10 (UTC+3) on 2026-12-10 before any result of the short-solution runs was seen; the first version of the rule is in the git history (commit 10b53a5). A control with short solutions and a matched control with long traces. The problem set is subset 1 with the examples whose solution cannot be used replaced: examples whose `solution` has no `\boxed{}` or whose last boxed answer disagrees with the verified answer under Math-Verify are dropped, and as many new problems are added to reach 8,000 again from the continued original selection walk (same pool, pool seed, trace draw, length rule and contamination filter, replayed and checked to give the four original sets exactly), each passing the same check. Arms, all Full FT with the configuration of `full-d1-t1` and the evaluation protocol of the main runs: (a) the short arm, the `solution` field of OpenR1-Math-220k as the assistant text, seeds 1 and 2 (`full-short-d1-t1`, `full-short-d1-t2`; LoRA `lora-short-d1-t1`, `lora-short-d1-t2` only if the budget allows); (b) the long arm on the same 8,000 problems with their long traces chosen by the original trace draw, seed 1 (`full-longmatch-d1-t1`); (c) the existing `full-d1-t1`. Before (b) starts it is checked that every one of the 8,000 problems has an eligible long trace (verified correct, complete, closed think block once, not cut off) of at most 16,384 tokens; if one is missing the matching is not changed and the count is reported. What a difference between (a) and (b) means: the contrast is long R1 traces against short NuminaMath solutions on the same problems, with everything that goes with it (style, think tags, self-correction, and the number of target tokens, which is part of the experiment); it does not isolate length. Measures: MATH-500 accuracy, average of 4 samples, 16,384 tokens, per-question paired bootstrap (10,000 resamples) of the main analysis. Comparisons: (i) short Full (mean of seeds 1 and 2) minus base; (ii) short Full minus longmatch (positive means that long traces add harm); (iii) longmatch minus the original `full-d1-t1` (the effect of the problem mix). The base is the seed-0 base evaluation of the main analysis; for (i) it is also computed with the mean of the four base evaluations (seed 0 and the three repeats) and the standard error of that mean, whose noise enters the interval, and the decision rule uses this wider version. Interval: estimate plus and minus 1.96 times SE, with SE squared equal to the squared bootstrap SE plus the run-to-run variance (0.8 points, the standard deviation of the six main Full runs, fixed beforehand) times the sum of one over the number of runs of each trained arm, so (ii) has 1 + 1/2 and (iii) has 1 + 1, and (i) additionally the squared standard error of the base mean. Threshold: 2 points, the smallest effect of interest of the preregistration. Decision rule: the loss follows the traces and their style if the lower bound of (ii) is above +2 and the whole interval of (i) is above -2; it is general supervised fine-tuning if the upper bound of (i) is below -2 and the upper bound of (ii) is below +2; mixed if the upper bound of (i) is below -2 and the lower bound of (ii) is above +2; every other outcome is undecided. If the interval of (iii) is wider than 2 points on either side of zero, the problem mix counts as influential, and it is stated that longmatch is one seed. For each arm, besides the accuracy over all responses, the accuracy among the responses that finish and the share cut off at 16,384 tokens are reported. | Not preregistered; exploratory, no verdict of the preregistration changes. The arms take the same number of steps (4,000), but the short arm sees far fewer target tokens; this is part of the contrast. The long arm is a single seed, the added problems come almost only from one source, and the problem set differs from subset 1 (the check keeps some sources far more than others). |
| 2026-12-10 | Plan, written before the runs (post-hoc, exploratory): continuation of unfinished responses to 32,768 tokens, prompt included. The base model and the six full and six LoRA main runs of the 0.5B model (not the repeats and not the 1.5B run), full runs first. MATH-500 responses of seed 0 that stopped at the token limit and do not loop (the loop test of the main analysis) are continued from their stored tokens with the same chat template and sampling (temperature 0.6, top-p 0.95) and the same per-sample seed rule. Per run, accuracy at 16,384 and at 32,768 tokens is compared per question with the paired bootstrap. Responses that loop in the continuation and responses that are still unfinished are counted separately. | Not preregistered; descriptive, no decision rule and no verdict changes. The models were trained on sequences of at most 16,384 tokens, so everything past that length is outside the training distribution. The sampler restarts at the cut point with the original seed, so a continuation is not the stream an uninterrupted generation of that length would have produced. |
