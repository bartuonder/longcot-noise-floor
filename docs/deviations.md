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

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-07 | `prereg-v1.1`: a missing finish reason is accepted; one closing `</think>` required. | The field is empty in 93% of rows. Made before any training or evaluation. |

## Compute

| Date | Rule | Effect on results |
| --- | --- | --- |
| 2026-12-07 | Training, evaluation and measurements run only on rented GPUs. A local consumer GPU may run short tests and debugging with small models. | None: no number from the local GPU enters a result, a table or the report. |
| 2026-12-08 | The `full-d1-t1` pod reached its 9.75 h limit during the third repeated MATH-500 evaluation; the job time estimate was too low and the logs show no error. The files were uploaded from the stopped pod's disk, and a second A40 pod finished the repeat: 573 of 2000 samples kept, the other 1427 sampled under the same per-sample seed rule. | Training, main evaluation and repeats 1-2 are unaffected. The evaluation code is unchanged. `replicate-3` metadata and timing describe the second pod only. |
