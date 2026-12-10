# Verification log

Facts checked against primary sources. Entries are of 2026-12-07 unless a heading or the entry
gives another date.

## Through the Valley (the replicated study)

Source: <https://arxiv.org/abs/2506.07712> (v2, 1 Oct 2025), PDF read in full.

| Item | Result |
| --- | --- |
| Venue | Reported as EMNLP 2025 main, pp. 4972-4992. UNVERIFIED: the arXiv PDF does not state it. |
| Models | Nine instruct models including Qwen2.5-0.5B and 1.5B. Full-parameter SFT only. |
| Table 2, 8k row | 4 epochs, batch 8, lr 5e-5, AdamW, cosine, warmup 0.05, bf16, max length 16384. |
| Batch size scope | Not stated whether per device or global (8 x H100 were used). |
| Not specified | Weight decay, betas, gradient clipping, master weight precision, prompt text, repetition penalty, top-k. |
| Data | OpenR1-Math-220k (about 225k problems), one correct trace per problem, traces over 16,384 tokens removed (<1%). |
| Evaluation | AIME24, AMC23, MATH500; T=0.6, top-p 0.95; k=8/8/4; 16,384 tokens; avg@k. Uses Qwen2.5-Math and UltraEval. |
| Length claim | Section 2.3, Figures 1, 2 and 11 (mean tokens over 4,000 MATH500 responses). |
| Seeds or variance | No multi-seed runs, error bars or variance reported anywhere, appendices included. |

Values read from Figures 1 and 11 (plot reading, about 0.2 points of precision):

| Qwen2.5-0.5B-Instruct | base | 8k | 220k |
| --- | --- | --- | --- |
| Mean of three benchmarks (%) | 14.4 | 7.3 | 12.9 |
| MATH500 (%) | 31.9 | 14.5 | 25.7 |
| AMC23 (%) | 11.2 | 6.9 | 12.5 |
| AIME24 (%) | 0.0 | 0.4 | 0.4 |
| MATH500 response length (k tokens) | about 0.9 | about 9.0 | about 9.4 |

For Qwen2.5-1.5B-Instruct, MATH500 reads 53.2 (base) and 41.4 (8k).

Inconsistency: the text says 0.5B ends at 11% after 220k examples, while Figure 1
shows about 12.9%. Superseded on 2026-12-10: the paper quotes only written numbers and no plot
reading (see "Through the Valley, numbers written in the text" below).

## Related work

| Source | Verified claim |
| --- | --- |
| Hochlehnert et al., COLM 2025, <https://arxiv.org/abs/2504.07086> | Math reasoning scores are sensitive to sampling seed, decoding parameters, prompt format and hardware. Pass@1 swings are largest on AIME24 (30 items) and AMC23 (40 items). Variance is over evaluation runs, not training runs. |
| Dodge et al., 2020, <https://arxiv.org/abs/2002.06305> | In BERT fine-tuning, weight initialization and data order contribute comparably to out-of-sample variance. |
| Hsu et al., <https://arxiv.org/abs/2410.10989> | Liger kernels report on average 20% higher throughput and 60% less GPU memory across popular LLMs. The text read gives no separate figure for fused linear cross-entropy. |

## Models

Source: Hugging Face `config.json`, `generation_config.json` and model metadata.

| | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct |
| --- | --- | --- |
| Revision | `7ae557604adf67be50417f59c2c2f167def9a775` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| License | Apache-2.0 | Apache-2.0 |
| Layers / hidden / intermediate | 24 / 896 / 4864 | 28 / 1536 / 8960 |
| Attention / KV heads, head dim | 14 / 2, 64 (hidden / heads) | 12 / 2, 128 (hidden / heads) |
| Vocabulary, tied embeddings | 151936, yes | 151936, yes |

Both ship `repetition_penalty=1.1`, `top_k=20`, `temperature=0.7`, `top_p=0.8` as
generation defaults. Inference must override all four.

Reported MATH scores of the base instruct models (Qwen2.5 technical report,
<https://arxiv.org/abs/2412.15115>, Table 10): 34.4 (0.5B) and 55.2 (1.5B). The
protocol differs from MATH-500 avg@4.

These two scores were read from Table 10 of the report's PDF on 2026-12-09. The
table gives no sampling settings or prompt, so the scores are context for our MATH-500 base
accuracies, not a check of them; the sanity band of preregistration v1.2 is post-hoc.

## Datasets

| Dataset | Revision | Size | License |
| --- | --- | --- | --- |
| `open-r1/OpenR1-Math-220k` | `e4e141ec9dea9f8326f4d347be56105859b2bd68` | default 93,733; extended 131,396; all 225,129 | Apache-2.0 |
| `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | 500 | none on card; upstream `hendrycks/math` is MIT |
| `math-ai/amc23` | `80815d37005feb82cd7f8fbc6901d5d3eff43057` | 40 | none stated |
| `math-ai/aime24` | `83a7f387baaa524a8bda0022eac0541582297103` | 30 | Apache-2.0 (card) |

The paper links `AI-MO/aimo-validation-amc` and `-aime`, which are larger
multi-year sets; the 40 and 30 item subsets above are used instead.
Released generations will carry question ids, not benchmark text.

Schema of config `all` (all 20 shards read): `finish_reasons` is null in 209,896
of 225,129 rows; there are 190,300 distinct `uuid` values; 196,281 rows have a
trace meeting the `prereg-v1.1` rule.

Subset build (2026-12-07, `results/data/summary.json`): 162,212 distinct problems
have an eligible trace; 4 match a benchmark problem and are removed. Of the 24,406
examples tokenized to fill the subsets, 206 (0.84%) exceed 16,384 tokens (prompt
plus trace), consistent with the paper's "less than 1%". Median length of subset 1
is 3,398 tokens, 95th percentile 11,491; one epoch is about 35.2 M tokens.

## Quantization tools

| Item | Result |
| --- | --- |
| AutoAWQ | Archived and officially deprecated (<https://github.com/casper-hansen/AutoAWQ>). |
| llm-compressor 0.7.1 | Supports AWQ; shares `compressed-tensors==0.11.0` with vLLM 0.11.0. |

## RunPod

Sources: <https://docs.runpod.io> (REST v2 reference, pods, storage, billing).

| Item | Result |
| --- | --- |
| API | `https://api.runpod.io/v2`, bearer token. REST v1 is retired. |
| Pods | `POST /pods`, `GET /pods`, `POST /pods/{id}/action`, `DELETE /pods/{id}`. |
| Prices | `GET /catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE`. |
| Self-termination | `RUNPOD_POD_ID` and a pod-scoped `RUNPOD_API_KEY` are injected. What that key may do is not documented, so it must be tested. |
| Network volume | $0.07 per GB-month (first TB), bound to one data center, Secure Cloud only, concurrent writers may corrupt data. |
| Spot pods | No interruptible option in API v2. |
| Registry | Private images use a stored registry credential id. |
| Account | Hourly spend limit 80 USD (`GET /account/limits`). No documented pod or GPU count limit. Auto-reload is a console-only setting. |

## Timing of the preregistration tags (2026-12-10)

| Tag | Type | Commit date (UTC+3) |
| --- | --- | --- |
| `prereg-v1` | annotated | 2026-12-07 16:19 |
| `prereg-v1.1` | annotated | 2026-12-07 16:44 |
| `prereg-v1.2` | lightweight | 2026-12-07 19:19 |
| `prereg-v1.3` | lightweight | 2026-12-07 20:49 |
| `train-v1` | lightweight | 2026-12-07 20:28 |

All five tags are present on `origin` (`git ls-remote --tags origin`). TODO: the times at
which the tags were pushed to GitHub are not retrieved. The GitHub CLI is not installed here and no API
token is available to the session, and the repository is private, so the push events cannot be
read. A lightweight tag has no date of its own: the dates above are commit dates, which the author
controls. The order of the tags and the first training start (2026-12-07 20:49:47 UTC+3 for
`lora-d1-t1`, 40 seconds after the commit of `prereg-v1.3`) comes from the repository and the run metadata only.

## Liger kernel source (2026-12-10)

Source: the wheel of `liger-kernel` 0.6.2 from PyPI (sha256 `303b9bbf5c10f9289c3139afb41e4d989e8c809516624a106b89b064163d971d`), file `liger_kernel/ops/fused_linear_cross_entropy.py`.

| Item | Result |
| --- | --- |
| Chunk size | `inc_factor = cdiv(V, H)`, `chunk_size = next_power_of_2(cdiv(BT, inc_factor))`, `num_chunks = cdiv(BT, chunk_size)`; matches `scripts.report.system.liger_chunks`. |
| Head gradient | `grad_weight += mm(grad_logits_chunk.t(), input_chunk).float()` inside the loop over chunks, so each chunk updates the whole weight gradient; the accumulator has the weight dtype unless `accum_dtype` is given. |
| Comparison with the naive loss | Read from `results/system/kernel.csv` by `scripts.report.system.liger_versus_naive`, rebuilt independently in `scripts.audit_numbers`. |

## Through the Valley, numbers written in the text (2026-12-10)

Source: <https://arxiv.org/pdf/2506.07712v2>, the whole PDF (21 pages, text, appendix and the text inside the figures) read on 2026-12-10. Values are used only when they are written; none is read from a figure. Figures 1, 2, 7 and 11 are curves with axis ticks only; there is no results table in the paper (Table 1 lists the models, Table 2 the SFT hyperparameters, Table 3 the RL hyperparameters).

| Item | Result |
| --- | --- |
| Written, Qwen2.5-0.5B, before and after the whole dataset | Section 2.3 (Results, paragraph on recovery with more data), page 4, body text: "Despite full exposure to 220k training examples, Qwen2.5-0.5B and Gemma-3-1B fail to reach their original baselines, with final accuracies dropping from 14% to 11% and from 24% to 15%, respectively." The sentence does not name the metric. The caption of Figure 2 (page 3) reads "Accuracy is averaged across AIME24, AMC23, and MATH500"; Section 2.2 says "For each benchmark, we report the average accuracy computed over k responses (avg@k)" and does not say how the three are combined. That the two numbers are the unweighted mean of the three benchmarks is our inference, not a statement of the paper. |
| Model name | Appendix A.1, Table 1: "Qwen2.5-0.5B-Instruct" (and the other four Qwen2.5 sizes with "-Instruct"). The titles of Figures 1, 2, 5 and 7 read Qwen2.5-0.5B-Instruct. Section 2.2 ("Models") says "nine instruct-tuned models" and writes "Qwen-2.5 (0.5B, 1.5B, 3B, 7B, 14B)" without the suffix; Section 2.3 writes Qwen2.5-0.5B. Section 4.1 writes "Qwen2.5-{0.5B, 1B, 3B}-Instruct": there is no 1B Qwen model in Section 2.2 or Table 1, and the titles of the panels of Figure 7 read 0.5B, 1.5B and 3B, so the 1B is a slip for 1.5B. |
| Not written | A number for Qwen2.5-0.5B after 8k examples: it appears only in curves (Figures 1, 2, 7 and the per-benchmark Figure 11 of Appendix B.1, which has no table). Nothing to quote. |
| Written, about 8k, no model named | Abstract: "In some settings, models trained on only 8k long CoT examples lose up to 75% of their original performance before fine-tuning." No model or size is named there. Section 2.3, page 3: "the accuracy of Gemma3-1B-it falls to approximately 25% of its baseline after training on just 8k long CoT examples", which is a loss of about 75%; the abstract does not say that this is the case it means. Qwen2.5-14B-Instruct "suffers a drop from 50% to 45%". Other 75% in the paper: the reflection ratio of Section 3.2, not an accuracy. |
| Written, 8k setting | Appendix A.2, Table 2: 4 epochs, batch size 8, learning rate 5e-5, AdamW, cosine schedule, warmup 0.05, maximum length 16384, bfloat16. These equal our full fine-tuning settings. |
| Written, protocol | Generation capped at 16,384 tokens, temperature 0.6, top-p 0.95, k = 8 for AIME24 and AMC23 and 4 for MATH500 (Section 2.2). SFT with LLaMA-Factory; evaluation with the official Qwen2.5-Math repository and UltraEval (Appendix A.2). The subsets of 8k to 220k are "of increasing size"; the paper does not say whether they are nested. |
| Plot readings above | The 220k plot reading of the mean of three benchmarks (12.9) does not agree with the written 11%, so the plot readings are not used in the paper. |

## References added in v1.1 (2026-12-10)

Checked on 2026-12-10 against the arXiv API (`export.arxiv.org/api/query?id_list=...`): title, authors, first submission date and abstract.

| Key | arXiv | Title and first version | What the abstract says (used in Related work) |
| --- | --- | --- | --- |
| `biderman2024lora` | 2405.09673 | LoRA Learns Less and Forgets Less, 2024-05-15 | LoRA vs full fine-tuning on programming and mathematics; LoRA underperforms full fine-tuning in standard low-rank settings but better maintains the base model's performance outside the target domain. |
| `bouthillier2021variance` | 2103.03098 | Accounting for Variance in Machine Learning Benchmarks, 2021-03-01 | Variance from data sampling, initialization and hyperparameter choice; recommendations for comparisons, several trials. |
| `muennighoff2025s1` | 2501.19393 | s1: Simple Test-Time Scaling, 2025-01-31 | A small curated set of questions with reasoning traces, selected by difficulty, diversity and quality; Qwen2.5-32B-Instruct fine-tuned on it. |
| `ye2025limo` | 2502.03387 | LIMO: Less is More for Reasoning, 2025-02-05 | Mathematical reasoning from few, strategically designed examples by supervised fine-tuning. |

The arXiv comments state a venue for three of them (TMLR 2024 for Biderman et al., COLM 2025 for Ye et al., "submitted to MLSys 2021" for Bouthillier et al.). The venues were not confirmed in a second source, and an attempt to read DBLP failed, so the entries cite the arXiv preprints only. The model size of LIMO is not in its abstract and is not used in the text.

