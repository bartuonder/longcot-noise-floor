# Preregistration

Status: **approved on 2026-12-07**, tagged `prereg-v1`; amended three times the
same day (`prereg-v1.1` to `prereg-v1.3`, section 10). Training refuses to start unless
`prereg-v1` is an ancestor of `HEAD`. Nothing here changes after a trained model's
benchmark result has been seen; later choices go to `deviations.md` as post-hoc.

## 1. Scope

A small-scale, multi-seed replication of long chain-of-thought degradation
(Luo et al., arXiv:2506.07712) with three added questions (seed noise,
truncation, adapter choice), a serving cost measurement and one 1.5B check.
No new method is proposed.

## 2. Models and data

- Core model: `Qwen/Qwen2.5-0.5B-Instruct`; scale check: `Qwen/Qwen2.5-1.5B-Instruct`.
- Data: `open-r1/OpenR1-Math-220k`, config `all`. Revisions are in `verification.md`.
- Eligible trace: `correctness_math_verify` true, reasoning complete, finish
  reason `stop` or missing, and exactly one closing `</think>`.
- One eligible trace per problem, drawn with a fixed seed. Rows with the same
  normalized problem text are one problem.
- Length filter: drop examples whose prompt plus response exceeds 16,384 tokens.
- Contamination filter, applied before sampling, against all three benchmarks on
  normalized text: drop on exact match, word 5-gram Jaccard similarity >= 0.5, or
  character similarity ratio >= 0.9.
- Three disjoint subsets of 8,000 examples and a disjoint validation set of 200.

## 3. Prompt, loss and answer extraction

- Qwen2.5 chat template with its default system prompt. User turn: the problem,
  two newlines, `Please reason step by step, and put your final answer within \boxed{}.`
- Training target: the trace as stored, including its think tags, then `<|im_end|>`.
- Loss: assistant tokens only, averaged over all assistant tokens of the global batch.
- Extraction: after a closing `</think>`, the last `\boxed{}` that follows it; an
  opened but unclosed think block is wrong; without think tags, the last
  `\boxed{}` in the text. A lenient rule (last box anywhere) is reported as a
  sensitivity analysis only.
- A response is unfinished only if it has no end token. An unclosed think block
  that ends with an end token is finished wrong.
- Grading: Math-Verify with a per-item timeout. Unparsable gold answers are
  counted and reported.

## 4. Training

| | Full fine-tuning | LoRA |
| --- | --- | --- |
| Learning rate | 5e-5 | 1e-4 or 2e-4, see below |
| Trainable | all weights, fp32, tied embeddings kept | rank 64, alpha 128, dropout 0, q/k/v/o/gate/up/down |
| Frozen base | none | bf16 |

Common: AdamW (betas 0.9/0.999, eps 1e-8, weight decay 0), gradient clip 1.0,
cosine schedule with 5% warmup, 4 epochs, global batch 8, bf16 autocast,
maximum length 16,384.

LoRA learning rate: two runs of 150 steps each (the first 150 steps of the full
schedule, subset 1). The lower validation loss wins; a difference under 0.5% picks
1e-4. The same value is used for every LoRA run, 1.5B included. Benchmarks are
never used to choose any setting.

Seeds: the subset seed picks the data; the training seed sets data order, and for
LoRA also adapter initialization (the two are not separated).

## 5. Run set

| Set | Runs |
| --- | --- |
| 0.5B Full | 3 subsets x 2 training seeds, plus a repeat of subset 1 / seed 1 |
| 0.5B LoRA | 3 subsets x 2 training seeds, plus a repeat of subset 1 / seed 1 |
| 1.5B LoRA | subset 1 / seed 1 |
| Untrained | 0.5B and 1.5B base evaluation |

All training runs use one GPU type, one GPU each. A run lost to infrastructure is
resumed from its checkpoint. A run that diverges is reported as diverged and is
not silently replaced.

## 6. Evaluation

- Benchmarks: MATH-500 (k=4), AMC23 (k=8), AIME24 (k=8).
- Sampling: temperature 0.6, top-p 0.95, no top-k, repetition penalty 1.0,
  16,384 new tokens. Each sample's seed is derived from model, benchmark,
  question and sample index, and recorded.
- **Primary metric: MATH-500 avg@4.** Secondary: unweighted mean of the three
  benchmarks, for comparison with the paper only. AMC23 and AIME24 are
  descriptive and enter no decision rule.
- Also reported: response length, unfinished rate (no end token within 16,384),
  loop rate, accuracy@budget for B in {1k, 2k, 4k, 8k, 16k} (finished within B
  tokens and correct), generated tokens per correct answer (all samples counted).
- Loop: within the last 1,024 tokens, a block of 8 to 200 tokens repeated at
  least 4 times in a row.
- Each response is one of: finished correct, finished wrong, unfinished looping,
  unfinished not looping.

## 7. Statistics

- Delta = accuracy(trained) - accuracy(base), in percentage points.
- Per run: question-level paired bootstrap, 10,000 resamples, seed 0, 95%
  percentile interval.
- Across runs: mean with a t interval, df = runs - 1.
- Smallest effect of interest: 2 points on MATH-500.
- Sampling noise `sigma_samp`: from the within-question variance of the k samples,
  p(1-p)/(k-1) summed over questions and divided by N^2. Checked against 3
  independent re-evaluations of the base model and of Full subset 1 / seed 1.
- Variance components (subset, training seed, residual), separately for Full and
  LoRA, by moments and REML with parametric bootstrap intervals, net of sampling
  noise. Non-determinism: max(0, d^2/2 - sigma_samp^2), where d is the accuracy
  difference of the repeat pair (df = 1; includes host differences).
- Few degrees of freedom make these descriptive. No p-values drive any decision.

## 8. Questions, hypotheses and decision rules

**RQ1. Does 8k long-CoT SFT push 0.5B below base?** Confirmatory set: the six
Full runs (repeat excluded); LoRA is secondary.
A run counts if (a) the 95% interval of Delta lies below 0, (b) its mean response
length exceeds the base model's, and (c) the interval of the increase in
unfinished rate lies above 0.
Supported: at least 5 of 6 runs count. Partly: 3 or 4. Otherwise not supported,
meaning no degradation was seen in this setup, not that the paper is refuted.

**RQ2. Is run-to-run variation larger than sampling noise, and can a single run
reverse a comparison?** `sigma_run` is the standard deviation of the six runs of
one type. Reversal rate: share of run pairs whose difference has the opposite
sign to the difference of group means, for LoRA vs Full (matched pairs, and all
pairs), subset vs subset within a type, and trained vs base.
Supported: the interval of `sigma_run / sigma_samp` lies above 1 for at least one
run type and some comparison has a reversal rate above 0. Partly: only one of the
two holds. Otherwise not supported: single runs were adequate at this scale.

**RQ3. Does LoRA degrade less than Full?** Six pairs matched on subset and seed.
Supported: mean (LoRA - Full) of at least 2 points with the 95% t interval above 0.
Otherwise not supported. Always reported with how much LoRA learned (length
shift, final training and validation loss); less damage from learning less is not
read as robustness. Learning rate and rank differ from Full and are confounds.

**RQ4. How much of the loss is truncation?** Only Full runs with Delta <= -2 points
enter. With L = base accuracy - trained accuracy and U = rate of responses that
are unfinished and not correct:

truncation share = (U trained - U base) / L

The share is the ratio of the means over the entering runs, with a 95% paired
bootstrap interval over questions; per-run shares are reported too.
Truncation-dominated: the lower bound is at least 0.5. Reasoning-dominated: the
upper bound is below 0.5. Otherwise mixed. If no Full run enters, RQ4 is not
evaluated. The curve Gap(B) = base acc@B - trained acc@B is descriptive only.

**RQ5. What does a correct answer cost, and does quantization hurt long answers
more?** (a) Tokens per correct answer is higher for trained models than for base.
(b) For base, one LoRA and one Full model (subset 1 / seed 1), under FP8 weights,
FP8 KV cache and AWQ, compare Delta(quantized - bf16) between the longest and
shortest length terciles (terciles fixed by bf16 lengths). Supported if the
long-minus-short interval lies below 0. Teacher-forced NLL by token position on
validation traces is reported alongside. A null result is reported as below the
noise floor of this measurement.

**RQ6 (exploratory, n=1). Is the effect smaller at 1.5B?** "Appears" if the
interval of Delta lies below 0. "Smaller" if |Delta 1.5B| is below |Delta| of
0.5B LoRA subset 1 / seed 1 and the difference exceeds the LoRA `sigma_run`.

## 9. Priority if time or budget runs short

RQ1, RQ2, RQ4, then RQ3, then RQ5 and multi-GPU, then RQ6.

## 10. Addenda

**v1.1, 2026-12-07, before any training or evaluation.** The eligible-trace rule
required finish reason `stop`. The field turned out to be empty in 209,896 of the
225,129 rows of config `all`, leaving 15,174 usable problems, too few for the
preregistered subsets. The rule now accepts a missing finish reason (`length` is
still rejected) and asks for exactly one closing `</think>` instead. Section 2 also
states that repeated problems are merged (190,300 distinct ids in 225,129 rows).

**v1.2, 2026-12-07, after the base evaluation.** Sanity band: base 0.5B MATH-500
avg@4 between 28 and 36 points. The band was chosen after seeing the result (30.8
with base seed 0, 32.35 with base seed 1), around the published 31.9 and 34.4 (see
`verification.md`). A base 0.5B evaluation outside the band stops the work until
the evaluation setup is explained. No trained model had been evaluated at this
point; the only training was 40-step throughput runs.

**v1.3, 2026-12-07, before any evaluation of a trained model.** Four MATH-500
evaluations of the base 0.5B model with base seeds 0 to 3 gave 30.8, 32.35, 29.95
and 33.55. Their standard deviation, 1.60 points, is 2.2 times the analytic
sampling noise of section 7 (0.73), and more than exchanging samples between the
four evaluations produces (permutation p = 0.002, `eval.stats.exchange_test`).
Grading was consistent across them; the cause is unknown. Therefore:

- Measured noise is the pooled variance of the accuracy over re-evaluations of the
  same model: base 0.5B (4 evaluations) and Full subset 1 / seed 1 (4 evaluations),
  6 degrees of freedom. If the second set is missing, the first is used alone.
- `sigma_samp` in RQ2, in the variance components and in the non-determinism
  estimate is the larger of the analytic and the measured value. Both are reported.
- When the measured value is used, the interval of `sigma_run / sigma_samp` comes
  from the F distribution (5 and 6 degrees of freedom) instead of the chi-square
  with a known denominator.
- The decision rules are otherwise unchanged. The question-level bootstrap
  intervals (per-run Delta, RQ1, RQ4) do not contain this variation between
  evaluations, and the report says so.
