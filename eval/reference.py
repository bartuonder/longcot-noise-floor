"""Reference values from outside this study, quoted for context only."""

# MATH score of the instruction-tuned models in the Qwen2.5 technical report
# (arXiv:2412.15115, Table 10), under the protocol of that report, which is not ours.
REPORTED_MATH = {"0.5b": 34.4, "1.5b": 55.2}

# Sanity band for the base 0.5B accuracy on MATH-500 (points), preregistration v1.2.
# It was chosen after the first base evaluations were seen.
SANITY_BAND = (28.0, 36.0)

# Numbers written in the text and in Table 2 of Luo et al. (arXiv:2506.07712, v2), read from the
# whole PDF on 2026-12-10 (docs/verification.md). Only values written there are listed. The text
# does not say which accuracy the first two are; that it is the mean over AIME24, AMC23 and
# MATH500 (the caption of their Figure 2) is our inference. They are written for Qwen2.5-0.5B
# (Table 1 of their Appendix A.1 names Qwen2.5-0.5B-Instruct), before training and after the
# whole dataset. Its value after 8k examples appears only in figures, so it is not here. The two
# last values are about other cases at 8k: the abstract writes that models "lose up to 75% of
# their original performance" in some settings without naming a model, and Section 2.3 writes that
# Gemma3-1B-it "falls to approximately 25% of its baseline" after 8k examples.
LUO_REPORTED = {
    "base_mean": 14.0,
    "mean_at_220k": 11.0,
    "epochs_8k": 4,
    "batch_size_8k": 8,
    "learning_rate": 5e-5,
    "abstract_loss_at_8k": 75.0,
    "gemma_share_of_baseline_at_8k": 25.0,
}
