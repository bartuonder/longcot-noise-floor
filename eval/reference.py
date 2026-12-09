"""Reference values from outside this study, quoted for context only."""

# MATH score of the instruction-tuned models in the Qwen2.5 technical report
# (arXiv:2412.15115, Table 10), under the protocol of that report, which is not ours.
REPORTED_MATH = {"0.5b": 34.4, "1.5b": 55.2}

# Sanity band for the base 0.5B accuracy on MATH-500 (points), preregistration v1.2.
# It was chosen after the first base evaluations were seen.
SANITY_BAND = (28.0, 36.0)

# Numbers written in the text and in Table 2 of Luo et al. (arXiv:2506.07712, v2), read from the
# PDF on 2026-12-10 (docs/verification.md). Only values written there are listed. The accuracy of
# Qwen2.5-0.5B-Instruct is the mean over AIME24, AMC23 and MATH500 (Figure 2), before training
# and after 220k examples. Its value after 8k examples appears only in a figure, so it is not here.
LUO_REPORTED = {
    "base_mean": 14.0,
    "mean_at_220k": 11.0,
    "epochs_8k": 4,
    "batch_size_8k": 8,
    "learning_rate": 5e-5,
}
