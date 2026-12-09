"""Reference values from outside this study, quoted for context only."""

# MATH score of the instruction-tuned models in the Qwen2.5 technical report
# (arXiv:2412.15115, Table 10), under the protocol of that report, which is not ours.
REPORTED_MATH = {"0.5b": 34.4, "1.5b": 55.2}

# Sanity band for the base 0.5B accuracy on MATH-500 (points), preregistration v1.2.
# It was chosen after the first base evaluations were seen.
SANITY_BAND = (28.0, 36.0)
