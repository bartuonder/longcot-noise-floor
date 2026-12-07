# Design notes

- **Versions.** torch 2.8.0, transformers 4.55.2, vLLM 0.11.0, llm-compressor 0.7.1.
  One torch build serves all environments, quantized checkpoint formats match, and
  prebuilt FlashAttention wheels exist. Transitive packages are cut off at 2025-10-15.
- **Environments.** Three virtual environments (`train`, `vllm`, `quant`) under
  `/opt/venvs`, created by `docker/install_envs.sh`. The Dockerfile runs that script;
  pods can run it on a stock image and get the same locked packages.
- **Local work is CPU-only.** GPU tests are marked `gpu` and count as unverified
  until they pass on a pod.
- **CSV is the record.** Dashboards only mirror it; reported numbers come from
  `results/`.
- **Pods bootstrap from a stock image.** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`
  plus `docker/install_envs.sh`.
- **Results leave the pod before the pod does.** Outputs and the newest checkpoint
  go to a private Hugging Face repository and are compared with the server's
  checksums; only then does the pod delete itself. A timer in the start command
  fires after 1.25 times the approved hours: it deletes a verified pod and stops
  (keeping the volume disk) an unverified one. The home machine downloads from the
  repository.
- **Packing and micro-batch size** (A40, `results/system/throughput.csv`): packing is
  about 10% faster than padding for Full 0.5B; micro-batches above 16,384 tokens
  add at most 5%, so 16,384 is kept.
- **Analysis choices fixed before any trained model was evaluated:** the interval of
  `sigma_run / sigma_samp` is a chi-square interval with df = runs - 1, treating
  `sigma_samp` as known, unless the measured noise is used (`prereg.md`, v1.3);
  the analytic noise of a group is the mean over its runs.
- **Resume on GPU.** A run killed and resumed on an A40 is compared with an
  uninterrupted one at 1% relative tolerance, since GPU kernels need not be
  deterministic; on the tiny test model the losses were identical (2026-12-07).
