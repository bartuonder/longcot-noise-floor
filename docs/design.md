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
