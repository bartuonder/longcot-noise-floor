# Design notes

- **Versions.** torch 2.8.0, transformers 4.55.2, vLLM 0.11.0, llm-compressor 0.7.1.
  One torch build serves all environments, quantized checkpoint formats match, and
  prebuilt FlashAttention wheels exist. Transitive packages are cut off at 2025-10-15.
- **Image.** One image, three virtual environments (`train`, `vllm`, `quant`) under
  `/opt/venvs`, installed in one layer so shared files are hardlinked.
- **Local work is CPU-only.** GPU tests are marked `gpu` and count as unverified
  until they pass on a pod.
- **CSV is the record.** Dashboards only mirror it; reported numbers come from
  `results/`.
