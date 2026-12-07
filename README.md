# Long-CoT Degradation in Small Models

How much is seed noise, truncation, and adapter choice?

A controlled, multi-seed study of how long chain-of-thought fine-tuning affects
small instruction-tuned language models.

**Status:** in progress. No results are reported yet.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and make. Local work is CPU-only.

```
make setup
make lint test
```

## Layout

- `src/common/`: config loading, run metadata, logging and git guards
- `src/data/`: trace selection, contamination filter, subsets and tokenization
- `src/train/`: training loop, packing, checkpoints and model export
- `eval/`: verifier, benchmarks, generation, metrics, statistics and decision rules
- `bench/`, `src/kernels/`: training-side system measurements and the Triton kernel
- `serve/`: KV cache, inference throughput and quantization measurements
- `scripts/report/`, `paper/`: analysis tables, figures and the LaTeX report
- `scripts/publish.py`: model cards and the guarded Hugging Face upload
- `scripts/pod/`, `scripts/runpod/`: pod supervisor, launcher and cost ledger
- `scripts/storage.py`: private result repository with checksum verification
- `configs/`, `jobs/`: run configurations and pod job files
- `results/data/`: id lists and statistics of the training subsets
- `docs/`: preregistration, verification notes, deviations, design and system measurements
- `tests/`: CPU tests; tests marked `gpu` are skipped without CUDA

## License

MIT. See [LICENSE](LICENSE).
