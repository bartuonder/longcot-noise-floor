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

- `src/common/`: config loading, run metadata, logging and file helpers
- `tests/`: CPU tests; tests marked `gpu` are skipped without CUDA

## License

MIT. See [LICENSE](LICENSE).
