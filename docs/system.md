# System measurements

No training run and no bf16 evaluation of the main runs uses code from `bench/`, `serve/` or
`src/kernels/`; the quantization measurements, which RQ5 of the study uses, run through
`serve/`. Every result row names its GPU type and pod. Tables go to
`results/system/`; the report includes the ones that exist.

| Table | Code | Job file |
|---|---|---|
| `throughput.csv` (packing, micro-batch size) | training logs | `scripts/make_jobs.py` (bench job) |
| `attention.csv` | `bench/attention.py` | `jobs/measure-single.yaml` |
| `compile.csv`, `profile_ops.csv` | `bench/compile.py` | `jobs/measure-single.yaml` |
| `kernel.csv` | `bench/kernel.py` | `jobs/measure-single.yaml` |
| `inference.csv` | `serve/throughput.py` | `jobs/measure-single.yaml` |
| `distributed.csv` | `bench/distributed.py` | `jobs/measure-distributed.yaml` |
| `distributed_p2p.csv` (post-hoc) | `bench/distributed.py` | `jobs/measure-distributed-p2p.yaml` |
| `quantization.csv` | `serve/quant_report.py` | `jobs/quant-{base,lora,full}.yaml`, `jobs/quant-kvcal.yaml` (post-hoc) |
| `kv_cache.csv` | `serve/kv_cache.py` | from the engine logs of any evaluation |

## Attention backends

One full fine-tuning step (forward and backward, no optimizer) on a single unpacked
sequence of 2k to 16k tokens, so that eager, SDPA and FlashAttention-2 do the same work.
Two warm-up steps, five timed ones; median and quartiles. Running out of memory is a result.

## torch.compile and the profiler

The backbone is compiled and fed the first packed micro-batches of training, whose lengths
differ from step to step. `graphs_later_steps` counts graphs compiled after the first step.
A third mode pads packed rows to a multiple of a bucket size. The profiler saves a Chrome
trace and the operators with the most self time.

## Fused linear and cross-entropy

`src/kernels/` holds a Triton kernel that computes the loss with an online softmax and
overwrites the logits with their gradient. It is a benchmark only: training uses the PyTorch
reference in `src/train/loss.py`. The benchmark compares full logits, that reference, the
kernel and Liger's `LigerFusedLinearCrossEntropyLoss`, with a trainable and a frozen head.
Memory is what is allocated above the inputs.

Liger 0.6.2 sizes its chunks as rows / ceil(vocabulary / hidden), rounded up to a power
of two, so with this model it processes on the order of a hundred chunks at every length
and trades time for memory. It also accumulates the head gradient in the weight's dtype
by default, where the reference and our kernel use fp32. Both are Liger's defaults and are
measured as they are.

Tests compare loss and gradients with the reference: 1e-5 relative in fp32 and 1e-2 in bf16.
Without a GPU they run in Triton's interpreter (Linux only).

## DDP and FSDP

Weak scaling of full fine-tuning on 1, 2 and 4 GPUs of one pod: every GPU processes three
micro-batches per step, and efficiency is throughput_N / (N x throughput_1). Gradients are
communicated once per step, after every micro-batch, or (DDP, as a baseline) never.
`nccl_share` is the device time of NCCL kernels relative to the step's wall time.
`nvidia-smi topo -m` and the NCCL variables are saved with the results.

A test checks that two processes give the loss and gradients of one. It runs on CPU with
gloo and again on the pod's GPUs. With gloo, FSDP's default averaging reduction returned the
sum, so the CPU path sums and divides explicitly; the GPU path keeps FSDP's defaults.

On the host of the reported run, peer-to-peer transfer between GPUs hung (the two-GPU test
timed out, as did a bare `all_reduce`), so the job ran with `NCCL_P2P_DISABLE=1` and GPU
traffic went through host memory. Its communication shares and efficiencies are those of
this setting and are probably worse than with working peer-to-peer transfer.

A rerun was attempted on 8 and 9 December on three further 4 x A40 machines (no GPU in
common). A start-up check copied a tensor from one GPU to another and compared the two; on
all three, the copy from GPU 0 to GPU 1 did not match the source. Each pod was deleted
before any measurement. The cause was not investigated.

The measurement was then repeated on 4 x A100-SXM4-80GB linked by NVLink, after the start-up
check also required peer access between all pairs and NCCL's peer-to-peer transport. No NCCL
variable was set. One 4 x A100 PCIe machine failed the check (no peer access). The results are
in `distributed_p2p.csv` with `topology_p2p.txt` and `nccl_env_p2p.json`. They were added
after the A40 table was seen and use another GPU, so the two do not compare row by row.

## Inference

HF `generate` with static batches against vLLM with the same number of requests in flight,
at concurrency 1, 8, 32 and 128. Both get the same prompts and the same requested length per
request (uniform between 64 and 1024 tokens); only requested tokens are counted.

KV cache bytes per token are 2 x layers x KV heads x head dimension x bytes. The computed
value matches the pool that vLLM reports to within 0.02%.

## Quantization

Base, one merged LoRA model and one full model (subset 1, seed 1), each served as bf16,
FP8 weights and activations (`FP8_DYNAMIC`), bf16 weights with an FP8 KV cache, and AWQ
4-bit. MATH-500 with 8 samples per question, paired with the bf16 evaluation on the same
GPU: each model has its own job, so its four schemes run on one pod. AWQ is calibrated on the first 256 traces of subset 1, truncated to 2048 tokens.

vLLM 0.11.0 does not support FP8 W8A8 on Ampere GPUs, so this job runs on an Ada or Hopper
card and not on the A40 used for training; its speeds are not comparable with the other
tables.

The FP8 KV cache is vLLM's `kv_cache_dtype="fp8"` with no scaling factor of our own; the
engine warns that accuracy may drop without a proper one, so its result describes this
setting and not FP8 caches in general.

`fp8kvcal` (post-hoc) keeps bf16 weights and the FP8 cache and takes one key and one value
scale per layer from llm-compressor, calibrated on the same traces as AWQ. vLLM 0.11.0 uses
its Triton backend for an FP8 cache on this card: it divides by the scales when writing but,
with an FP8 query, does not multiply them back when reading. `serve/kv_scales.py` multiplies
the softmax factor by the key scale and the attention output by the value scale. The query
itself is still quantized to FP8 without a scale, in `fp8kv` and `fp8kvcal` alike.

Every scheme runs with `gpu_memory_utilization` 0.85 and prefill steps of at most 2048
tokens: with vLLM's defaults the prompt log probabilities of the next paragraph run out of
memory on a 24 GiB card.

Teacher-forced negative log-likelihood by position in the response is measured on fixed
validation traces. It has no sampling noise, whereas accuracy differences of the expected
size may not be separable from it.
