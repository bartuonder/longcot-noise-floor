"""Chunked linear + cross-entropy with a Triton softmax kernel.

Per chunk the logits come from one matrix product. The kernel computes the loss
with an online softmax and overwrites the logits with d(loss)/d(logits), so no
second logits-sized buffer exists. Same contract as `src.train.loss`, which is
the reference and what the training runs use.
"""

import torch
import triton
import triton.language as tl

from src.train.loss import IGNORE_INDEX

# Largest number of logits a program holds in registers at once.
MAX_BLOCK = 16384


@triton.jit
def _softmax_cross_entropy_kernel(
    logits_ptr,
    row_stride,
    labels_ptr,
    loss_ptr,
    n_cols,
    ignore_index,
    BLOCK: tl.constexpr,  # noqa: N803 - Triton names compile-time constants in capitals
):
    """One program per row: write the loss, turn the logits into their gradient."""
    row = tl.program_id(0).to(tl.int64)
    base = logits_ptr + row * row_stride
    label = tl.load(labels_ptr + row)
    if label == ignore_index:
        for start in range(0, n_cols, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            zeros = tl.zeros([BLOCK], dtype=tl.float32).to(base.dtype.element_ty)
            tl.store(base + offsets, zeros, mask=offsets < n_cols)
        tl.store(loss_ptr + row, 0.0)
        return

    # Online softmax: the running sum is rescaled whenever the maximum grows.
    maximum = -float("inf")
    total = 0.0
    for start in range(0, n_cols, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        x = tl.load(base + offsets, mask=offsets < n_cols, other=-float("inf")).to(tl.float32)
        new_maximum = tl.maximum(maximum, tl.max(x, axis=0))
        total = total * tl.exp(maximum - new_maximum) + tl.sum(tl.exp(x - new_maximum), axis=0)
        maximum = new_maximum

    target = tl.load(base + label).to(tl.float32)
    tl.store(loss_ptr + row, maximum + tl.log(total) - target)

    for start in range(0, n_cols, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_cols
        x = tl.load(base + offsets, mask=mask, other=-float("inf")).to(tl.float32)
        gradient = tl.exp(x - maximum) / total
        gradient = tl.where(offsets == label, gradient - 1.0, gradient)
        tl.store(base + offsets, gradient.to(base.dtype.element_ty), mask=mask)


def softmax_cross_entropy_(
    logits: torch.Tensor, labels: torch.Tensor, losses: torch.Tensor, *, max_block: int = MAX_BLOCK
) -> None:
    """Fill `losses` (N,) and replace `logits` (N, V) by the gradient of their sum."""
    rows, columns = logits.shape
    if rows == 0:
        return
    block = min(triton.next_power_of_2(columns), max_block)
    _softmax_cross_entropy_kernel[(rows,)](
        logits,
        logits.stride(0),
        labels,
        losses,
        columns,
        IGNORE_INDEX,
        BLOCK=block,
        num_warps=16,
    )


class _FusedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size, max_block):
        needs_hidden, needs_weight = ctx.needs_input_grad[:2]
        compute = weight.to(hidden.dtype)
        losses = torch.zeros(len(labels), dtype=torch.float32, device=hidden.device)
        hidden_grad = torch.empty_like(hidden) if needs_hidden else None
        weight_grad = torch.zeros_like(weight, dtype=torch.float32) if needs_weight else None
        for start in range(0, len(labels), chunk_size):
            part = slice(start, start + chunk_size)
            logits = (hidden[part] @ compute.T).contiguous()
            softmax_cross_entropy_(
                logits, labels[part].contiguous(), losses[part], max_block=max_block
            )
            if needs_hidden:
                hidden_grad[part] = logits @ compute
            if needs_weight:
                weight_grad += (logits.T @ hidden[part]).float()
        ctx.hidden_grad, ctx.weight_grad = hidden_grad, weight_grad
        ctx.weight_dtype = weight.dtype
        return losses.sum()

    @staticmethod
    def backward(ctx, grad_output):
        hidden_grad, weight_grad = ctx.hidden_grad, ctx.weight_grad
        if hidden_grad is not None:
            hidden_grad = hidden_grad * grad_output
        if weight_grad is not None:
            weight_grad = (weight_grad * grad_output).to(ctx.weight_dtype)
        return hidden_grad, weight_grad, None, None, None


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    normalizer: int,
    chunk_size: int = 1024,
    max_block: int = MAX_BLOCK,
) -> torch.Tensor:
    """Summed cross-entropy over non-ignored positions, divided by `normalizer`."""
    hidden = hidden.reshape(-1, hidden.shape[-1])
    labels = labels.reshape(-1)
    total = _FusedLinearCrossEntropy.apply(hidden, weight, labels, chunk_size, max_block)
    return total / normalizer
