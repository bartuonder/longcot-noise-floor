"""Linear head plus cross-entropy computed in chunks, so full logits never exist."""

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size):
        needs_hidden, needs_weight = ctx.needs_input_grad[:2]
        compute = weight.to(hidden.dtype)
        total = hidden.new_zeros((), dtype=torch.float32)
        hidden_grad = torch.empty_like(hidden) if needs_hidden else None
        weight_grad = torch.zeros_like(weight, dtype=torch.float32) if needs_weight else None
        for start in range(0, len(labels), chunk_size):
            part = slice(start, start + chunk_size)
            logits = (hidden[part] @ compute.T).float()
            target = labels[part].unsqueeze(1)
            log_probs = F.log_softmax(logits, dim=-1)
            total -= log_probs.gather(1, target).sum()
            if needs_hidden or needs_weight:
                # d(loss)/d(logits) = softmax - one_hot
                delta = log_probs.exp_().scatter_add_(1, target, -torch.ones_like(logits[:, :1]))
                delta = delta.to(compute.dtype)
                if needs_hidden:
                    hidden_grad[part] = delta @ compute
                if needs_weight:
                    weight_grad += (delta.T @ hidden[part]).float()
        ctx.hidden_grad, ctx.weight_grad = hidden_grad, weight_grad
        ctx.weight_dtype = weight.dtype
        return total

    @staticmethod
    def backward(ctx, grad_output):
        hidden_grad, weight_grad = ctx.hidden_grad, ctx.weight_grad
        if hidden_grad is not None:
            hidden_grad = hidden_grad * grad_output
        if weight_grad is not None:
            weight_grad = (weight_grad * grad_output).to(ctx.weight_dtype)
        return hidden_grad, weight_grad, None, None


def chunked_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    normalizer: int,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Summed cross-entropy over non-ignored positions, divided by `normalizer`.

    `hidden` is (..., H), `labels` is (...) and already shifted, `weight` is (V, H).
    """
    hidden = hidden.reshape(-1, hidden.shape[-1])
    labels = labels.reshape(-1)
    keep = labels != IGNORE_INDEX
    total = _ChunkedLinearCrossEntropy.apply(hidden[keep], weight, labels[keep], chunk_size)
    return total / normalizer
