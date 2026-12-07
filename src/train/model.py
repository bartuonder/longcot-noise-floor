"""Model construction for full fine-tuning and LoRA, and the packed forward pass."""

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, PreTrainedModel

from src.train.config import TrainConfig
from src.train.data import MicroBatch, block_diagonal_mask


def load_base(config: TrainConfig, device: torch.device) -> PreTrainedModel:
    # Full fine-tuning keeps fp32 master weights; LoRA freezes a bf16 base.
    dtype = torch.float32 if config.method == "full" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        config.model,
        revision=config.model_revision,
        torch_dtype=dtype,
        attn_implementation=config.attention,
    )
    return model.to(device)


def prepare_model(model: PreTrainedModel, config: TrainConfig) -> nn.Module:
    """Attach adapters if requested and set up gradient checkpointing."""
    model.config.use_cache = False
    if config.method == "lora":
        # Adapter initialization is the only draw from the training seed here.
        torch.manual_seed(config.seed)
        settings = config.lora
        model = get_peft_model(
            model,
            LoraConfig(
                r=settings.rank,
                lora_alpha=settings.alpha,
                lora_dropout=settings.dropout,
                target_modules=list(settings.target_modules),
                task_type="CAUSAL_LM",
            ),
        )
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if config.method == "lora":
            model.enable_input_require_grads()
    return model.train()


def causal_lm(model: nn.Module) -> PreTrainedModel:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def trainable_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(name, p) for name, p in model.named_parameters() if p.requires_grad]


def hidden_states(model: nn.Module, batch: MicroBatch) -> torch.Tensor:
    """Run the backbone only; the head is applied by the chunked loss."""
    inner = causal_lm(model)
    mask = batch.attention_mask
    attention = inner.config._attn_implementation
    if mask is None and attention != "flash_attention_2":
        # Without varlen kernels, sequence isolation needs an explicit mask.
        if attention != "sdpa":
            raise ValueError(f"packed batches are not supported with {attention} attention")
        mask = block_diagonal_mask(batch.position_ids)
    return inner.model(
        input_ids=batch.input_ids,
        position_ids=batch.position_ids,
        attention_mask=mask,
        use_cache=False,
    ).last_hidden_state
