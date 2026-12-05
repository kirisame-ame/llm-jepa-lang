"""Shared model, tokenization, JEPA-loss, collation, and evaluation helpers for Kaggle."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Trainer

from .tokenization import encode_record, unwrap_token_ids


PRED_TOKEN = "<|predictor_1|>"


def build_qwen3_lora_model(
    model_name: str,
    use_jepa: bool,
    predictor_token: str = PRED_TOKEN,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
):
    """Load Qwen3.5-0.8B with the shared LoRA setup used by both experiments."""
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3.5 LoRA training requires a CUDA device.")
    device_index = torch.cuda.current_device()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("The tokenizer must define an EOS token to use for padding.")
        tokenizer.pad_token = tokenizer.eos_token

    predictor_token_id = None
    if use_jepa:
        if predictor_token not in tokenizer.get_vocab():
            tokenizer.add_special_tokens(
                {"additional_special_tokens": [predictor_token]}
            )
        predictor_token_id = tokenizer.convert_tokens_to_ids(predictor_token)

    compute_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    )
    model = Qwen3_5ForCausalLM.from_pretrained(
        model_name,
        dtype=compute_dtype,
        device_map={"": device_index},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))

    lora_kwargs = {}
    if use_jepa:
        embedding_module = model.get_input_embeddings()
        embedding_name = next(
            (
                name
                for name, module in model.named_modules()
                if module is embedding_module
            ),
            None,
        )
        if embedding_name is None:
            raise RuntimeError(
                "Could not identify the input embedding module for the predictor token."
            )
        lora_kwargs["trainable_token_indices"] = {
            embedding_name: [predictor_token_id]
        }

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules="all-linear",
        **lora_kwargs,
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    return tokenizer, model, compute_dtype, predictor_token_id


def collate_batch(
    examples: list[dict[str, list[int]]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    """Dynamically right-pad the main sequence and any JEPA views in one batch."""
    input_id_keys = [
        key for key in examples[0] if key.endswith("input_ids")
    ]
    padded_length = max(
        len(example[key]) for example in examples for key in input_id_keys
    )
    batch = {}
    for key in examples[0]:
        if key == "labels":
            pad_value = -100
        elif key.endswith("input_ids"):
            pad_value = pad_token_id
        else:
            pad_value = 0
        values = []
        for example in examples:
            sequence = list(example[key])
            values.append(sequence + [pad_value] * (padded_length - len(sequence)))
        batch[key] = torch.tensor(values, dtype=torch.long)
    return batch


class JEPATrainer(Trainer):
    """Add cosine distance between the source PRED state and target-view state."""

    loss_is_scaled_for_ga = False

    def __init__(self, *args, lbd: float = 0.1, **kwargs):
        self.lbd = lbd
        self._loss_sums = {}
        super().__init__(*args, **kwargs)

    def _take_loss_metrics(self, phase, prefix):
        totals = self._loss_sums.pop(phase, None)
        if totals is None:
            return {}
        lm, jepa, count = self.accelerator.reduce(totals, reduction="sum").tolist()
        return {f"{prefix}lm_loss": lm / count, f"{prefix}jepa_loss": jepa / count}

    def log(self, logs, *args, **kwargs):
        if "loss" in logs:
            logs = {**logs, **self._take_loss_metrics("train", "")}
        return super().log(logs, *args, **kwargs)

    def evaluation_loop(self, dataloader, description, prediction_loss_only=None,
                        ignore_keys=None, metric_key_prefix="eval"):
        self._loss_sums.pop("eval", None)
        try:
            output = super().evaluation_loop(
                dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix
            )
            output.metrics.update(self._take_loss_metrics("eval", metric_key_prefix + "_"))
            return output
        finally:
            self._loss_sums.pop("eval", None)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        batch_size = inputs["input_ids"].shape[0]
        main_ids = inputs["input_ids"]
        source_ids = inputs["source_input_ids"]
        target_ids = inputs["target_input_ids"]
        input_ids = torch.cat([main_ids, source_ids, target_ids], dim=0)
        attention_mask = torch.cat(
            [
                inputs["attention_mask"],
                inputs["source_attention_mask"],
                inputs["target_attention_mask"],
            ],
            dim=0,
        )
        labels = torch.cat(
            [
                inputs["labels"],
                torch.full_like(source_ids, -100),
                torch.full_like(target_ids, -100),
            ],
            dim=0,
        )
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden = outputs.hidden_states[-1]
        # JEPA views are trimmed to end exactly at PRED/content, before chat markers.
        positions = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(batch_size, device=hidden.device)
        source_vectors = hidden[
            batch_size + batch_indices, positions[batch_size : 2 * batch_size]
        ]
        target_vectors = hidden[
            2 * batch_size + batch_indices, positions[2 * batch_size :]
        ]
        jepa_loss = 1.0 - F.cosine_similarity(
            source_vectors, target_vectors, dim=-1
        ).mean()
        # Accumulate detached batch means on-device, including every microbatch.
        phase = "train" if model.training else "eval"
        components = torch.stack((outputs.loss.detach().float(), jepa_loss.detach().float(),
                                  outputs.loss.new_ones((), dtype=torch.float32))) * batch_size
        if phase in self._loss_sums:
            self._loss_sums[phase].add_(components)
        else:
            self._loss_sums[phase] = components
        total_loss = outputs.loss + self.lbd * jepa_loss
        return (total_loss, outputs) if return_outputs else total_loss


def extract_choice(text: str) -> str | None:
    match = re.search(r"\b([ABCD])\b", text.strip().upper())
    return match.group(1) if match else None


def evaluate_choice_accuracy(
    records: list[dict[str, Any]], model, tokenizer, batch_size: int = 8
) -> dict[str, dict[str, float | int]]:
    """Score generated A-D choices overall and separately by source language."""
    previous_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    device = next(model.parameters()).device
    correct = defaultdict(int)
    totals = defaultdict(int)
    try:
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            prompt_ids = [
                unwrap_token_ids(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": record["source_text"]}],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
                for record in batch_records
            ]
            batch = tokenizer.pad(
                {"input_ids": prompt_ids}, padding=True, return_tensors="pt"
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.inference_mode():
                generated = model.generate(
                    **batch,
                    max_new_tokens=4,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            continuations = generated[:, batch["input_ids"].shape[1] :]
            responses = tokenizer.batch_decode(
                continuations, skip_special_tokens=True
            )
            for record, response in zip(batch_records, responses):
                language = record["source_language"]
                prediction = extract_choice(response)
                totals[language] += 1
                correct[language] += prediction == record["answer"]
    finally:
        tokenizer.padding_side = previous_padding_side

    result = {
        language: {
            "correct": correct[language],
            "total": totals[language],
            "accuracy": (
                correct[language] / totals[language] if totals[language] else 0.0
            ),
        }
        for language in ("id", "en")
    }
    total_correct = sum(correct.values())
    total = sum(totals.values())
    result["overall"] = {
        "correct": total_correct,
        "total": total,
        "accuracy": total_correct / total if total else 0.0,
    }
    return result
