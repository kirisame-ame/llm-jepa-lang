"""Shared chat-template tokenization helpers for the Kaggle experiments."""

from __future__ import annotations

from typing import Any


def unwrap_token_ids(value: Any) -> list[int]:
    """Normalize tokenizer outputs from lists, tensors, and BatchEncoding objects."""
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict) and "input_ids" in value:
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    while len(value) > 0 and isinstance(value[0], (list, tuple)):
        value = value[0]
    return list(value)


def encode_record(
    record: dict[str, Any],
    tokenizer,
    max_length: int = 2048,
    use_jepa: bool = False,
    predictor_token: str = "<|predictor_1|>",
) -> dict[str, list[int]]:
    """Build the supervised answer sequence and, for JEPA, both representation views."""
    user_message = {"role": "user", "content": record["source_text"]}
    prompt_ids = unwrap_token_ids(
        tokenizer.apply_chat_template(
            [user_message],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    answer_ids = tokenizer.encode(record["answer"], add_special_tokens=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define eos_token_id.")
    full_ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]
    if len(full_ids) > max_length:
        raise ValueError(
            f"Sample {record['sample_id']} is {len(full_ids)} tokens; "
            f"increase max_length above {max_length}."
        )

    item = {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :],
    }
    if not use_jepa:
        return item

    source_ids = unwrap_token_ids(
        tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": record["source_text"] + predictor_token,
                }
            ],
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    )
    target_ids = unwrap_token_ids(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": record["target_text"]}],
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    )
    predictor_token_id = tokenizer.convert_tokens_to_ids(predictor_token)
    try:
        predictor_position = len(source_ids) - 1 - source_ids[::-1].index(
            predictor_token_id
        )
    except ValueError as error:
        raise ValueError(
            f"The source JEPA view for {record['sample_id']} does not contain "
            f"predictor token {predictor_token!r}."
        ) from error
    source_ids = source_ids[: predictor_position + 1]

    try:
        target_end_position = len(target_ids) - 1 - target_ids[::-1].index(
            tokenizer.eos_token_id
        )
    except ValueError as error:
        raise ValueError(
            f"The target JEPA view for {record['sample_id']} has no chat end token."
        ) from error
    target_ids = target_ids[:target_end_position]

    if not source_ids or not target_ids:
        raise ValueError(f"Empty JEPA view for sample {record['sample_id']}.")
    if len(source_ids) > max_length or len(target_ids) > max_length:
        raise ValueError(
            f"JEPA view for {record['sample_id']} exceeds max_length={max_length}."
        )
    item.update(
        {
            "source_input_ids": source_ids,
            "source_attention_mask": [1] * len(source_ids),
            "target_input_ids": target_ids,
            "target_attention_mask": [1] * len(target_ids),
        }
    )
    return item
