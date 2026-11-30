"""Shared Global-MMLU alignment and English/Indonesian transfer helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

LETTERS = ("A", "B", "C", "D")
LANGUAGES = ("id", "en")
OPTION_KEYS = ("option_a", "option_b", "option_c", "option_d")


def answer_key(row: dict[str, Any]) -> str:
    answer = str(row["answer"]).strip().upper()
    if answer not in LETTERS:
        raise ValueError(
            f"Expected answer A-D, got {row['answer']!r} for {row['sample_id']!r}"
        )
    return answer


def format_question(row: dict[str, Any], language: str) -> str:
    """Format one translated question and its four answer choices."""
    if language == "en":
        instruction = "Choose the correct answer. Reply with only its letter (A, B, C, or D)."
        question_label = "Question"
    elif language == "id":
        instruction = "Pilih jawaban yang benar. Balas hanya dengan huruf pilihan (A, B, C, atau D)."
        question_label = "Pertanyaan"
    else:
        raise ValueError(f"Unsupported language: {language!r}")

    question = str(row["question"]).strip()
    if not question:
        raise ValueError(f"Empty question for {row['sample_id']!r} ({language})")
    options = []
    for letter, key in zip(LETTERS, OPTION_KEYS):
        value = str(row[key]).strip()
        if not value:
            raise ValueError(f"Empty {key} for {row['sample_id']!r} ({language})")
        options.append(f"{letter}. {value}")
    return f"{instruction}\n\n{question_label}: {question}\n" + "\n".join(options)


def _index_rows(
    rows: Iterable[dict[str, Any]], language: str
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id in indexed:
            raise ValueError(f"Duplicate sample_id {sample_id!r} in {language} split")
        indexed[sample_id] = row
    return indexed


def build_paired_examples(
    english_rows: Iterable[dict[str, Any]],
    indonesian_rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create both language-transfer directions for each aligned dataset item."""
    english = _index_rows(english_rows, "en")
    indonesian = _index_rows(indonesian_rows, "id")
    missing_en = sorted(indonesian.keys() - english.keys())
    missing_id = sorted(english.keys() - indonesian.keys())
    if missing_en or missing_id:
        raise ValueError(
            "The language splits do not have identical sample_id sets: "
            f"missing English={len(missing_en)}, missing Indonesian={len(missing_id)}"
        )

    examples: list[dict[str, Any]] = []
    for sample_id in sorted(english):
        en_row = english[sample_id]
        id_row = indonesian[sample_id]
        en_answer = answer_key(en_row)
        id_answer = answer_key(id_row)
        if en_answer != id_answer:
            raise ValueError(
                f"Answer mismatch for sample_id {sample_id!r}: en={en_answer}, id={id_answer}"
            )

        prompts = {
            "en": format_question(en_row, "en"),
            "id": format_question(id_row, "id"),
        }
        for source_language, target_language in (("id", "en"), ("en", "id")):
            source_text = prompts[source_language]
            target_text = prompts[target_language]
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": ""},
                        {"role": "user", "content": source_text},
                        {"role": "assistant", "content": en_answer},
                    ],
                    "jepa_text": source_text,
                    "jepa_target": target_text,
                    "source_text": source_text,
                    "target_text": target_text,
                    "sample_id": sample_id,
                    "source_language": source_language,
                    "target_language": target_language,
                    "answer": en_answer,
                }
            )
    return examples


def load_global_mmlu_records(
    dataset_name: str = "CohereLabs/Global-MMLU",
    train_split: str = "test",
    eval_split: str = "dev",
    dataset_loader: Callable[..., Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load aligned English/Indonesian splits and return paired direction records."""
    if dataset_loader is None:
        from datasets import load_dataset

        dataset_loader = load_dataset

    def load_pair(split: str) -> list[dict[str, Any]]:
        return build_paired_examples(
            dataset_loader(dataset_name, "en", split=split),
            dataset_loader(dataset_name, "id", split=split),
        )

    return load_pair(train_split), load_pair(eval_split)
