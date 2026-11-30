#!/usr/bin/env python3
"""Build paired English/Indonesian Global-MMLU examples for LLM-JEPA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from llm_jepa_lang.global_mmlu import (
    LANGUAGES,
    build_paired_examples,
    format_question,
    load_global_mmlu_records,
)


def write_jsonl(path: Path, examples: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for example in examples:
            stream.write(json.dumps(example, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="CohereLabs/Global-MMLU")
    parser.add_argument(
        "--train-split",
        default="test",
        help="Global-MMLU has no train split; test is used as the training pool by default.",
    )
    parser.add_argument("--eval-split", default="dev")
    parser.add_argument("--output-dir", type=Path, default=Path("data/global_mmlu_id_en"))
    args = parser.parse_args()

    train_rows, eval_rows = load_global_mmlu_records(
        dataset_name=args.dataset,
        train_split=args.train_split,
        eval_split=args.eval_split,
    )
    train_count = write_jsonl(args.output_dir / "train.jsonl", train_rows)
    eval_count = write_jsonl(args.output_dir / "validation.jsonl", eval_rows)
    manifest = {
        "dataset": args.dataset,
        "languages": list(LANGUAGES),
        "train_split_used": args.train_split,
        "validation_split_used": args.eval_split,
        "train_directions": train_count,
        "validation_directions": eval_count,
        "directions_per_aligned_item": 2,
        "note": (
            "Global-MMLU has no train split. The selected source split is repurposed for training; "
            "do not report its rows as a held-out Global-MMLU test result."
        ),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
