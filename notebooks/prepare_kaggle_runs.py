#!/usr/bin/env python3
"""Configure Kaggle step counts, repository pin, and CLI upload folders."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO_REQUIREMENT = "git+https://github.com/kirisame-ame/llm-jepa-lang.git@"
REPO_PIN_PATTERN = re.compile(re.escape(REPO_REQUIREMENT) + r"[0-9a-f]{40}")


def configure_notebook(
    path: Path,
    steps: int,
    eval_steps: int,
    output_dir: str,
    repo_revision: str | None = None,
) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    changed_config = False
    changed_training = False
    found_repo_pin = False

    for index, cell in enumerate(notebook["cells"]):
        cell.setdefault("id", f"cell-{index:02d}")
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        if REPO_REQUIREMENT in source:
            found_repo_pin = True
            if repo_revision:
                source, replacements = REPO_PIN_PATTERN.subn(
                    REPO_REQUIREMENT + repo_revision, source
                )
                if replacements != 1:
                    raise RuntimeError(
                        f"Expected one pinned repo install in {path}, found {replacements}."
                    )
            if not REPO_PIN_PATTERN.search(source):
                raise RuntimeError(
                    f"The notebook must install llm-jepa-lang from a full commit SHA: {path}"
                )

        if source.startswith("%pip install") and "%pip uninstall -y -q torchao" not in source:
            source = "%pip uninstall -y -q torchao\n" + source

        for key, value in (("MAX_STEPS", steps), ("EVAL_STEPS", eval_steps), ("OUTPUT_DIR", output_dir)):
            pattern = rf'^{key} = overrides.pop\("{key}", .*\)$'
            source, count = re.subn(pattern, f'{key} = overrides.pop("{key}", {json.dumps(value)})',
                                    source, flags=re.MULTILINE)
            if key == "MAX_STEPS" and count:
                changed_config = True
            if key == "EVAL_STEPS" and count:
                changed_training = True

        cell["source"] = source

    if not found_repo_pin:
        raise RuntimeError(f"Notebook has no llm-jepa-lang install cell: {path}")
    if not changed_config or not changed_training:
        raise RuntimeError(f"Notebook structure was unexpected: {path}")
    path.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_submission_folder(
    notebook_path: Path,
    username: str,
    folder_name: str,
    kernel_slug: str,
    title: str,
    code_filename: str,
) -> None:
    folder = ROOT / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    code_path = folder / code_filename
    code_path.write_bytes(notebook_path.read_bytes())
    metadata = {
        "id": f"{username}/{kernel_slug}",
        "title": title,
        "code_file": code_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", default="williamandrian")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--repo-revision", default=None)
    args = parser.parse_args()
    if args.steps < 1 or args.eval_steps < 1 or args.eval_steps > args.steps:
        parser.error("steps and eval-steps must be positive, and eval-steps cannot exceed steps")
    if args.repo_revision and not re.fullmatch(r"[0-9a-f]{40}", args.repo_revision):
        parser.error("--repo-revision must be a full 40-character lowercase commit SHA")

    jepa_path = ROOT / "kaggle_llm_jepa_lora_global_mmlu.ipynb"
    baseline_path = ROOT / "kaggle_baseline_lora_global_mmlu.ipynb"
    configure_notebook(
        jepa_path,
        args.steps,
        args.eval_steps,
        "/kaggle/working/llm_jepa_global_mmlu_adapter",
        args.repo_revision,
    )
    configure_notebook(
        baseline_path,
        args.steps,
        args.eval_steps,
        "/kaggle/working/llm_mmlu_baseline_lora_adapter",
        args.repo_revision,
    )
    write_submission_folder(
        jepa_path,
        args.username,
        "submit_llm_jepa_lora",
        f"llm-jepa-global-mmlu-lora-{args.steps}-steps",
        f"LLM-JEPA Global-MMLU LoRA {args.steps} Steps",
        "llm-jepa-global-mmlu-lora.ipynb",
    )
    write_submission_folder(
        baseline_path,
        args.username,
        "submit_baseline_lora",
        f"baseline-global-mmlu-lora-{args.steps}-steps",
        f"Baseline Global-MMLU LoRA {args.steps} Steps",
        "baseline-global-mmlu-lora.ipynb",
    )
    revision = REPO_PIN_PATTERN.search(
        jepa_path.read_text(encoding="utf-8")
    ).group(0).removeprefix(REPO_REQUIREMENT)
    print(
        f"Prepared both notebooks for {args.steps} optimizer steps on "
        f"NvidiaTeslaT4 using llm-jepa-lang@{revision}."
    )


if __name__ == "__main__":
    main()
