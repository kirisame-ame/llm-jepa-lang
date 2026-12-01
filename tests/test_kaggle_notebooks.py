import ast
import json
import re
import unittest
from pathlib import Path


NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = (
    "kaggle_llm_jepa_lora_global_mmlu.ipynb",
    "kaggle_baseline_lora_global_mmlu.ipynb",
)
REPO_PIN = re.compile(
    r"git\+https://github\.com/kirisame-ame/llm-jepa-lang\.git@([0-9a-f]{40})"
)


TRANSFORMERS_VERSION = "5.24.1"
NOTEBOOK_TRAINING_ARGUMENTS = {
    "output_dir", "num_train_epochs", "max_steps", "per_device_train_batch_size",
    "per_device_eval_batch_size", "gradient_accumulation_steps", "learning_rate",
    "warmup_steps", "weight_decay", "logging_steps", "eval_strategy", "eval_steps",
    "save_strategy", "save_steps", "save_total_limit", "load_best_model_at_end",
    "metric_for_best_model", "greater_is_better", "fp16", "bf16",
    "gradient_checkpointing", "prediction_loss_only", "dataloader_num_workers",
    "remove_unused_columns", "report_to", "seed", "data_seed",
}
FINETUNE_TRAINING_ARGUMENTS = {
    "output_dir", "per_device_train_batch_size", "per_device_eval_batch_size",
    "gradient_accumulation_steps", "learning_rate", "num_train_epochs",
    "eval_strategy", "eval_steps", "save_strategy", "save_steps", "save_total_limit",
    "logging_steps", "fp16", "bf16", "gradient_checkpointing", "dataloader_drop_last",
    "dataloader_num_workers", "ddp_find_unused_parameters", "ddp_backend", "fsdp",
    "fsdp_config", "report_to", "remove_unused_columns", "load_best_model_at_end",
    "tf32", "seed", "data_seed",
}


class KaggleNotebookTests(unittest.TestCase):
    def test_notebooks_import_shared_pinned_package_and_compile(self):
        revisions = set()
        for filename in NOTEBOOKS:
            with self.subTest(notebook=filename):
                path = NOTEBOOK_DIR / filename
                notebook = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                self.assertGreaterEqual(len(notebook["cells"]), 5)
                for index, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] != "code":
                        continue
                    source = cell["source"]
                    if source.lstrip().startswith("%"):
                        continue
                    compile(source, f"{filename}:cell-{index}", "exec")

                code = "\n".join(
                    cell["source"]
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code"
                )
                self.assertIn('MAX_STEPS = overrides.pop("MAX_STEPS",', code)
                self.assertNotIn("overwrite_output_dir=", code)
                self.assertIn('MAX_LENGTH = overrides.pop("MAX_LENGTH", 2048)', code)
                self.assertIn("max_steps=MAX_STEPS", code)
                self.assertIn("eval_steps=EVAL_STEPS", code)
                self.assertIn(
                    "from llm_jepa_lang.global_mmlu import load_global_mmlu_records",
                    code,
                )
                self.assertIn("from llm_jepa_lang.kaggle_training import", code)
                self.assertIn(
                    "train_records, eval_records = load_global_mmlu_records", code
                )
                self.assertIn("encode_record(", code)
                self.assertIn("evaluate_choice_accuracy(", code)
                self.assertIn("data_collator = partial(", code)
                self.assertIn("data_collator=data_collator", code)
                self.assertNotIn("data_collator=collate_batch", code)
                self.assertIn(
                    'trainer_options = {"lbd": LBD} if USE_JEPA else {}', code
                )
                for duplicated_helper in (
                    "def format_question(",
                    "def encode_record(",
                    "def unwrap_token_ids(",
                    "def collate_batch(",
                    "class JEPATrainer(",
                    "def evaluate_choice_accuracy(",
                ):
                    self.assertNotIn(duplicated_helper, code)

                pins = REPO_PIN.findall(code)
                self.assertEqual(len(pins), 1)
                revisions.add(pins[0])

        self.assertEqual(len(revisions), 1)

    def test_notebooks_restrict_cuda_before_importing_torch(self):
        for filename in NOTEBOOKS:
            with self.subTest(notebook=filename):
                notebook = json.loads((NOTEBOOK_DIR / filename).read_text(encoding="utf-8"))
                code = "\n".join(
                    cell["source"]
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code"
                )
                visibility_assignment = 'os.environ["CUDA_VISIBLE_DEVICES"]'
                self.assertIn(visibility_assignment, code)
                self.assertLess(code.index(visibility_assignment), code.index("import torch"))
                self.assertIn("torch.cuda.device_count() != 1", code)

    def test_training_arguments_match_transformers_5241_audit(self):
        requirements = (NOTEBOOK_DIR.parent / "requirements-kaggle.txt").read_text()
        self.assertIn(f"transformers=={TRANSFORMERS_VERSION}", requirements)

        for filename in NOTEBOOKS:
            notebook = json.loads((NOTEBOOK_DIR / filename).read_text(encoding="utf-8"))
            parsed_cells = []
            all_code = []
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                source = cell["source"]
                if isinstance(source, list):
                    source = "".join(source)
                all_code.append(source)
                if not source.lstrip().startswith("%"):
                    parsed_cells.append(source)
            self.assertIn(f'"transformers=={TRANSFORMERS_VERSION}"', "\n".join(all_code))
            module = ast.parse("\n".join(parsed_cells))
            calls = [
                node for node in ast.walk(module)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "TrainingArguments"
            ]
            self.assertEqual(len(calls), 1, filename)
            actual = {keyword.arg for keyword in calls[0].keywords if keyword.arg}
            self.assertEqual(actual, NOTEBOOK_TRAINING_ARGUMENTS, filename)

        module = ast.parse((NOTEBOOK_DIR.parent / "finetune.py").read_text())
        calls = [
            node for node in ast.walk(module)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "TrainingArguments"
        ]
        self.assertEqual(len(calls), 1)
        actual = {keyword.arg for keyword in calls[0].keywords if keyword.arg}
        self.assertEqual(actual, FINETUNE_TRAINING_ARGUMENTS)

    def test_shared_qwen_loader_uses_one_current_cuda_device(self):
        source = (NOTEBOOK_DIR.parent / "llm_jepa_lang" / "kaggle_training.py").read_text()
        self.assertIn("device_index = torch.cuda.current_device()", source)
        self.assertIn('device_map={"": device_index}', source)
        self.assertNotIn('device_map="auto"', source)

    def test_submission_folders_match_canonical_notebooks(self):
        for folder, canonical in (
            ("submit_llm_jepa_lora", NOTEBOOKS[0]),
            ("submit_baseline_lora", NOTEBOOKS[1]),
        ):
            metadata = json.loads(
                (NOTEBOOK_DIR / folder / "kernel-metadata.json").read_text()
            )
            self.assertEqual(metadata["machine_shape"], "NvidiaTeslaT4")
            submitted = NOTEBOOK_DIR / folder / metadata["code_file"]
            self.assertTrue(submitted.is_file())
            self.assertEqual(
                submitted.read_bytes(), (NOTEBOOK_DIR / canonical).read_bytes()
            )


if __name__ == "__main__":
    unittest.main()
