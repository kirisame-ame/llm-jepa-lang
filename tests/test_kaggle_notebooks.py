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
                self.assertIn("MAX_STEPS = 1000", code)
                self.assertNotIn("overwrite_output_dir=", code)
                self.assertIn("MAX_LENGTH = 2048", code)
                self.assertIn("max_steps=MAX_STEPS", code)
                self.assertIn("eval_steps=500", code)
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
