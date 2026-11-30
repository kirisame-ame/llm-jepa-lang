import unittest

from prepare_global_mmlu import (
    build_paired_examples,
    format_question,
    load_global_mmlu_records,
)


def row(sample_id="q1", answer="B", question="What is 2 + 2?", lang="en"):
    if lang == "en":
        return {
            "sample_id": sample_id,
            "question": question,
            "option_a": "1",
            "option_b": "4",
            "option_c": "3",
            "option_d": "5",
            "answer": answer,
        }
    return {
        "sample_id": sample_id,
        "question": "Berapakah 2 + 2?",
        "option_a": "1",
        "option_b": "4",
        "option_c": "3",
        "option_d": "5",
        "answer": answer,
    }


class GlobalMMLUPairingTests(unittest.TestCase):
    def test_formats_indonesian_question_and_all_options(self):
        prompt = format_question(row(lang="id"), "id")
        self.assertIn("Pertanyaan: Berapakah 2 + 2?", prompt)
        self.assertIn("D. 5", prompt)
        self.assertNotIn("Passage:", prompt)

    def test_builds_both_language_transfer_directions(self):
        examples = build_paired_examples([row()], [row(lang="id")])
        self.assertEqual(len(examples), 2)
        self.assertEqual(
            [(x["source_language"], x["target_language"]) for x in examples],
            [("id", "en"), ("en", "id")],
        )
        for example in examples:
            self.assertEqual(example["messages"][2]["content"], "B")
            self.assertEqual(example["jepa_text"], example["messages"][1]["content"])
            self.assertEqual(example["jepa_target"], example["target_text"])
            self.assertEqual(example["source_text"], example["jepa_text"])

    def test_loader_applies_selected_splits_to_both_languages(self):
        calls = []

        def loader(dataset_name, language, split):
            calls.append((dataset_name, language, split))
            return [row(sample_id=split, lang=language)]

        train, validation = load_global_mmlu_records(
            "example/dataset",
            train_split="train_pool",
            eval_split="dev",
            dataset_loader=loader,
        )
        self.assertEqual(
            calls,
            [
                ("example/dataset", "en", "train_pool"),
                ("example/dataset", "id", "train_pool"),
                ("example/dataset", "en", "dev"),
                ("example/dataset", "id", "dev"),
            ],
        )
        self.assertEqual(train[0]["sample_id"], "train_pool")
        self.assertEqual(validation[0]["sample_id"], "dev")

    def test_rejects_answer_key_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Answer mismatch"):
            build_paired_examples([row(answer="B")], [row(lang="id", answer="C")])

    def test_rejects_missing_language_pairs(self):
        with self.assertRaisesRegex(ValueError, "identical sample_id sets"):
            build_paired_examples([row()], [])

    def test_rejects_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "Duplicate sample_id"):
            build_paired_examples([row(), row()], [row(lang="id")])


if __name__ == "__main__":
    unittest.main()
