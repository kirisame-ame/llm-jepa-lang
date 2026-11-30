import unittest

from llm_jepa_lang.tokenization import encode_record, unwrap_token_ids


class FakeEncoding:
    def __init__(self, input_ids):
        self.input_ids = input_ids


class FakeTokenizer:
    eos_token_id = 2

    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt, enable_thinking
    ):
        content = messages[0]["content"]
        if content.endswith("<|predictor_1|>"):
            return FakeEncoding([[10, 777, 99]])
        if add_generation_prompt:
            return FakeEncoding([[10, 11]])
        return FakeEncoding([[10, 50, 99]])

    def encode(self, text, add_special_tokens=False):
        return [42]

    def convert_tokens_to_ids(self, token):
        return 777


class TokenizationTests(unittest.TestCase):
    def test_unwraps_batchencoding_and_nested_ids(self):
        self.assertEqual(unwrap_token_ids(FakeEncoding([[1, 2, 3]])), [1, 2, 3])
        self.assertEqual(unwrap_token_ids({"input_ids": [[4, 5]]}), [4, 5])

    def test_encodes_supervised_answer_and_both_jepa_views(self):
        tokenizer = FakeTokenizer()
        record = {
            "sample_id": "q1",
            "source_text": "Question",
            "target_text": "Pertanyaan",
            "answer": "B",
        }
        item = encode_record(record, tokenizer, use_jepa=True)
        self.assertEqual(item["input_ids"], [10, 11, 42, 2])
        self.assertEqual(item["labels"], [-100, -100, 42, 2])
        self.assertEqual(item["source_input_ids"], [10, 777, 99])
        self.assertEqual(item["target_input_ids"], [10, 50, 99])

    def test_rejects_overlength_sequence(self):
        with self.assertRaisesRegex(ValueError, "increase max_length"):
            encode_record(
                {
                    "sample_id": "q1",
                    "source_text": "Question",
                    "target_text": "Pertanyaan",
                    "answer": "B",
                },
                FakeTokenizer(),
                max_length=3,
            )


if __name__ == "__main__":
    unittest.main()
