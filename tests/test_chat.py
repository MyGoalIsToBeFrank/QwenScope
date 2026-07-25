import unittest
from pathlib import Path

from scripts.chat import (
    DEFAULT_MODEL_PATH,
    ConversationState,
    _configure_stdio,
    _token_ids,
    build_prompt_messages,
    parse_args,
    parse_command,
    require_cuda,
)


class LengthTokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors=None,
    ):
        return list(range(sum(len(item["content"]) for item in messages)))


class CliStateTests(unittest.TestCase):
    def test_stdio_is_configured_to_replace_unencodable_output(self):
        class FakeStream:
            def __init__(self):
                self.options = None

            def reconfigure(self, **options):
                self.options = options

        stream = FakeStream()
        _configure_stdio(stream)
        self.assertEqual(stream.options, {"errors": "replace"})

    def test_token_ids_accepts_transformers_batch_encoding_shape(self):
        self.assertEqual(_token_ids({"input_ids": [[1, 2, 3]]}), [1, 2, 3])

    def test_default_arguments(self):
        args = parse_args([])
        self.assertEqual(args.model_path, DEFAULT_MODEL_PATH)
        self.assertEqual(args.max_new_tokens, 256)
        self.assertEqual(args.temperature, 0.7)
        self.assertEqual(args.top_p, 0.8)

    def test_arguments_can_be_overridden(self):
        args = parse_args(
            [
                "--model-path",
                "X:/model",
                "--max-new-tokens",
                "64",
                "--temperature",
                "0.2",
                "--top-p",
                "0.9",
            ]
        )
        self.assertEqual(args.model_path, Path("X:/model"))
        self.assertEqual(args.max_new_tokens, 64)
        self.assertEqual(args.temperature, 0.2)
        self.assertEqual(args.top_p, 0.9)

    def test_commands_are_recognized(self):
        self.assertEqual(parse_command("/clear"), ("clear", None))
        self.assertEqual(parse_command("/think on"), ("think", True))
        self.assertEqual(parse_command("/THINK OFF"), ("think", False))
        self.assertEqual(parse_command("/exit"), ("exit", None))
        self.assertEqual(parse_command("/quit"), ("exit", None))
        self.assertEqual(parse_command("/wat"), ("unknown", "/wat"))
        self.assertEqual(parse_command("你好"), ("message", "你好"))
        self.assertEqual(parse_command("  "), ("empty", None))

    def test_state_appends_and_clears_complete_exchange(self):
        state = ConversationState()
        state.append_exchange("我叫小明", "你好，小明")
        self.assertEqual(
            state.messages,
            [
                {"role": "user", "content": "我叫小明"},
                {"role": "assistant", "content": "你好，小明"},
            ],
        )
        state.clear()
        self.assertEqual(state.messages, [])

    def test_context_trimming_removes_oldest_complete_exchange(self):
        messages = [
            {"role": "user", "content": "1111"},
            {"role": "assistant", "content": "2222"},
            {"role": "user", "content": "3333"},
            {"role": "assistant", "content": "4444"},
        ]
        prompt, truncated = build_prompt_messages(
            LengthTokenizer(), messages, "5555", False, 12
        )
        self.assertTrue(truncated)
        self.assertEqual(
            [item["content"] for item in prompt], ["3333", "4444", "5555"]
        )

    def test_context_within_budget_is_unchanged(self):
        messages = [
            {"role": "user", "content": "11"},
            {"role": "assistant", "content": "22"},
        ]
        prompt, truncated = build_prompt_messages(
            LengthTokenizer(), messages, "33", False, 6
        )
        self.assertFalse(truncated)
        self.assertEqual(
            prompt,
            messages + [{"role": "user", "content": "33"}],
        )

    def test_require_cuda_rejects_missing_gpu(self):
        class FakeCuda:
            @staticmethod
            def is_available():
                return False

        class FakeTorch:
            cuda = FakeCuda()

        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            require_cuda(FakeTorch())

    def test_require_cuda_returns_gpu_name(self):
        class FakeCuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def get_device_name(index):
                self.assertEqual(index, 0)
                return "TEST GPU"

        class FakeTorch:
            cuda = FakeCuda()

        self.assertEqual(require_cuda(FakeTorch()), "TEST GPU")


if __name__ == "__main__":
    unittest.main()
