# Qwen3-0.6B CLI Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a lightweight, GPU-only Python CLI for contextual multi-turn chat with the locally downloaded Qwen3-0.6B model.

**Architecture:** A single production script under `scripts/` separates pure command/state helpers from CUDA model loading and generation. Unit tests exercise the pure behavior without loading model weights; a final smoke test loads the real local tokenizer and CUDA model.

**Tech Stack:** Python 3, PyTorch 2.11, Transformers 5.9, unittest

## Global Constraints

- Create `scripts/chat.py` in the repository root.
- Use `QWEN_MODEL_PATH` or the default sibling `models/Qwen3-0.6B` directory.
- CUDA is mandatory; never fall back to CPU.
- Load weights as `torch.bfloat16`.
- Keep history in memory only.
- Default Qwen3 thinking mode is off.
- Provide `/help`, `/clear`, `/think on`, `/think off`, `/exit`, and `/quit`.
- Avoid loading real model weights in unit tests.

---

## File Structure

- `scripts/chat.py`: argument parsing, command parsing, in-memory conversation state, context trimming, CUDA model loading, generation, and interactive loop.
- `tests/test_chat.py`: unit tests for argument defaults, commands, state, and context trimming.

### Task 1: CLI Options, Commands, and Conversation State

**Files:**
- Create: `tests/test_chat.py`
- Create: `scripts/chat.py`

**Interfaces:**
- Produces: `parse_args(argv: Sequence[str] | None) -> argparse.Namespace`
- Produces: `parse_command(text: str) -> tuple[str, object | None]`
- Produces: `ConversationState` with `messages`, `thinking`, `append_exchange()`, and `clear()`

- [ ] **Step 1: Write failing tests**

Create tests asserting:

```python
import unittest
from pathlib import Path

from scripts.chat import DEFAULT_MODEL_PATH, ConversationState, parse_args, parse_command


class CliStateTests(unittest.TestCase):
    def test_default_arguments(self):
        args = parse_args([])
        self.assertEqual(args.model_path, DEFAULT_MODEL_PATH)
        self.assertEqual(args.max_new_tokens, 256)
        self.assertEqual(args.temperature, 0.7)
        self.assertEqual(args.top_p, 0.8)

    def test_arguments_can_be_overridden(self):
        args = parse_args([
            "--model-path", "X:/model",
            "--max-new-tokens", "64",
            "--temperature", "0.2",
            "--top-p", "0.9",
        ])
        self.assertEqual(args.model_path, Path("X:/model"))
        self.assertEqual(args.max_new_tokens, 64)
        self.assertEqual(args.temperature, 0.2)
        self.assertEqual(args.top_p, 0.9)

    def test_commands_are_recognized(self):
        self.assertEqual(parse_command("/clear"), ("clear", None))
        self.assertEqual(parse_command("/think on"), ("think", True))
        self.assertEqual(parse_command("/think off"), ("think", False))
        self.assertEqual(parse_command("/exit"), ("exit", None))
        self.assertEqual(parse_command("/quit"), ("exit", None))
        self.assertEqual(parse_command("/wat"), ("unknown", "/wat"))
        self.assertEqual(parse_command("你好"), ("message", "你好"))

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
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```powershell
python -m unittest tests.test_chat -v
```

Expected: import failure because `scripts/chat.py` does not exist.

- [ ] **Step 3: Implement the minimal interfaces**

Implement constants, `parse_args`, `parse_command`, and a dataclass:

```python
DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "QWEN_MODEL_PATH",
        Path(__file__).resolve().parents[1].parent
        / "models"
        / "Qwen3-0.6B",
    )
)

@dataclass
class ConversationState:
    messages: list[dict[str, str]] = field(default_factory=list)
    thinking: bool = False

    def append_exchange(self, user_text: str, assistant_text: str) -> None:
        self.messages.extend([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ])

    def clear(self) -> None:
        self.messages.clear()
```

`parse_command` must normalize surrounding whitespace and command case. Empty input returns `("empty", None)`.

- [ ] **Step 4: Run tests and verify GREEN**

Run `python -m unittest tests.test_chat -v`.
Expected: all Task 1 tests pass.

### Task 2: Token-Aware Context Trimming

**Files:**
- Modify: `tests/test_chat.py`
- Modify: `scripts/chat.py`

**Interfaces:**
- Consumes: `ConversationState.messages`
- Produces: `build_prompt_messages(tokenizer, messages, user_text, thinking, token_budget) -> tuple[list[dict[str, str]], bool]`

- [ ] **Step 1: Add a failing test using a deterministic tokenizer**

```python
class LengthTokenizer:
    def apply_chat_template(
        self, messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_tensors=None
    ):
        return list(range(sum(len(item["content"]) for item in messages)))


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
    self.assertEqual([item["content"] for item in prompt], ["3333", "4444", "5555"])
```

Also test that a prompt within budget is unchanged.

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```powershell
python -m unittest tests.test_chat.CliStateTests.test_context_trimming_removes_oldest_complete_exchange -v
```

Expected: import failure for missing `build_prompt_messages`.

- [ ] **Step 3: Implement trimming**

Construct a candidate from copied history plus the pending user message. Measure it with
`tokenizer.apply_chat_template(..., tokenize=True, add_generation_prompt=True,
enable_thinking=thinking)`. While over budget and more than the pending user message remains,
remove the first user/assistant pair. Return the candidate and whether removal occurred.
If the latest message alone is too long, leave it intact and return `truncated=True`; model-side
tokenization will use left truncation for this exceptional case.

- [ ] **Step 4: Run the complete unit suite**

Run `python -m unittest tests.test_chat -v`.
Expected: all Task 1 and Task 2 tests pass.

### Task 3: CUDA Model Runner and Interactive Loop

**Files:**
- Modify: `tests/test_chat.py`
- Modify: `scripts/chat.py`

**Interfaces:**
- Consumes: parsed CLI arguments and `build_prompt_messages`
- Produces: `require_cuda(torch_module) -> str`
- Produces: `load_model(model_path) -> tuple[tokenizer, model]`
- Produces: `generate_reply(tokenizer, model, messages, args, thinking) -> str`
- Produces: `run_chat(args) -> int`
- Produces: `main() -> int`

- [ ] **Step 1: Write failing CUDA validation tests**

Use small fake torch objects:

```python
class FakeCuda:
    @staticmethod
    def is_available():
        return False

class FakeTorch:
    cuda = FakeCuda()

def test_require_cuda_rejects_missing_gpu(self):
    with self.assertRaisesRegex(RuntimeError, "CUDA"):
        require_cuda(FakeTorch())
```

Add a positive fake returning GPU name `"TEST GPU"`.

- [ ] **Step 2: Run tests and verify RED**

Run the two `require_cuda` tests.
Expected: import failure for missing `require_cuda`.

- [ ] **Step 3: Implement CUDA loading and generation**

`require_cuda` checks `torch.cuda.is_available()` and returns
`torch.cuda.get_device_name(0)`. `load_model` verifies the model directory, loads
`AutoTokenizer.from_pretrained(..., local_files_only=True)`, and loads
`AutoModelForCausalLM.from_pretrained(..., local_files_only=True,
torch_dtype=torch.bfloat16).to("cuda").eval()`.

`generate_reply` applies the chat template with `enable_thinking`, moves input IDs to CUDA,
calls `model.generate` inside `torch.inference_mode()`, slices away prompt IDs, and decodes
only generated IDs. Use sampling only when `temperature > 0`; otherwise use greedy decoding.
Translate CUDA OOM into an actionable Chinese `RuntimeError`.

- [ ] **Step 4: Implement the interaction loop**

At startup print model path, GPU, thinking state, and `/help`. Each iteration:

1. Read `用户> `.
2. Handle empty input and commands locally.
3. Trim context, print a warning when trimming occurred.
4. Generate and print `助手>`.
5. Append the completed exchange only after successful generation.

Catch EOF and `KeyboardInterrupt` cleanly. `main` catches startup/runtime errors, prints
`错误：...` to stderr, and returns nonzero.

- [ ] **Step 5: Run all unit tests**

Run:

```powershell
python -m unittest discover -s tests -v
```

Expected: all tests pass with no model load.

- [ ] **Step 6: Verify syntax and help**

Run:

```powershell
python -m py_compile .\scripts\chat.py
python .\scripts\chat.py --help
```

Expected: compilation succeeds; help lists all four options.

- [ ] **Step 7: Run a real CUDA smoke test**

Pipe `/exit` to the script:

```powershell
"/exit" | python .\scripts\chat.py --max-new-tokens 16
```

Expected: local tokenizer and model load on the RTX GPU, startup banner appears, and the
process exits successfully without downloading from the network.

- [ ] **Step 8: Run a real contextual dialogue**

Start `python .\scripts\chat.py --max-new-tokens 64`, then enter:

```text
我叫小明，请记住。
我叫什么？
/exit
```

Expected: the second answer identifies “小明”, demonstrating retained context.

## Completion Check

- Run `python -m unittest discover -s tests -v`.
- Run `python -m py_compile .\scripts\chat.py`.
- Confirm the real CUDA smoke test exits with code 0.
- Inspect `git diff` if a repository becomes available; otherwise list the two created files.
