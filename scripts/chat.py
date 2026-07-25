"""Qwen3-0.6B GPU-only contextual command-line chat."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "QWEN_MODEL_PATH",
        Path(__file__).resolve().parents[1].parent
        / "models"
        / "Qwen3-0.6B",
    )
)
HELP_TEXT = """可用命令：
  /help          显示帮助
  /clear         清空对话上下文
  /think on      启用 Qwen3 thinking 模式
  /think off     关闭 Qwen3 thinking 模式
  /exit, /quit   退出程序
"""


@dataclass
class ConversationState:
    """In-memory chat history and Qwen thinking-mode state."""

    messages: list[dict[str, str]] = field(default_factory=list)
    thinking: bool = False

    def append_exchange(self, user_text: str, assistant_text: str) -> None:
        self.messages.extend(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
        )

    def clear(self) -> None:
        self.messages.clear()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return parsed


def probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 < parsed <= 1.0:
        raise argparse.ArgumentTypeError("必须位于 (0, 1]")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("不能小于 0")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用本地 Qwen3-0.6B 在 CUDA GPU 上进行多轮命令行对话。"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"本地模型目录（默认：{DEFAULT_MODEL_PATH}）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=positive_int,
        default=256,
        help="每次回复最多生成的 token 数（默认：256）",
    )
    parser.add_argument(
        "--temperature",
        type=nonnegative_float,
        default=0.7,
        help="采样温度；设为 0 使用贪心解码（默认：0.7）",
    )
    parser.add_argument(
        "--top-p",
        type=probability,
        default=0.8,
        help="核采样阈值（默认：0.8）",
    )
    return parser.parse_args(argv)


def parse_command(text: str) -> tuple[str, object | None]:
    stripped = text.strip()
    if not stripped:
        return "empty", None
    lowered = stripped.lower()
    if not lowered.startswith("/"):
        return "message", stripped
    if lowered == "/help":
        return "help", None
    if lowered == "/clear":
        return "clear", None
    if lowered in {"/exit", "/quit"}:
        return "exit", None
    if lowered == "/think on":
        return "think", True
    if lowered == "/think off":
        return "think", False
    return "unknown", stripped


def _prompt_length(
    tokenizer: Any,
    messages: list[dict[str, str]],
    thinking: bool,
) -> int:
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=thinking,
        return_tensors=None,
    )
    return len(_token_ids(encoded))


def _token_ids(encoded: Any) -> Any:
    """Return the first input-id sequence from either old or new HF output."""

    if isinstance(encoded, dict) or hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    ndim = getattr(encoded, "ndim", None)
    if ndim == 2:
        return encoded[0]
    if (
        isinstance(encoded, (list, tuple))
        and encoded
        and isinstance(encoded[0], (list, tuple))
    ):
        return encoded[0]
    return encoded


def build_prompt_messages(
    tokenizer: Any,
    messages: list[dict[str, str]],
    user_text: str,
    thinking: bool,
    token_budget: int,
) -> tuple[list[dict[str, str]], bool]:
    """Add pending input and trim oldest complete exchanges to fit the budget."""

    prompt_messages = [dict(message) for message in messages]
    prompt_messages.append({"role": "user", "content": user_text})
    truncated = False

    while (
        len(prompt_messages) > 1
        and _prompt_length(tokenizer, prompt_messages, thinking) > token_budget
    ):
        remove_count = 2 if len(prompt_messages) >= 3 else 1
        del prompt_messages[:remove_count]
        truncated = True

    if _prompt_length(tokenizer, prompt_messages, thinking) > token_budget:
        truncated = True
    return prompt_messages, truncated


def require_cuda(torch_module: Any) -> str:
    if not torch_module.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU；本脚本不会回退到 CPU。")
    return str(torch_module.cuda.get_device_name(0))


def _configure_stdio(stream: Any) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(errors="replace")


def load_model(model_path: Path) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not model_path.is_dir():
        raise RuntimeError(f"模型目录不存在：{model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
    )
    model.to("cuda")
    model.eval()
    return tokenizer, model


def _context_window(model: Any, tokenizer: Any) -> int:
    candidates = [
        getattr(model.config, "max_position_embeddings", None),
        getattr(tokenizer, "model_max_length", None),
    ]
    sensible = [
        int(value)
        for value in candidates
        if isinstance(value, int) and 0 < value < 10_000_000
    ]
    return min(sensible) if sensible else 32_768


def generate_reply(
    tokenizer: Any,
    model: Any,
    prompt_messages: list[dict[str, str]],
    args: argparse.Namespace,
    thinking: bool,
) -> str:
    import torch

    input_budget = max(1, _context_window(model, tokenizer) - args.max_new_tokens)
    old_truncation_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    try:
        encoded = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=thinking,
            return_tensors="pt",
            truncation=True,
            max_length=input_budget,
        )
    finally:
        tokenizer.truncation_side = old_truncation_side

    if isinstance(encoded, dict) or hasattr(encoded, "keys"):
        encoded = encoded.to("cuda") if hasattr(encoded, "to") else {
            key: value.to("cuda") for key, value in encoded.items()
        }
        input_ids = encoded["input_ids"]
        model_inputs = encoded
    else:
        input_ids = encoded.to("cuda")
        model_inputs = None

    generation_options: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        generation_options.update(
            {
                "do_sample": True,
                "temperature": args.temperature,
                "top_p": args.top_p,
            }
        )
    else:
        generation_options["do_sample"] = False

    try:
        with torch.inference_mode():
            if model_inputs is None:
                output_ids = model.generate(input_ids, **generation_options)
            else:
                output_ids = model.generate(**model_inputs, **generation_options)
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA 显存不足；请使用 /clear、减小 --max-new-tokens，"
            "或关闭其他占用 GPU 的程序。"
        ) from exc

    generated_ids = output_ids[0, input_ids.shape[-1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def run_chat(args: argparse.Namespace) -> int:
    import torch

    gpu_name = require_cuda(torch)
    print(f"正在加载：{args.model_path}")
    tokenizer, model = load_model(args.model_path)
    context_window = _context_window(model, tokenizer)
    if args.max_new_tokens >= context_window:
        raise RuntimeError(
            f"--max-new-tokens 必须小于模型上下文长度 {context_window}。"
        )

    state = ConversationState()
    print(f"GPU：{gpu_name}")
    print(f"Thinking：关闭；上下文窗口：{context_window} tokens")
    print(HELP_TEXT)

    while True:
        try:
            raw_text = input("用户> ")
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0

        action, value = parse_command(raw_text)
        if action == "empty":
            continue
        if action == "exit":
            print("再见。")
            return 0
        if action == "help":
            print(HELP_TEXT)
            continue
        if action == "clear":
            state.clear()
            print("上下文已清空。")
            continue
        if action == "think":
            state.thinking = bool(value)
            print(f"Thinking 已{'开启' if state.thinking else '关闭'}。")
            continue
        if action == "unknown":
            print(f"未知命令：{value}；输入 /help 查看帮助。")
            continue

        user_text = str(value)
        token_budget = context_window - args.max_new_tokens
        prompt_messages, trimmed = build_prompt_messages(
            tokenizer,
            state.messages,
            user_text,
            state.thinking,
            token_budget,
        )
        if trimmed:
            print("提示：上下文过长，已裁剪最早的对话。")

        reply = generate_reply(
            tokenizer,
            model,
            prompt_messages,
            args,
            state.thinking,
        )
        print(f"助手> {reply}")
        state.append_exchange(user_text, reply)


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio(sys.stdout)
    _configure_stdio(sys.stderr)
    args = parse_args(argv)
    try:
        return run_chat(args)
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"错误：模型运行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
