"""CUDA model tracing primitives for the Qwen3 visualizer backend."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "QWEN_MODEL_PATH",
        Path(__file__).resolve().parents[2].parent
        / "models"
        / "Qwen3-0.6B",
    )
)


def tensor_summary(value: Any, sample_size: int = 12) -> dict[str, Any] | None:
    """Summarize the last token of a tensor without copying full activations."""

    import torch

    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    if not torch.is_tensor(value):
        return None

    tensor = value.detach()
    if tensor.ndim == 4:
        # Q/K head tensors use [batch, sequence, heads, head_dim].
        tensor = tensor[:, -1, :, :]
    elif tensor.ndim >= 3:
        tensor = tensor[:, -1, :]
    elif tensor.ndim == 2:
        tensor = tensor[-1, :]
    flat = tensor.float().reshape(-1)
    if flat.numel() == 0:
        return None

    count = min(sample_size, flat.numel())
    if count == flat.numel():
        sample = flat
    else:
        indices = torch.linspace(
            0, flat.numel() - 1, steps=count, device=flat.device
        ).long()
        sample = flat.index_select(0, indices)

    norm = torch.linalg.vector_norm(flat)
    rms = torch.sqrt(torch.mean(flat.square()))
    return {
        "shape": list(value.shape),
        "mean": round(float(flat.mean().item()), 6),
        "std": round(float(flat.std(unbiased=False).item()), 6),
        "min": round(float(flat.min().item()), 6),
        "max": round(float(flat.max().item()), 6),
        "norm": round(float(norm.item()), 6),
        "rms": round(float(rms.item()), 6),
        "zero_fraction": round(float((flat == 0).float().mean().item()), 6),
        "sample": [round(float(item), 6) for item in sample.cpu().tolist()],
    }


def tensor_series_summary(
    value: Any,
    max_tokens: int = 128,
    sample_size: int = 4,
) -> dict[str, Any] | None:
    """Vectorized summaries for each visible token position in a prefill."""

    import torch

    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    if not torch.is_tensor(value):
        return None
    if value.ndim < 3:
        single = tensor_summary(value, sample_size=sample_size)
        if single is None:
            return None
        return {
            "shape": list(value.shape),
            "total_tokens": 1,
            "start_index": 0,
            "tokens": [single],
        }

    original_shape = list(value.shape)
    series = value.detach()[0]
    total_tokens = int(series.shape[0])
    start_index = max(0, total_tokens - max_tokens)
    visible = series[-max_tokens:].float().reshape(
        min(max_tokens, total_tokens),
        -1,
    )
    if visible.numel() == 0:
        return None

    count = min(sample_size, visible.shape[-1])
    sample_indices = torch.linspace(
        0,
        visible.shape[-1] - 1,
        steps=count,
        device=visible.device,
    ).long()
    samples = visible.index_select(-1, sample_indices)
    metrics = torch.stack(
        [
            visible.mean(dim=-1),
            visible.std(dim=-1, unbiased=False),
            visible.min(dim=-1).values,
            visible.max(dim=-1).values,
            torch.linalg.vector_norm(visible, dim=-1),
            torch.sqrt(torch.mean(visible.square(), dim=-1)),
            (visible == 0).float().mean(dim=-1),
        ],
        dim=-1,
    )
    combined = torch.cat([metrics, samples], dim=-1).cpu().tolist()
    tokens = []
    for row in combined:
        tokens.append(
            {
                "shape": original_shape,
                "mean": round(float(row[0]), 6),
                "std": round(float(row[1]), 6),
                "min": round(float(row[2]), 6),
                "max": round(float(row[3]), 6),
                "norm": round(float(row[4]), 6),
                "rms": round(float(row[5]), 6),
                "zero_fraction": round(float(row[6]), 6),
                "sample": [round(float(item), 6) for item in row[7:]],
            }
        )
    return {
        "shape": original_shape,
        "total_tokens": total_tokens,
        "start_index": start_index,
        "tokens": tokens,
    }


class QwenTraceEngine:
    """Lazy-loaded model plus activation hooks and exact weight access."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self.tokenizer: Any | None = None
        self.model: Any | None = None
        self.device_name: str | None = None
        self._trace_mode = "compact"
        self._capture_series = False
        self._capture: dict[int, dict[str, Any]] = {}
        self._output_capture: dict[str, Any] = {}
        self._handles: list[Any] = []
        self.lock = threading.Lock()

    def load(self) -> None:
        if self.model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("未检测到 CUDA GPU；visual_v0 为 GPU-only。")
        if not self.model_path.is_dir():
            raise RuntimeError(f"模型目录不存在：{self.model_path}")

        self.device_name = torch.cuda.get_device_name(0)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        ).to("cuda")
        self.model.eval()
        self._register_hooks()

    def _register_hooks(self) -> None:
        assert self.model is not None
        for layer_index, layer in enumerate(self.model.model.layers):
            self._handles.append(
                layer.register_forward_pre_hook(
                    self._pre_hook(layer_index, "residual_in")
                )
            )
            self._handles.append(
                layer.self_attn.register_forward_hook(
                    self._forward_hook(layer_index, "attention")
                )
            )
            self._handles.append(
                layer.input_layernorm.register_forward_hook(
                    self._forward_hook(layer_index, "attention_norm")
                )
            )
            self._handles.append(
                layer.post_attention_layernorm.register_forward_pre_hook(
                    self._pre_hook(layer_index, "residual_mid")
                )
            )
            self._handles.append(
                layer.post_attention_layernorm.register_forward_hook(
                    self._forward_hook(layer_index, "mlp_norm")
                )
            )
            self._handles.append(
                layer.mlp.register_forward_hook(
                    self._forward_hook(layer_index, "mlp")
                )
            )
            self._handles.append(
                layer.register_forward_hook(
                    self._forward_hook(layer_index, "residual_out")
                )
            )

            detailed_modules = {
                "q_proj": layer.self_attn.q_proj,
                "k_proj": layer.self_attn.k_proj,
                "v_proj": layer.self_attn.v_proj,
                "o_proj": layer.self_attn.o_proj,
                "gate_proj": layer.mlp.gate_proj,
                "up_proj": layer.mlp.up_proj,
                "down_proj": layer.mlp.down_proj,
            }
            if hasattr(layer.self_attn, "q_norm"):
                detailed_modules["q_norm"] = layer.self_attn.q_norm
            if hasattr(layer.self_attn, "k_norm"):
                detailed_modules["k_norm"] = layer.self_attn.k_norm
            for name, module in detailed_modules.items():
                self._handles.append(
                    module.register_forward_hook(
                        self._forward_hook(layer_index, name, detailed_only=True)
                    )
                )
        self._handles.append(
            self.model.model.norm.register_forward_hook(
                self._output_forward_hook("final_norm")
            )
        )

    def _pre_hook(self, layer_index: int, name: str):
        def capture(_module: Any, inputs: tuple[Any, ...]) -> None:
            if self._trace_mode == "off" or not inputs:
                return
            summary = (
                tensor_series_summary(inputs[0])
                if self._capture_series
                else tensor_summary(inputs[0])
            )
            if summary is not None:
                self._capture.setdefault(layer_index, {})[name] = summary

        return capture

    def _forward_hook(
        self, layer_index: int, name: str, detailed_only: bool = False
    ):
        def capture(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            if self._trace_mode == "off":
                return
            if detailed_only and self._trace_mode != "detailed":
                return
            summary = (
                tensor_series_summary(output)
                if self._capture_series
                else tensor_summary(output)
            )
            if summary is not None:
                self._capture.setdefault(layer_index, {})[name] = summary

        return capture

    def _output_forward_hook(self, name: str):
        def capture(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            if self._trace_mode == "off":
                return
            summary = (
                tensor_series_summary(output)
                if self._capture_series
                else tensor_summary(output)
            )
            if summary is not None:
                self._output_capture[name] = summary

        return capture

    @contextmanager
    def capture(self, mode: str, series: bool = False) -> Iterator[None]:
        self._capture = {}
        self._output_capture = {}
        self._trace_mode = mode
        self._capture_series = series
        try:
            yield
        finally:
            self._trace_mode = "off"
            self._capture_series = False

    def consume_trace(self) -> list[dict[str, Any]]:
        trace = [
            {"layer": layer_index, "modules": modules}
            for layer_index, modules in sorted(self._capture.items())
        ]
        self._capture = {}
        return trace

    def consume_output_trace(self) -> dict[str, Any]:
        trace = self._output_capture
        self._output_capture = {}
        return trace

    def model_info(self) -> dict[str, Any]:
        self.load()
        assert self.model is not None
        assert self.tokenizer is not None
        config = self.model.config
        parameters = []
        total = 0
        for name, parameter in self.model.named_parameters():
            size = parameter.numel()
            total += size
            parameters.append(
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "count": size,
                    "dtype": str(parameter.dtype).replace("torch.", ""),
                }
            )
        return {
            "name": "Qwen3-0.6B",
            "path": str(self.model_path),
            "device": self.device_name,
            "architecture": type(self.model).__name__,
            "layers": int(config.num_hidden_layers),
            "hidden_size": int(config.hidden_size),
            "intermediate_size": int(config.intermediate_size),
            "attention_heads": int(config.num_attention_heads),
            "kv_heads": int(config.num_key_value_heads),
            "vocab_size": int(config.vocab_size),
            "context_length": int(config.max_position_embeddings),
            "parameter_count": total,
            "parameters": parameters,
        }

    def weight_slice(
        self, name: str, offset: int, limit: int
    ) -> dict[str, Any]:
        self.load()
        assert self.model is not None
        named_parameters = dict(self.model.named_parameters())
        if name not in named_parameters:
            raise KeyError(name)

        import torch

        parameter = named_parameters[name].detach()
        flat = parameter.reshape(-1)
        offset = max(0, min(offset, flat.numel()))
        limit = max(1, min(limit, 1024))
        end = min(offset + limit, flat.numel())
        values = flat[offset:end].float().cpu()
        global_float = parameter.float()
        return {
            "name": name,
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype).replace("torch.", ""),
            "count": parameter.numel(),
            "offset": offset,
            "next_offset": end if end < flat.numel() else None,
            "values": [round(float(item), 7) for item in values.tolist()],
            "stats": {
                "mean": round(float(global_float.mean().item()), 7),
                "std": round(float(global_float.std(unbiased=False).item()), 7),
                "min": round(float(global_float.min().item()), 7),
                "max": round(float(global_float.max().item()), 7),
                "norm": round(
                    float(torch.linalg.vector_norm(global_float).item()), 7
                ),
            },
        }
