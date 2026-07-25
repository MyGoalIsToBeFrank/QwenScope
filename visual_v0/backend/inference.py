"""Deterministic generation, prefill/decode tracing, and SSE serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from visual_v0.backend.runs import RunRecord, run_store
from visual_v0.backend.runtime import engine
from visual_v0.backend.schemas import AuditRequest, GenerateRequest


def sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def trace_at_position(
    series_layers: list[dict[str, Any]], position: int
) -> list[dict[str, Any]]:
    result = []
    for layer in series_layers:
        modules = {}
        for name, series in layer["modules"].items():
            tokens = series.get("tokens", [])
            if tokens:
                modules[name] = tokens[position]
        result.append({"layer": layer["layer"], "modules": modules})
    return result


def summaries_at_position(
    series_modules: dict[str, Any], position: int
) -> dict[str, Any]:
    result = {}
    for name, series in series_modules.items():
        tokens = series.get("tokens", [])
        if tokens:
            result[name] = tokens[position]
    return result


def sample_next_token(
    logits: Any, temperature: float, top_p: float
) -> tuple[Any, list[dict[str, Any]]]:
    import torch

    logits = logits.float()
    if logits.ndim > 1:
        logits = logits[0]
    probabilities = torch.softmax(logits, dim=-1)
    top_probabilities, top_ids = torch.topk(probabilities, k=5)
    candidates = [
        {"id": int(token_id), "probability": round(float(probability), 6)}
        for token_id, probability in zip(
            top_ids.tolist(), top_probabilities.tolist(), strict=True
        )
    ]
    if temperature <= 0:
        return torch.argmax(logits, dim=-1).view(1, 1), candidates

    scaled = logits / temperature
    sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
    sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(sorted_probabilities, dim=-1)
    remove = cumulative > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_logits[remove] = -torch.inf
    filtered = torch.full_like(scaled, -torch.inf)
    filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    sampled = torch.multinomial(
        torch.softmax(filtered, dim=-1), num_samples=1
    ).view(1, 1)
    return sampled, candidates


def cache_metadata(cache: Any) -> dict[str, Any]:
    if cache is None:
        return {"layers": 0, "sequence_length": 0, "bytes": 0}
    sequence_length = (
        int(cache.get_seq_length()) if hasattr(cache, "get_seq_length") else 0
    )
    layers = getattr(cache, "layers", [])
    byte_count = 0
    for layer in layers:
        for name in ("keys", "values"):
            tensor = getattr(layer, name, None)
            if tensor is not None:
                byte_count += tensor.numel() * tensor.element_size()
    return {
        "layers": len(layers),
        "sequence_length": sequence_length,
        "bytes": byte_count,
    }


def attention_summaries(
    attentions: tuple[Any, ...] | None,
    series: bool,
    max_tokens: int = 128,
) -> dict[int, dict[str, Any]]:
    """Summarize eager attention by query position without shipping matrices."""

    import torch

    if not attentions:
        return {}
    result: dict[int, dict[str, Any]] = {}
    for layer_index, attention in enumerate(attentions):
        if attention is None:
            continue
        weights = attention.detach()[0].float()
        query_count = int(weights.shape[-2])
        key_value_length = int(weights.shape[-1])
        absolute_query_start = max(0, key_value_length - query_count)
        start_index = max(0, query_count - max_tokens) if series else query_count - 1
        visible = weights[:, start_index:, :]
        entropy = -(
            visible * torch.log(visible.clamp_min(torch.finfo(visible.dtype).tiny))
        ).sum(dim=-1)
        mean_pattern = visible.mean(dim=0)
        top_count = min(5, mean_pattern.shape[-1])
        top_values, top_indices = torch.topk(
            mean_pattern, k=top_count, dim=-1
        )
        entropy_cpu = entropy.transpose(0, 1).cpu().tolist()
        values_cpu = top_values.cpu().tolist()
        indices_cpu = top_indices.cpu().tolist()
        tokens = []
        for query_offset in range(len(values_cpu)):
            head_entropy = entropy_cpu[query_offset]
            tokens.append(
                {
                    "shape": list(attention.shape),
                    "query_position": (
                        absolute_query_start + start_index + query_offset
                    ),
                    "key_value_length": key_value_length,
                    "mean_entropy": round(
                        float(sum(head_entropy) / len(head_entropy)), 6
                    ),
                    "head_entropy": [
                        round(float(value), 6) for value in head_entropy
                    ],
                    "top_sources": [
                        {
                            "position": int(position),
                            "weight": round(float(value), 6),
                        }
                        for position, value in zip(
                            indices_cpu[query_offset],
                            values_cpu[query_offset],
                            strict=True,
                        )
                    ],
                }
            )
        result[layer_index] = {
            "shape": list(attention.shape),
            "total_tokens": query_count,
            "start_index": start_index,
            "tokens": tokens,
        }
    return result


def attach_attention_patterns(
    captured_layers: list[dict[str, Any]],
    patterns: dict[int, dict[str, Any]],
    series: bool,
) -> None:
    for layer in captured_layers:
        pattern = patterns.get(layer["layer"])
        if pattern is None:
            continue
        layer["modules"]["attention_pattern"] = (
            pattern if series else pattern["tokens"][-1]
        )


def runtime_metadata() -> dict[str, Any]:
    import torch
    import transformers

    assert engine.model is not None
    assert engine.tokenizer is not None
    metadata_path = (
        Path(engine.model_path)
        / ".cache"
        / "huggingface"
        / "download"
        / "model.safetensors.metadata"
    )
    metadata_lines = (
        metadata_path.read_text(encoding="utf-8").splitlines()
        if metadata_path.is_file()
        else []
    )
    return {
        "model_name": "Qwen3-0.6B",
        "model_path": str(engine.model_path),
        "model_revision": metadata_lines[0] if metadata_lines else None,
        "weight_sha256": metadata_lines[1] if len(metadata_lines) > 1 else None,
        "model_class": type(engine.model).__name__,
        "model_variant": "Instruct/Post-trained",
        "tokenizer_class": type(engine.tokenizer).__name__,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": str(next(engine.model.parameters()).dtype).replace("torch.", ""),
        "quantization": None,
        "attention_backend": getattr(
            engine.model.config, "_attn_implementation", "unknown"
        ),
        "cuda_device": engine.device_name,
    }


def audit_instrumentation(request: AuditRequest) -> dict[str, Any]:
    """Verify that passive hooks do not change eager-backend logits."""

    import torch

    engine.load()
    assert engine.model is not None
    assert engine.tokenizer is not None
    messages = [message.model_dump() for message in request.messages]
    encoded = engine.tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=request.thinking,
        return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        with engine.capture("off"):
            baseline = engine.model(
                **encoded,
                use_cache=False,
                output_attentions=False,
            ).logits[:, -1, :].float()
        with engine.capture("detailed"):
            observed = engine.model(
                **encoded,
                use_cache=False,
                output_attentions=False,
            ).logits[:, -1, :].float()
    engine.consume_trace()
    engine.consume_output_trace()
    difference = (baseline - observed).abs()
    cosine = torch.nn.functional.cosine_similarity(
        baseline, observed, dim=-1
    ).item()
    max_abs = float(difference.max().item())
    return {
        "passed": max_abs <= request.tolerance,
        "tolerance": request.tolerance,
        "max_abs_difference": max_abs,
        "mean_abs_difference": float(difference.mean().item()),
        "cosine_similarity": float(cosine),
        "attention_backend": getattr(
            engine.model.config, "_attn_implementation", "unknown"
        ),
        "scope": (
            "验证 passive hooks 在同一 eager backend 下不改变 logits；"
            "不比较 eager 与 SDPA/FlashAttention 的数值差异。"
        ),
    }


def recorded_event(
    record: RunRecord, event: str, payload: dict[str, Any]
) -> str:
    run_store.append(record, event, payload)
    return sse(event, payload)


def generation_stream(request: GenerateRequest) -> Iterator[str]:
    import torch

    record: RunRecord | None = None
    with engine.lock:
        try:
            engine.load()
            assert engine.model is not None
            assert engine.tokenizer is not None
            model = engine.model
            tokenizer = engine.tokenizer
            torch.manual_seed(request.seed)
            torch.cuda.manual_seed_all(request.seed)
            messages = [message.model_dump() for message in request.messages]
            record = run_store.begin(
                request.model_dump(),
                runtime_metadata(),
            )

            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=request.thinking,
                return_tensors="pt",
            ).to("cuda")
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
            prompt_ids = input_ids[0].tolist()
            past_key_values = None
            generated: list[int] = []

            yield recorded_event(
                record,
                "start",
                {
                    "run_id": record.id,
                    "prompt_tokens": len(prompt_ids),
                    "prompt_token_ids": prompt_ids,
                    "trace_mode": request.trace_mode,
                    "thinking": request.thinking,
                    "seed": request.seed,
                    "max_new_tokens": request.max_new_tokens,
                    "record_full_logits": request.record_full_logits,
                    "metadata": record.metadata,
                },
            )

            for step in range(request.max_new_tokens):
                model_inputs: dict[str, Any] = {
                    "input_ids": input_ids if step == 0 else input_ids[:, -1:],
                    "past_key_values": past_key_values,
                    "use_cache": True,
                    "output_attentions": request.trace_mode == "detailed",
                }
                if attention_mask is not None:
                    model_inputs["attention_mask"] = attention_mask

                is_prefill = step == 0
                with engine.capture(request.trace_mode, series=is_prefill):
                    with torch.inference_mode():
                        output = model(**model_inputs)

                captured_layers = engine.consume_trace()
                captured_output = engine.consume_output_trace()
                attach_attention_patterns(
                    captured_layers,
                    attention_summaries(
                        output.attentions,
                        series=is_prefill,
                    ),
                    series=is_prefill,
                )
                kv_cache = cache_metadata(output.past_key_values)
                if is_prefill:
                    visible_start = max(0, len(prompt_ids) - 128)
                    visible_ids = prompt_ids[visible_start:]
                    yield recorded_event(
                        record,
                        "prefill",
                        {
                            "total_tokens": len(prompt_ids),
                            "start_index": visible_start,
                            "truncated": visible_start > 0,
                            "kv_cache": kv_cache,
                            "tokens": [
                                {
                                    "id": int(token_id),
                                    "text": tokenizer.decode(
                                        [token_id],
                                        skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False,
                                    ),
                                }
                                for token_id in visible_ids
                            ],
                            "layers": captured_layers,
                            "output_modules": captured_output,
                        },
                    )
                    token_layers = trace_at_position(captured_layers, -1)
                    token_output = summaries_at_position(captured_output, -1)
                else:
                    token_layers = captured_layers
                    token_output = captured_output

                logits = output.logits[:, -1, :]
                if request.record_full_logits:
                    run_store.append_logits(record, logits)
                next_token, candidates = sample_next_token(
                    logits, request.temperature, request.top_p
                )
                token_id = int(next_token.item())
                generated.append(token_id)
                token_text = tokenizer.decode(
                    [token_id],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                for candidate in candidates:
                    candidate["token"] = tokenizer.decode(
                        [candidate["id"]],
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )

                yield recorded_event(
                    record,
                    "token",
                    {
                        "step": step,
                        "id": token_id,
                        "text": token_text,
                        "decision_position": len(prompt_ids) + step - 1,
                        "generated_position": len(prompt_ids) + step,
                        "candidates": candidates,
                        "logits": {
                            "shape": list(logits.shape),
                            "norm": round(float(logits.float().norm().item()), 6),
                            "logsumexp": round(
                                float(torch.logsumexp(logits.float(), dim=-1).item()),
                                6,
                            ),
                            "full_recorded": request.record_full_logits,
                        },
                        "kv_cache": kv_cache,
                        "layers": token_layers,
                        "output_modules": token_output,
                    },
                )

                past_key_values = output.past_key_values
                input_ids = torch.cat([input_ids, next_token], dim=-1)
                if attention_mask is not None:
                    attention_mask = torch.cat(
                        [
                            attention_mask,
                            torch.ones(
                                (attention_mask.shape[0], 1),
                                device=attention_mask.device,
                                dtype=attention_mask.dtype,
                            ),
                        ],
                        dim=-1,
                    )
                if token_id == tokenizer.eos_token_id:
                    break

            text = tokenizer.decode(generated, skip_special_tokens=True)
            done = {
                "run_id": record.id,
                "text": text,
                "generated_tokens": len(generated),
            }
            yield recorded_event(record, "done", done)
            run_store.finish(record)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            payload = {
                "message": (
                    "CUDA 显存不足。请缩短输入、减少生成 token，"
                    "或切换到概览模式。"
                )
            }
            if record is not None:
                yield recorded_event(record, "error", payload)
                run_store.finish(record, "error")
            else:
                yield sse("error", payload)
        except Exception as exc:
            payload = {"message": str(exc)}
            if record is not None:
                yield recorded_event(record, "error", payload)
                run_store.finish(record, "error")
            else:
                yield sse("error", payload)
