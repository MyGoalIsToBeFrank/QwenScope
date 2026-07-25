"""Typed API contracts for the QwenScope backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=20_000)


class GenerateRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=64)
    max_new_tokens: int = Field(default=2048, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.8, gt=0.0, le=1.0)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    thinking: bool = False
    trace_mode: Literal["compact", "detailed"] = "compact"
    record_full_logits: bool = False
    interventions: list[dict[str, object]] = Field(default_factory=list)


class AuditRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=64)
    thinking: bool = False
    tolerance: float = Field(default=1e-5, gt=0.0, le=0.01)
