"""Capability registry; unavailable research artifacts are never simulated."""

from __future__ import annotations

from typing import Any


def plugin_capabilities() -> dict[str, dict[str, Any]]:
    return {
        "clt_sae": {
            "available": False,
            "status": "artifact_required",
            "reason": "需要 Qwen3-0.6B 对应的 CLT/SAE 权重与特征元数据。",
            "interface": "RepresentationPlugin",
        },
        "circuit_tracer": {
            "available": False,
            "status": "artifact_required",
            "reason": "需要 CLT replacement model；必须保留 error nodes 和 attribution coverage。",
            "interface": "RepresentationPlugin",
        },
        "j_lens": {
            "available": False,
            "status": "artifact_required",
            "reason": "需要与当前模型 revision 对齐的 J-Lens/J-Space artifact。",
            "interface": "RepresentationPlugin",
        },
        "activation_patching": {
            "available": False,
            "status": "implementation_planned",
            "reason": "P1：将作为独立 InterventionPlugin 接入。",
            "interface": "InterventionPlugin",
        },
    }

