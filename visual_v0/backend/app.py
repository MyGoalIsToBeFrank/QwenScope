"""FastAPI composition layer for the independent QwenScope backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from visual_v0.backend.inference import (
    audit_instrumentation,
    generation_stream,
    sse,
)
from visual_v0.backend.plugins import plugin_capabilities
from visual_v0.backend.runs import run_store
from visual_v0.backend.runtime import engine
from visual_v0.backend.schemas import AuditRequest, GenerateRequest


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"

app = FastAPI(title="QwenScope visual_v0", version="0.3.0")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready" if engine.model is not None else "not_loaded",
        "model_path": str(engine.model_path),
        "backend": "visual_v0.backend",
    }


@app.get("/api/capabilities")
def capabilities() -> dict[str, Any]:
    return {
        "available": {
            "prefill_trace": True,
            "decode_trace": True,
            "residual_network": True,
            "qkvo_projections": True,
            "kv_cache_metadata": True,
            "full_logits_record": True,
            "deterministic_replay": True,
            "hook_neutrality_audit": True,
            "weight_browser": True,
        },
        "planned": {
            "dual_run_comparison": "P1",
            "activation_patching": "P1",
            "clt_sae": "requires external CLT artifacts",
            "circuit_tracer": "requires CLT replacement model",
            "j_lens": "requires J-Lens/J-Space artifact",
        },
        "plugins": plugin_capabilities(),
        "visual_encoding": {
            "node_fill": "activation scale",
            "edge_width": "relative write magnitude",
            "outline_flash": "new update",
            "causal_marker": "reserved for intervention-validated evidence",
        },
    }


@app.get("/api/model")
def model_info() -> dict[str, Any]:
    try:
        return engine.model_info()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/weights")
def weights(
    name: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=128, ge=1, le=1024),
) -> dict[str, Any]:
    try:
        return engine.weight_slice(name, offset, limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"参数不存在：{name}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/generate")
def generate(request: GenerateRequest) -> StreamingResponse:
    return StreamingResponse(
        generation_stream(request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/audit")
def audit(request: AuditRequest) -> dict[str, Any]:
    with engine.lock:
        try:
            return audit_instrumentation(request)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/runs")
def list_runs() -> list[dict[str, Any]]:
    return run_store.list()


@app.get("/api/runs/{run_id}")
def get_run(
    run_id: str,
    include_events: bool = Query(default=False),
) -> dict[str, Any]:
    try:
        return run_store.get(run_id).public(include_events=include_events)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="运行记录不存在") from exc


@app.get("/api/runs/{run_id}/replay")
def replay_run(run_id: str) -> StreamingResponse:
    try:
        events = list(run_store.replay(run_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="运行记录不存在") from exc

    def stream():
        for event, payload in events:
            yield sse(event, {**payload, "replay": True})

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/api/runs/{run_id}/logits/{step}")
def run_logits(
    run_id: str,
    step: int,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=256, ge=1, le=2048),
) -> dict[str, Any]:
    try:
        return run_store.logit_slice(run_id, step, offset, limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="运行记录不存在") from exc
    except IndexError as exc:
        raise HTTPException(status_code=404, detail="Logit step 不存在") from exc


@app.get("/api/runs/{run_id}/export")
def export_run(run_id: str) -> JSONResponse:
    try:
        payload = run_store.export_json(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="运行记录不存在") from exc
    return JSONResponse(
        content={"filename": f"qwenscope-{run_id}.json", "json": payload}
    )


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
