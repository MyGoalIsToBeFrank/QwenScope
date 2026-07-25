"""Bounded, reproducible in-memory run records and deterministic replay."""

from __future__ import annotations

import base64
import json
import threading
import uuid
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator


VISUALIZER_VERSION = "visual_v0.3"


@dataclass
class RunRecord:
    id: str
    created_at: str
    request: dict[str, Any]
    metadata: dict[str, Any]
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    logit_blobs: list[bytes] = field(default_factory=list)
    logit_shape: list[int] | None = None
    status: str = "running"

    def public(self, include_events: bool = False) -> dict[str, Any]:
        result = {
            "id": self.id,
            "created_at": self.created_at,
            "status": self.status,
            "request": self.request,
            "metadata": self.metadata,
            "event_count": len(self.events),
            "logit_steps": len(self.logit_blobs),
            "logit_shape": self.logit_shape,
            "compressed_logit_bytes": sum(map(len, self.logit_blobs)),
        }
        if include_events:
            result["events"] = [
                {"event": event, "payload": payload}
                for event, payload in self.events
            ]
        return result


class RunStore:
    def __init__(self, max_runs: int = 8) -> None:
        self.max_runs = max_runs
        self._runs: OrderedDict[str, RunRecord] = OrderedDict()
        self._lock = threading.Lock()

    def begin(
        self, request: dict[str, Any], metadata: dict[str, Any]
    ) -> RunRecord:
        record = RunRecord(
            id=uuid.uuid4().hex[:12],
            created_at=datetime.now(timezone.utc).isoformat(),
            request=request,
            metadata={**metadata, "visualizer_version": VISUALIZER_VERSION},
        )
        with self._lock:
            self._runs[record.id] = record
            while len(self._runs) > self.max_runs:
                self._runs.popitem(last=False)
        return record

    def append(
        self, record: RunRecord, event: str, payload: dict[str, Any]
    ) -> None:
        record.events.append((event, payload))

    def append_logits(self, record: RunRecord, logits: Any) -> None:
        array = (
            logits.detach()
            .to(dtype=__import__("torch").float16)
            .cpu()
            .numpy()
        )
        record.logit_shape = list(array.shape)
        record.logit_blobs.append(zlib.compress(array.tobytes(), level=3))

    def finish(self, record: RunRecord, status: str = "complete") -> None:
        record.status = status

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                record.public()
                for record in reversed(list(self._runs.values()))
            ]

    def get(self, run_id: str) -> RunRecord:
        with self._lock:
            try:
                return self._runs[run_id]
            except KeyError as exc:
                raise KeyError(run_id) from exc

    def replay(self, run_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
        record = self.get(run_id)
        yield from record.events

    def logit_slice(
        self, run_id: str, step: int, offset: int, limit: int
    ) -> dict[str, Any]:
        import numpy as np

        record = self.get(run_id)
        if step < 0 or step >= len(record.logit_blobs):
            raise IndexError(step)
        values = np.frombuffer(
            zlib.decompress(record.logit_blobs[step]), dtype=np.float16
        )
        offset = max(0, min(offset, len(values)))
        end = min(offset + max(1, min(limit, 2048)), len(values))
        return {
            "run_id": run_id,
            "step": step,
            "shape": record.logit_shape,
            "offset": offset,
            "next_offset": end if end < len(values) else None,
            "values": values[offset:end].astype("float32").tolist(),
        }

    def export_json(self, run_id: str) -> str:
        record = self.get(run_id)
        data = record.public(include_events=True)
        data["full_logits_zlib_base64"] = [
            base64.b64encode(blob).decode("ascii")
            for blob in record.logit_blobs
        ]
        return json.dumps(data, ensure_ascii=False)


run_store = RunStore()
