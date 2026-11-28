"""Dependency-light generic HTTP/callable RemotePerceptionAdapter (stdlib urllib)."""

from __future__ import annotations

import base64
import json
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .store import probe_media_info, utc_now
from .tracking import ShortBufferTracker


@dataclass
class RemotePerceptionAdapter:
    """Call any HTTP perception service returning standard Layer 1 records JSON.

    Supports both:
      - Synchronous endpoints returning `{"observations": [...], ...}` directly.
      - Async job endpoints returning `{"status": "pending", "poll_url": "..."}` until
        `status == "completed"` and `result` (or top-level `observations`) is populated.
      - Optional Core `ShortBufferTracker` post-association when the remote detector emits
        per-frame boxes without `object_id`.
    """

    endpoint_url: str
    headers: dict[str, str] = field(default_factory=dict)
    timeout_s: float = 60.0
    poll_interval_s: float = 1.0
    max_poll_s: float = 300.0
    model_name: str = "remote-perception"
    tracker: ShortBufferTracker | None = None
    response_parser: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None

    def _http_json(self, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        req_headers = {"Accept": "application/json", **self.headers}
        data: bytes | None = None
        method = "GET"
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
            method = "POST"
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def run(
        self,
        media_path: Path,
        *,
        prompt: str | None = None,
        conf: float = 0.25,
        out_records_json: Path | None = None,
        inline_media_b64: bool = False,
        extra_payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "media_name": media_path.name,
            "media_path": str(media_path.resolve()),
            "prompt": prompt,
            "conf": conf,
            **(extra_payload or {}),
        }
        if inline_media_b64:
            payload["media_base64"] = base64.b64encode(media_path.read_bytes()).decode("ascii")

        resp = self._http_json(self.endpoint_url, payload=payload)

        # Handle async job polling contract cleanly
        deadline = time.monotonic() + self.max_poll_s
        while isinstance(resp, dict) and resp.get("status") in ("queued", "pending", "running"):
            poll_url = str(resp.get("poll_url") or "")
            if not poll_url:
                raise RuntimeError("Remote perception returned pending status without poll_url.")
            if time.monotonic() > deadline:
                raise TimeoutError(f"Remote perception job timed out after {self.max_poll_s}s.")
            time.sleep(self.poll_interval_s)
            resp = self._http_json(poll_url, payload=None)

        if resp.get("status") == "failed":
            raise RuntimeError(f"Remote perception job failed: {resp.get('error')}")

        raw_result = resp.get("result") if isinstance(resp.get("result"), dict) else resp
        if self.response_parser is not None:
            records = self.response_parser(raw_result, media_path)
        else:
            records = dict(raw_result)

        fps, w, h = probe_media_info(media_path)
        records.setdefault("timestamp_utc", utc_now())
        records.setdefault("model", self.model_name)
        records.setdefault("media", media_path.name)
        records.setdefault("media_path", str(media_path.resolve()))
        if "media_size_wh" not in records and w and h:
            records["media_size_wh"] = [w, h]
        if "fps" not in records and fps:
            records["fps"] = fps
        records.setdefault("prompt", prompt or "")
        records.setdefault("outcome", "completed")

        obs_list = records.get("observations") or []
        if (
            self.tracker is not None
            and obs_list
            and all(o.get("object_id") is None for o in obs_list)
        ):
            max_f = max(int(o.get("frame_index") or 0) for o in obs_list)
            per_frame: list[list[dict[str, Any]]] = [[] for _ in range(max_f + 1)]
            for o in obs_list:
                per_frame[int(o.get("frame_index") or 0)].append(o)
            sz = records.get("media_size_wh") or [w or 1, h or 1]
            tracked = self.tracker.track(
                per_frame,
                width=int(sz[0]),
                height=int(sz[1]),
                fps=float(records.get("fps") or 2.0),
            )
            records["observations"] = tracked

        records["tracks"] = sorted(
            {str(o.get("object_id", "0")) for o in records.get("observations") or []}
        )

        if out_records_json is not None:
            out_records_json.parent.mkdir(parents=True, exist_ok=True)
            out_records_json.write_text(json.dumps(records, indent=2), encoding="utf-8")
        return records
