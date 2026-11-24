"""Tests for RemotePerceptionAdapter, DecisionModelAdapter policy gate, and LiteLLM adapter."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from visual_entity_core import (
    DecisionResult,
    PolicyConfig,
    RemotePerceptionAdapter,
    ShortBufferTracker,
    classify_episode,
    derive_episodes_for_run,
    import_records,
    ingest_from_adapter,
    init_db,
    seed_entity_from_episode,
)
from visual_entity_core.adapters.litellm_decision import _extract_json_object


class _MockRemoteServer:
    def __init__(self, *, async_mode: bool = False) -> None:
        self.async_mode = async_mode
        self.polls = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = json.loads(self.rfile.read(n).decode("utf-8"))
                if outer.async_mode:
                    body = {"status": "pending", "poll_url": f"{outer.base_url}/jobs/1"}
                else:
                    body = outer._payload()
                raw = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                outer.polls += 1
                if outer.polls < 2:
                    body = {"status": "running", "poll_url": f"{outer.base_url}/jobs/1"}
                else:
                    body = {"status": "completed", "result": outer._payload()}
                raw = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    @staticmethod
    def _payload() -> dict[str, Any]:
        return {
            "media_size_wh": [320, 240],
            "fps": 2.0,
            "observations": [
                {
                    "frame_index": 0,
                    "class_name": "cup",
                    "bbox_xyxy": [20, 20, 120, 120],
                    "confidence": 0.9,
                },
                {
                    "frame_index": 1,
                    "class_name": "cup",
                    "bbox_xyxy": [25, 22, 125, 122],
                    "confidence": 0.88,
                },
            ],
        }

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


class _FakeDecisionAdapter:
    def __init__(self, result: DecisionResult) -> None:
        self._res = result

    def decide(self, **kwargs: Any) -> DecisionResult:
        return self._res


def test_remote_perception_async_poll_with_short_buffer_tracker(tmp_path: Path) -> None:
    img_path = tmp_path / "img.png"
    Image.new("RGB", (320, 240), (120, 120, 120)).save(img_path)
    srv = _MockRemoteServer(async_mode=True)
    try:
        adapter = RemotePerceptionAdapter(
            endpoint_url=f"{srv.base_url}/detect",
            poll_interval_s=0.01,
            tracker=ShortBufferTracker(max_gap_seconds=1.0),
        )
        db = tmp_path / "remote.sqlite3"
        conn = init_db(db, reset=True)
        try:
            res = ingest_from_adapter(
                conn,
                adapter=adapter,
                media_path=img_path,
                out_records_json=tmp_path / "records.json",
                prompt="cup",
            )
            assert srv.polls == 2
            assert res["import"]["observations_imported"] == 2
            assert res["import"]["tracks_imported"] == 1  # tracker linked frame 0 -> 1
            assert res["episodes"]["episodes_total"] == 1
        finally:
            conn.close()
    finally:
        srv.close()


def test_fail_closed_policy_blocks_argmax_mismatch_and_uncalibrated_when_required(
    tmp_path: Path,
) -> None:
    p0 = tmp_path / "f0.png"
    p1 = tmp_path / "f1.png"
    Image.new("RGB", (200, 200), (200, 40, 40)).save(p0)
    Image.new("RGB", (200, 200), (40, 40, 200)).save(p1)

    recs = {
        "model": "test",
        "media": "f0.png",
        "media_kind": "image",
        "media_size_wh": [200, 200],
        "fps": 2.0,
        "prompt": "mug",
        "observations": [
            {
                "object_id": "0",
                "frame_index": 0,
                "class_name": "mug",
                "bbox_xyxy": [20, 20, 100, 100],
                "confidence": 0.9,
                "keyframe_path": str(p0),
            },
            {
                "object_id": "0",
                "frame_index": 10,
                "class_name": "mug",
                "bbox_xyxy": [20, 20, 100, 100],
                "confidence": 0.9,
                "keyframe_path": str(p1),
            },
        ],
    }
    db = tmp_path / "pol.sqlite3"
    conn = init_db(db, reset=True)
    try:
        imp = import_records(conn, recs, source_json_path=tmp_path / "recs.json")
        der = derive_episodes_for_run(conn, run_id=imp["run_id"], gap_seconds=1.5)
        ep0, ep1 = der["episodes"][0]["episode_id"], der["episodes"][1]["episode_id"]
        seed_entity_from_episode(conn, episode_id=ep0, entity_id="ent_001")

        # 1. choice disagrees with argmax(probabilities) -> MUST abstain
        bad_argmax = _FakeDecisionAdapter(
            DecisionResult(
                choice="entity_1",
                probabilities={"entity_1": 0.30, "none": 0.70},
                calibrated=True,
                requested_model="fake",
            )
        )
        r1 = classify_episode(conn, episode_id=ep1, decision_adapter=bad_argmax)
        assert r1["policy_outcome"] == "uncertain_unlinked"
        assert r1["episode_link_id"] is None

        # 2. Uncalibrated VLM blocked when require_calibrated=True
        uncal = _FakeDecisionAdapter(
            DecisionResult(
                choice="entity_1",
                probabilities={"entity_1": 0.92, "none": 0.08},
                calibrated=False,
                requested_model="fake-vlm",
            )
        )
        r2 = classify_episode(
            conn,
            episode_id=ep1,
            decision_adapter=uncal,
            policy=PolicyConfig(require_calibrated=True),
        )
        assert r2["policy_outcome"] == "uncertain_unlinked"

        # 3. Valid confident calibrated match -> proposed_link (never auto-accepted!)
        good = _FakeDecisionAdapter(
            DecisionResult(
                choice="entity_1",
                probabilities={"entity_1": 0.88, "none": 0.12},
                choice_confidence=0.88,
                any_match_noul=0.90,
                calibrated=True,
                requested_model="fake-jev",
            )
        )
        r3 = classify_episode(conn, episode_id=ep1, decision_adapter=good)
        assert r3["policy_outcome"] == "proposed_link"
        assert r3["chosen_entity_id"] == "ent_001"
        status = conn.execute(
            "SELECT status FROM entity_episode_links WHERE episode_link_id = ?",
            (r3["episode_link_id"],),
        ).fetchone()[0]
        assert status == "proposed"

        # 4. Single-query v_episode_judgments_audit exposes judgment + link status cleanly
        aud = conn.execute(
            "SELECT query_episode_id, chosen_entity_id, current_link_status, calibrated "
            "FROM v_episode_judgments_audit WHERE judgment_id = ?",
            (r3["judgment_id"],),
        ).fetchone()
        assert aud is not None
        assert aud["query_episode_id"] == ep1
        assert aud["chosen_entity_id"] == "ent_001"
        assert aud["current_link_status"] == "proposed"
        assert aud["calibrated"] == 1
    finally:
        conn.close()


def test_extract_json_object_handles_fences() -> None:
    txt = 'Here is the answer:\n```json\n{"choice": "none", "probabilities": {"none": 0.9}}\n```'
    parsed = _extract_json_object(txt)
    assert parsed["choice"] == "none"
