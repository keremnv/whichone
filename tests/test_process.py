"""Tests for unattended System-One-only linking (process_runs) and identity export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from visual_entity_core import (
    AutoLinkPolicy,
    DecisionResult,
    derive_episodes_for_run,
    export_identities,
    import_records,
    init_db,
    process_runs,
)


class _ScriptedAdapter:
    """Returns queued results in order and records how many candidates each call saw."""

    def __init__(self, results: list[DecisionResult]) -> None:
        self._results = list(results)
        self.calls: list[int] = []

    def decide(self, **kwargs: Any) -> DecisionResult:
        self.calls.append(len(kwargs["candidates"]))
        if not self._results:
            raise RuntimeError("no scripted result left")
        return self._results.pop(0)


def _res(choice: str, p: float, cost: float = 0.001) -> DecisionResult:
    rest = 1.0 - p
    probs = {
        "entity_1": p if choice == "entity_1" else rest,
        "none": p if choice == "none" else rest,
    }
    return DecisionResult(
        choice=choice, probabilities=probs, calibrated=True, requested_model="fake", cost_usd=cost
    )


def _obs(track: str, frames: list[int], cls: str, img: Path) -> list[dict[str, Any]]:
    return [
        {
            "object_id": track,
            "frame_index": f,
            "class_name": cls,
            "bbox_xyxy": [20, 20, 100, 100],
            "confidence": 0.9,
            "keyframe_path": str(img),
        }
        for f in frames
    ]


def _build(tmp_path: Path):
    img = tmp_path / "frame.png"
    Image.new("RGB", (200, 200), (180, 60, 60)).save(img)
    observations = (
        _obs("A", [0, 1, 2, 3], "mug", img)  # ep A0
        + _obs("B", [0, 1, 2], "mug", img)  # concurrent with A0
        + _obs("C", [10, 11, 12], "mug", img)  # same mug as A, returns
        + _obs("D", [20, 21, 22], "mug", img)  # ambiguous -> abstain
        + _obs("E", [30, 31, 32], "bottle", img)  # other class -> no candidates
        + _obs("A", [50, 51, 52], "mug", img)  # A again after a gap (episode A1)
        + _obs("F", [60], "mug", img)  # too short (min_obs=3) -> skipped
    )
    recs = {
        "model": "test",
        "media": "frame.png",
        "media_kind": "image",
        "media_size_wh": [200, 200],
        "fps": 2.0,
        "prompt": "mug",
        "observations": observations,
    }
    conn = init_db(tmp_path / "proc.sqlite3", reset=True)
    imp = import_records(conn, recs, source_json_path=tmp_path / "recs.json")
    derive_episodes_for_run(conn, run_id=imp["run_id"], gap_seconds=1.5)
    return conn, int(imp["run_id"])


def test_process_runs_bootstrap_concurrency_gate_and_abstention(tmp_path: Path) -> None:
    conn, run_id = _build(tmp_path)
    try:
        adapter = _ScriptedAdapter(
            [_res("entity_1", 0.95), _res("entity_1", 0.70), _res("entity_1", 0.70)]
        )
        out = process_runs(conn, run_ids=[run_id], decision_adapter=adapter)
        assert out["stopped_reason"] is None
        # A0, B0 (concurrent -> A excluded), E0 (other class) bootstrap without a model call.
        assert out["outcomes"] == {
            "bootstrap_new_entity": 3,
            "auto_linked": 1,
            "uncertain_unlinked": 2,
        }
        assert out["decisions"] == 3
        assert adapter.calls == [2, 2, 2]
        assert abs(out["cost_usd"] - 0.003) < 1e-9

        linked = conn.execute(
            """
            SELECT t.native_track_id, l.entity_id, l.source FROM entity_episode_links l
            JOIN appearance_episodes ep ON ep.episode_id = l.episode_id
            JOIN native_tracks t ON t.track_pk = ep.track_pk
            WHERE l.status = 'accepted' ORDER BY ep.start_frame, t.native_track_id
            """
        ).fetchall()
        got = [(r[0], r[1], r[2]) for r in linked]
        assert got == [
            ("A", "ent_001", "bootstrap_no_candidates"),
            ("B", "ent_002", "bootstrap_no_candidates"),
            ("C", "ent_001", "system_one_auto"),
            ("E", "ent_003", "bootstrap_no_candidates"),
        ]

        # Re-running is idempotent: judged and resolved episodes are skipped.
        again = process_runs(conn, run_ids=[run_id], decision_adapter=_ScriptedAdapter([]))
        assert again["episodes_pending"] == 0 and again["decisions"] == 0

        rows = export_identities(conn, [run_id])
        by_track: dict[str, set[tuple[str, str]]] = {}
        for r in rows:
            by_track.setdefault(r["native_track_id"], set()).add(
                (r["identity"], r["identity_source"])
            )
        assert by_track["C"] == {("ent_001", "entity")}
        # Abstained A1 inherits A's own tracker continuity, never a model guess.
        assert ("ent_001", "native_track") in by_track["A"]
        assert by_track["D"] == {(f"unres_r{run_id}_t4", "unresolved")}
    finally:
        conn.close()


def test_process_runs_budget_and_error_stops(tmp_path: Path) -> None:
    conn, run_id = _build(tmp_path)
    try:
        out = process_runs(
            conn,
            run_ids=[run_id],
            decision_adapter=_ScriptedAdapter([_res("none", 0.9)]),
            max_decisions=1,
        )
        assert out["decisions"] == 1
        assert out["stopped_reason"] == "max_decisions=1 reached"
        assert out["outcomes"]["auto_new_entity"] == 1

        failing = process_runs(
            conn,
            run_ids=[run_id],
            decision_adapter=_ScriptedAdapter([]),
            max_consecutive_errors=2,
        )
        assert failing["stopped_reason"] == "2 consecutive decision errors"
        assert failing["outcomes"]["decision_error"] == 2
    finally:
        conn.close()


def test_uncalibrated_never_auto_links_by_default(tmp_path: Path) -> None:
    conn, run_id = _build(tmp_path)
    try:
        vlm = DecisionResult(
            choice="entity_1",
            probabilities={"entity_1": 0.99, "none": 0.01},
            calibrated=False,
            requested_model="fake-vlm",
        )
        out = process_runs(
            conn,
            run_ids=[run_id],
            decision_adapter=_ScriptedAdapter([vlm, vlm, vlm]),
            policy=AutoLinkPolicy(),
        )
        assert "auto_linked" not in out["outcomes"]
        assert out["outcomes"]["uncertain_unlinked"] == 3
    finally:
        conn.close()
