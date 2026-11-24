"""Core tests: schema, additive extensions, ShortBufferTracker, episodes, isolation, review."""

from __future__ import annotations

from pathlib import Path

import pytest

from visual_entity_core import (
    ShortBufferTracker,
    apply_extension,
    compute_episode_motion_diagnostics,
    derive_episodes_for_run,
    execute_readonly_sql,
    import_records,
    init_db,
    review_episode_link,
    seed_entity_from_episode,
    select_distinct_episode_obs,
)


def _sample_records() -> dict:
    return {
        "timestamp_utc": "2026-11-23T00:00:00+00:00",
        "model": "test-detector",
        "media": "clip.mp4",
        "media_kind": "video",
        "media_size_wh": [640, 360],
        "fps": 2.0,
        "prompt": "person, cup",
        "outcome": "completed",
        "tracks": ["0", "1"],
        "observations": [
            # Track 0 episode 0: frames 0, 1 (cup on left)
            {
                "object_id": "0",
                "frame_index": 0,
                "class_name": "cup",
                "bbox_xyxy": [100, 100, 200, 200],
                "confidence": 0.91,
            },
            {
                "object_id": "0",
                "frame_index": 1,
                "class_name": "cup",
                "bbox_xyxy": [104, 102, 204, 202],
                "confidence": 0.89,
            },
            # Track 1 overlapping cup on frame 1 (person hand touching cup -> spatial contact!)
            {
                "object_id": "1",
                "frame_index": 1,
                "class_name": "person",
                "bbox_xyxy": [150, 90, 280, 240],
                "confidence": 0.95,
            },
            {
                "object_id": "1",
                "frame_index": 2,
                "class_name": "person",
                "bbox_xyxy": [170, 90, 300, 240],
                "confidence": 0.94,
            },
            # Track 0 reappears after gap >= 3 frames (1.5s @ 2fps) -> episode 1!
            {
                "object_id": "0",
                "frame_index": 10,
                "class_name": "cup",
                "bbox_xyxy": [400, 120, 500, 220],
                "confidence": 0.88,
            },
            {
                "object_id": "0",
                "frame_index": 11,
                "class_name": "cup",
                "bbox_xyxy": [405, 120, 505, 220],
                "confidence": 0.86,
            },
        ],
    }


def test_schema_extensions_idempotent_and_conflict_guarded(tmp_path: Path) -> None:
    db = tmp_path / "core.sqlite3"
    conn = init_db(db, reset=True)
    try:
        ext_sql = "CREATE TABLE IF NOT EXISTS custom_notes (id INTEGER PRIMARY KEY, body TEXT);"
        r1 = apply_extension(conn, name="custom_notes_v1", sql=ext_sql, notes="test ext")
        assert r1["status"] == "applied"
        r2 = apply_extension(conn, name="custom_notes_v1", sql=ext_sql)
        assert r2["status"] == "already_applied"
        with pytest.raises(ValueError, match="different SQL digest"):
            apply_extension(conn, name="custom_notes_v1", sql="CREATE TABLE x (id INT);")
    finally:
        conn.close()


def test_episodes_split_native_track_spatial_contacts_and_review_audit(tmp_path: Path) -> None:
    db = tmp_path / "core.sqlite3"
    conn = init_db(db, reset=True)
    try:
        imp = import_records(conn, _sample_records(), source_json_path=tmp_path / "records.json")
        assert imp["observations_imported"] == 6
        der = derive_episodes_for_run(conn, run_id=imp["run_id"], gap_seconds=1.5)
        assert der["episodes_total"] == 3  # track 0 split into 2, track 1 has 1
        # Idempotent rerun
        der2 = derive_episodes_for_run(conn, run_id=imp["run_id"], gap_seconds=1.5)
        assert der2["episodes_created"] == 0
        assert der2["episodes_reused_idempotent"] == 3

        ep_t0_0 = der["episodes"][0]["episode_id"]
        ep_t0_1 = der["episodes"][1]["episode_id"]
        seed_entity_from_episode(conn, episode_id=ep_t0_0, entity_id="ent_001", label="Cup A")
        prop = seed_entity_from_episode(
            conn, episode_id=ep_t0_1, entity_id="ent_002", label="Cup B", status="proposed"
        )
        # Review accept records review_events & preserves observations
        rev = review_episode_link(
            conn, episode_link_id=prop["episode_link_id"], decision="accept", reviewer="tester"
        )
        assert rev["new_status"] == "accepted"
        assert rev["observations_preserved"] == 2
        motion = compute_episode_motion_diagnostics(conn, ep_t0_0)
        assert motion["obs_count"] == 2
        assert motion["max_step_jump_norm"] < 0.05
    finally:
        conn.close()

    # Check read-only SQL views including v_episode_spatial_contacts and v_native_track_episodes
    contacts = execute_readonly_sql(db, "SELECT * FROM v_episode_spatial_contacts")
    assert contacts["row_count"] == 1
    assert contacts["rows"][0]["contact_frames"] == 1
    assert {contacts["rows"][0]["class_a"], contacts["rows"][0]["class_b"]} == {"cup", "person"}

    nt = execute_readonly_sql(
        db, "SELECT * FROM v_native_track_episodes WHERE native_track_id = '0'"
    )
    assert nt["rows"][0]["episode_count"] == 2
    assert nt["rows"][0]["distinct_accepted_entities"] == 2


def test_short_buffer_tracker_fps_calibration_and_class_matching() -> None:
    tracker = ShortBufferTracker(max_gap_seconds=1.0, match_same_class=True)
    # 2 fps -> max_gap_frames = 2; gap of 3 frames must spawn a new native track ID
    per_frame = [
        [{"class_name": "cup", "bbox_xyxy": [100, 100, 180, 180], "confidence": 0.9}],
        [
            {"class_name": "cup", "bbox_xyxy": [210, 110, 290, 190], "confidence": 0.88}
        ],  # rapid hand motion
        [],
        [],
        [],
        [
            {"class_name": "cup", "bbox_xyxy": [100, 100, 180, 180], "confidence": 0.92}
        ],  # after gap=4 > 2
        [
            {"class_name": "person", "bbox_xyxy": [100, 100, 180, 180], "confidence": 0.95}
        ],  # diff class!
    ]
    obs = tracker.track(per_frame, width=640, height=360, fps=2.0)
    assert obs[0]["object_id"] == obs[1]["object_id"]  # linked across rapid displacement
    assert obs[2]["object_id"] != obs[0]["object_id"]  # retired after gap > 1.0s
    assert obs[3]["object_id"] != obs[2]["object_id"]  # class-aware prevented cross-class merge


def test_select_distinct_obs_deduplicates_and_skips_degenerate() -> None:
    obs = [
        {
            "obs_id": 1,
            "run_id": 1,
            "episode_id": "e1",
            "frame_index": 5,
            "timestamp_s": 2.5,
            "bbox_xyxy": [0, 0, 0, 0],
        },
        {
            "obs_id": 2,
            "run_id": 1,
            "episode_id": "e1",
            "frame_index": 5,
            "timestamp_s": 2.5,
            "bbox_xyxy": [10, 10, 60, 60],
        },
        {
            "obs_id": 3,
            "run_id": 2,
            "episode_id": "e2",
            "frame_index": 5,
            "timestamp_s": 2.5,
            "bbox_xyxy": [10, 10, 60, 60],
        },
    ]
    picked = select_distinct_episode_obs(obs, max_views=2)
    assert [o["obs_id"] for o in picked] == [2, 3]
