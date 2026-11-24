"""Security & visual inspection tests: read-only SQL authorizer, JSON funcs, inspect_obs."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from PIL import Image

from visual_entity_core import (
    ReadOnlyQueryError,
    compare_observations,
    derive_episodes_for_run,
    execute_readonly_sql,
    import_records,
    init_db,
    inspect_observation,
    inspect_schema,
    seed_entity_from_episode,
)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _build_image_fixture_db(tmp_path: Path) -> tuple[Path, str, str]:
    media = tmp_path / "media"
    media.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, col in enumerate(((210, 60, 60), (60, 190, 80), (60, 100, 210))):
        p = media / f"f{i}.png"
        Image.new("RGB", (320, 240), col).save(p)
        frames.append(p)

    records = {
        "timestamp_utc": "2026-11-23T00:00:00+00:00",
        "model": "fixture",
        "media": "f0.png",
        "media_kind": "image",
        "media_size_wh": [320, 240],
        "fps": 2.0,
        "prompt": "mug",
        "outcome": "completed",
        "observations": [
            {
                "object_id": "0",
                "frame_index": 0,
                "class_name": "mug",
                "bbox_xyxy": [40, 40, 140, 140],
                "confidence": 0.9,
                "keyframe_path": str(frames[0]),
            },
            {
                "object_id": "0",
                "frame_index": 1,
                "class_name": "mug",
                "bbox_xyxy": [45, 45, 145, 145],
                "confidence": 0.88,
                "keyframe_path": str(frames[1]),
            },
            {
                "object_id": "1",
                "frame_index": 10,
                "class_name": "mug",
                "bbox_xyxy": [160, 80, 260, 180],
                "confidence": 0.85,
                "keyframe_path": str(frames[2]),
            },
        ],
    }
    db = tmp_path / "insp.sqlite3"
    conn = init_db(db, reset=True)
    try:
        imp = import_records(conn, records, source_json_path=media / "records.json")
        der = derive_episodes_for_run(conn, run_id=imp["run_id"], gap_seconds=1.5)
        ep0, ep1 = der["episodes"][0]["episode_id"], der["episodes"][1]["episode_id"]
        seed_entity_from_episode(conn, episode_id=ep0, entity_id="ent_001", label="Mug A")
        seed_entity_from_episode(conn, episode_id=ep1, entity_id="ent_prop_002", status="proposed")
    finally:
        conn.close()
    return db, ep0, ep1


def test_readonly_sql_blocks_mutations_and_allows_json_functions(tmp_path: Path) -> None:
    db, _ep0, _ep1 = _build_image_fixture_db(tmp_path)
    before = _sha256(db)

    attacks = [
        "DELETE FROM observations",
        "UPDATE entities SET label = 'hacked'",
        "INSERT INTO entities VALUES ('x','x','x','now')",
        "DROP TABLE runs",
        "CREATE TABLE evil (id INT)",
        "PRAGMA query_only = OFF",
        "ATTACH DATABASE ':memory:' AS m",
        "SELECT 1; DELETE FROM runs;",
        "VACUUM",
        "SELECT load_extension('evil')",
    ]
    for q in attacks:
        with pytest.raises(ReadOnlyQueryError):
            execute_readonly_sql(db, q)

    # JSON extraction works cleanly inside read-only authorizer
    res = execute_readonly_sql(
        db,
        "SELECT episode_id, json_extract(derivation_params_json, '$.fps') AS fps "
        "FROM appearance_episodes ORDER BY start_frame",
    )
    assert res["row_count"] == 2
    assert res["rows"][0]["fps"] == 2.0

    schema = inspect_schema(db)
    assert "native_tracks" in schema["tables"]
    assert "v_episode_spatial_contacts" in schema["views"]
    assert len(schema["runs"]) == 1
    assert schema["runs"][0]["run_id"] == 1
    assert schema["row_counts"]["appearance_episodes"] == 2
    assert schema["row_counts"]["entities"] == 2
    assert _sha256(db) == before


def test_inspect_and_compare_views_preserve_db_immutability(tmp_path: Path) -> None:
    db, ep0, ep1 = _build_image_fixture_db(tmp_path)
    before = _sha256(db)

    r_crop = inspect_observation(db, obs_id=1, view="crop", out_path=tmp_path / "crop.png")
    assert r_crop["accepted_entity_ids"] == ["ent_001"]
    assert (tmp_path / "crop.png").is_file()

    r_frame = inspect_observation(db, obs_id=3, view="frame", out_path=tmp_path / "frame.png")
    assert r_frame["size_wh"] == [320, 240]
    assert r_frame["proposed_entity_ids"] == ["ent_prop_002"]

    r_strip = inspect_observation(db, episode_id=ep0, view="strip", out_path=tmp_path / "strip.png")
    assert r_strip["obs_ids"] == [1, 2]

    r_cmp = compare_observations(
        db, episode_ids=[ep0, ep1], tile_size=160, out_path=tmp_path / "cmp.png"
    )
    assert r_cmp["panel_count"] == 2
    assert (tmp_path / "cmp.png").is_file()
    assert _sha256(db) == before
