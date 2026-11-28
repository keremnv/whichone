"""SQLite Layer 1/1.5/2 store, additive extension hook, ingestion, seeding, and link review."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_SQL_PATH = Path(__file__).resolve().parent / "schema.sql"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def open_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path, *, reset: bool = False) -> sqlite3.Connection:
    """Initialize a visual-entity-core v1 SQLite database idempotently."""
    if reset and db_path.exists():
        db_path.unlink()
    conn = open_db(db_path)
    conn.executescript(SCHEMA_SQL_PATH.read_text(encoding="utf-8"))
    return conn


def apply_extension(
    conn: sqlite3.Connection,
    *,
    name: str,
    sql: str,
    notes: str | None = None,
) -> dict[str, Any]:
    """Apply an additive SQLite schema extension idempotently and record it in schema_extensions."""
    digest = hashlib.sha256(sql.encode("utf-8")).hexdigest()
    existing = conn.execute(
        "SELECT extension_name, sha256, applied_utc FROM schema_extensions "
        "WHERE extension_name = ?",
        (name,),
    ).fetchone()
    if existing is not None:
        if str(existing["sha256"]) != digest:
            raise ValueError(
                f"Extension '{name}' already applied with different SQL digest "
                f"({existing['sha256']} != {digest}). Use a new versioned extension name."
            )
        return {
            "extension_name": name,
            "status": "already_applied",
            "sha256": digest,
            "applied_utc": str(existing["applied_utc"]),
        }

    now = utc_now()
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(sql)
    with conn:
        conn.execute(
            """
            INSERT INTO schema_extensions (extension_name, applied_utc, sha256, notes)
            VALUES (?, ?, ?, ?)
            """,
            (name, now, digest, notes),
        )
    return {
        "extension_name": name,
        "status": "applied",
        "sha256": digest,
        "applied_utc": now,
    }


def probe_media_info(media_path: Path) -> tuple[float | None, int | None, int | None]:
    """Return (fps, width, height) using ffprobe, or (None, None, None) if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate,width,height",
                "-of",
                "json",
                str(media_path),
            ],
            text=True,
        )
        streams = json.loads(out).get("streams") or []
        if not streams:
            return None, None, None
        s0 = streams[0]
        fps: float | None = None
        rate = str(s0.get("r_frame_rate") or "")
        if "/" in rate:
            num, den = rate.split("/", 1)
            if float(den) > 0:
                fps = float(num) / float(den)
        elif rate:
            fps = float(rate)
        w = int(s0["width"]) if s0.get("width") else None
        h = int(s0["height"]) if s0.get("height") else None
        return fps, w, h
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return None, None, None


def discover_media_path(
    source_json_path: Path | None,
    media_name: str,
    existing_media_path: str | None = None,
) -> Path | None:
    """Locate source media on disk without copying or duplicating media files."""
    candidates: list[Path] = []
    if existing_media_path:
        p = Path(existing_media_path)
        candidates.append(p)
        if source_json_path is not None and not p.is_absolute():
            candidates.append(source_json_path.parent / p)
    if source_json_path is not None:
        base = source_json_path.parent
        candidates.extend(
            [
                base / media_name,
                base.parent / media_name,
                base.parent.parent / media_name,
                base.parent.parent / "cache" / media_name,
            ]
        )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def import_records(
    conn: sqlite3.Connection,
    records: dict[str, Any],
    *,
    source_json_path: Path | str,
    media_path: Path | str | None = None,
) -> dict[str, Any]:
    """Import a detector-neutral Layer 1 perception record dict into SQLite idempotently."""
    src_str = (
        str(Path(source_json_path).resolve())
        if Path(source_json_path).exists()
        else str(source_json_path)
    )
    existing = conn.execute(
        "SELECT run_id FROM runs WHERE source_json_path = ?", (src_str,)
    ).fetchone()
    if existing is not None:
        return {"run_id": int(existing["run_id"]), "status": "already_imported"}

    obs_list = records.get("observations") or []
    media_name = str(records.get("media") or records.get("media_name") or "unknown")
    media_p = Path(media_path).resolve() if media_path else None
    if media_p is None and records.get("media_path"):
        cand = Path(str(records["media_path"]))
        if cand.is_file():
            media_p = cand.resolve()
    if media_p is None:
        media_p = discover_media_path(Path(src_str), media_name)

    size_wh = records.get("media_size_wh")
    media_w = (
        int(size_wh[0])
        if isinstance(size_wh, (list, tuple)) and len(size_wh) >= 2 and size_wh[0]
        else None
    )
    media_h = (
        int(size_wh[1])
        if isinstance(size_wh, (list, tuple)) and len(size_wh) >= 2 and size_wh[1]
        else None
    )
    media_fps = float(records["fps"]) if records.get("fps") else None

    if (
        media_p is not None
        and media_p.suffix.lower() in VIDEO_EXTS
        and (media_fps is None or media_w is None or media_h is None)
    ):
        pfps, pw, ph = probe_media_info(media_p)
        media_fps = media_fps or pfps
        media_w = media_w or pw
        media_h = media_h or ph

    has_video_frames = any(o.get("frame_index") is not None for o in obs_list)
    if media_p is not None and media_p.suffix.lower() in VIDEO_EXTS:
        media_kind = "video"
    elif records.get("media_kind") in ("image", "video"):
        media_kind = str(records["media_kind"])
    else:
        media_kind = "video" if has_video_frames else "image"

    now = str(records.get("timestamp_utc") or utc_now())
    model = str(records.get("model") or "unknown")
    prompt = str(records.get("prompt") or "")
    outcome = str(records.get("outcome") or "completed")

    with conn:
        cur = conn.execute(
            """
            INSERT INTO runs (
                source_json_path, media_kind, media_name, media_path,
                media_width, media_height, media_fps, overlay_path,
                model, prompt, api_file_id, outcome, timestamp_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                src_str,
                media_kind,
                media_name,
                str(media_p)
                if media_p is not None
                else (str(records.get("media_path")) if records.get("media_path") else None),
                media_w,
                media_h,
                media_fps,
                records.get("overlay_path"),
                model,
                prompt,
                records.get("api_file_id"),
                outcome,
                now,
            ),
        )
        run_id = int(cur.lastrowid)

        track_pks: dict[str, int] = {}
        declared_tracks = [str(t) for t in (records.get("tracks") or [])]
        for tid in declared_tracks:
            conn.execute(
                "INSERT OR IGNORE INTO native_tracks (run_id, native_track_id) VALUES (?, ?)",
                (run_id, tid),
            )
            row = conn.execute(
                "SELECT track_pk FROM native_tracks WHERE run_id = ? AND native_track_id = ?",
                (run_id, tid),
            ).fetchone()
            track_pks[tid] = int(row["track_pk"])

        inserted_obs = 0
        for idx, o in enumerate(obs_list):
            tid = str(
                o.get("object_id")
                if o.get("object_id") is not None
                else o.get("native_track_id", "0")
            )
            if tid not in track_pks:
                conn.execute(
                    "INSERT OR IGNORE INTO native_tracks (run_id, native_track_id) VALUES (?, ?)",
                    (run_id, tid),
                )
                row = conn.execute(
                    "SELECT track_pk FROM native_tracks WHERE run_id = ? AND native_track_id = ?",
                    (run_id, tid),
                ).fetchone()
                track_pks[tid] = int(row["track_pk"])

            bbox = o["bbox_xyxy"]
            f_idx = int(o["frame_index"]) if o.get("frame_index") is not None else None
            ts_s = float(o["timestamp_s"]) if o.get("timestamp_s") is not None else None
            if ts_s is None and f_idx is not None and media_fps and media_fps > 0:
                ts_s = round(f_idx / media_fps, 4)

            mask_obj = o.get("mask")
            mask_enc = mask_obj.get("encoding") if isinstance(mask_obj, dict) else None
            mask_w = mask_obj.get("width") if isinstance(mask_obj, dict) else None
            mask_h = mask_obj.get("height") if isinstance(mask_obj, dict) else None
            mask_ref = str(o.get("mask_json_ref") or f"{src_str}#observations[{idx}].mask")

            conn.execute(
                """
                INSERT INTO observations (
                    run_id, track_pk, obs_index, frame_index, timestamp_s, class_name,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, confidence,
                    mask_encoding, mask_width, mask_height, mask_file_path,
                    mask_json_ref, keyframe_path, crop_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    track_pks[tid],
                    idx,
                    f_idx,
                    ts_s,
                    o.get("class_name"),
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                    float(o["confidence"]) if o.get("confidence") is not None else None,
                    mask_enc,
                    mask_w,
                    mask_h,
                    o.get("mask_file_path"),
                    mask_ref,
                    o.get("keyframe_path"),
                    o.get("crop_path"),
                ),
            )
            inserted_obs += 1

    return {
        "run_id": run_id,
        "status": "imported",
        "media_name": media_name,
        "media_fps": media_fps,
        "tracks_imported": len(track_pks),
        "observations_imported": inserted_obs,
    }


def import_records_json(
    conn: sqlite3.Connection,
    records_json_path: Path,
    *,
    media_path: Path | None = None,
) -> dict[str, Any]:
    """Load a Layer 1 records.json file and import it into SQLite."""
    data = json.loads(records_json_path.read_text(encoding="utf-8"))
    return import_records(
        conn,
        data,
        source_json_path=records_json_path,
        media_path=media_path,
    )


def next_entity_id(conn: sqlite3.Connection, prefix: str = "ent") -> str:
    n = int(conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]) + 1
    while True:
        cand = f"{prefix}_{n:03d}"
        exists = conn.execute("SELECT 1 FROM entities WHERE entity_id = ?", (cand,)).fetchone()
        if exists is None:
            return cand
        n += 1


def episode_has_accepted_link(conn: sqlite3.Connection, episode_id: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM entity_episode_links WHERE episode_id = ? AND status = 'accepted'",
            (episode_id,),
        ).fetchone()
        is not None
    )


def seed_entity_from_episode(
    conn: sqlite3.Connection,
    *,
    episode_id: str,
    entity_id: str | None = None,
    label: str | None = None,
    notes: str | None = None,
    source: str = "bootstrap_episode",
    status: str = "accepted",
) -> dict[str, Any]:
    """Create (or reuse) a persistent entity and attach an explicit episode link."""
    ep = conn.execute(
        """
        SELECT ep.*, r.prompt, r.media_name
        FROM appearance_episodes ep
        JOIN runs r ON r.run_id = ep.run_id
        WHERE ep.episode_id = ?
        """,
        (episode_id,),
    ).fetchone()
    if ep is None:
        raise ValueError(f"Episode not found: {episode_id}")

    now = utc_now()
    with conn:
        if entity_id is None:
            entity_id = next_entity_id(conn, "ent")
        exists = conn.execute(
            "SELECT entity_id FROM entities WHERE entity_id = ?", (entity_id,)
        ).fetchone()
        if exists is None:
            ent_label = label or f"{ep['prompt'] or 'object'} ({entity_id})"
            ent_notes = (
                notes
                or f"Seeded from episode {episode_id} ({ep['media_name']} "
                f"f={ep['start_frame']}..{ep['end_frame']})"
            )
            conn.execute(
                "INSERT INTO entities (entity_id, label, notes, created_utc) VALUES (?, ?, ?, ?)",
                (entity_id, ent_label, ent_notes, now),
            )
        cur = conn.execute(
            """
            INSERT INTO entity_episode_links (
                entity_id, episode_id, status, confidence, source, reason, created_utc
            ) VALUES (?, ?, ?, 1.0, ?, ?, ?)
            """,
            (
                entity_id,
                episode_id,
                status,
                source,
                f"Seeded from appearance episode {episode_id}",
                now,
            ),
        )
        ep_link_id = int(cur.lastrowid)

    return {
        "entity_id": entity_id,
        "episode_id": episode_id,
        "episode_link_id": ep_link_id,
        "status": status,
    }


def review_episode_link(
    conn: sqlite3.Connection,
    *,
    episode_link_id: int,
    decision: str,
    reviewer: str = "human",
    reason: str | None = None,
) -> dict[str, Any]:
    """Accept or reject an episode link while preserving Layer 1 observations and judgments."""
    if decision not in ("accept", "reject"):
        raise ValueError(f"decision must be 'accept' or 'reject' (got {decision!r})")

    row = conn.execute(
        "SELECT * FROM entity_episode_links WHERE episode_link_id = ?", (episode_link_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"Episode link not found: episode_link_id={episode_link_id}")

    old_status = str(row["status"])
    ep_id = str(row["episode_id"])
    new_status = "accepted" if decision == "accept" else "rejected"
    now = utc_now()
    note = reason or f"Reviewed by {reviewer}: {old_status} -> {new_status}"
    superseded_ids: list[int] = []

    with conn:
        if new_status == "accepted":
            others = conn.execute(
                """
                SELECT episode_link_id FROM entity_episode_links
                WHERE episode_id = ? AND episode_link_id != ? AND status = 'proposed'
                """,
                (ep_id, episode_link_id),
            ).fetchall()
            superseded_ids = [int(o["episode_link_id"]) for o in others]
            for oid in superseded_ids:
                conn.execute(
                    "UPDATE entity_episode_links SET status = 'superseded', reason = ? "
                    "WHERE episode_link_id = ?",
                    (f"Superseded by accepted episode_link_id={episode_link_id}", oid),
                )
        conn.execute(
            "UPDATE entity_episode_links SET status = ?, reason = ? WHERE episode_link_id = ?",
            (new_status, f"{row['reason'] or ''} | review: {note}".strip(" |"), episode_link_id),
        )
        conn.execute(
            """
            INSERT INTO review_events (
                episode_link_id, old_status, new_status, reviewer, reason, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (episode_link_id, old_status, new_status, reviewer, note, now),
        )

    return {
        "episode_link_id": episode_link_id,
        "entity_id": str(row["entity_id"]),
        "episode_id": ep_id,
        "old_status": old_status,
        "new_status": new_status,
        "superseded_episode_link_ids": superseded_ids,
        "observations_preserved": int(
            conn.execute(
                "SELECT COUNT(*) FROM episode_observations WHERE episode_id = ?", (ep_id,)
            ).fetchone()[0]
        ),
        "judgments_preserved": int(
            conn.execute(
                "SELECT COUNT(*) FROM judgment_episode_context WHERE query_episode_id = ?",
                (ep_id,),
            ).fetchone()[0]
        ),
    }
