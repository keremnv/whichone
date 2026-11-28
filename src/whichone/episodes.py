"""Deterministic appearance-episode segmentation, causal gallery building, and view selection."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from .store import discover_media_path, probe_media_info, utc_now

DEFAULT_DERIVATION_METHOD = "visibility_gap_v1"
DEFAULT_GAP_SECONDS = 1.5


def _canonical_params_json(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def _make_episode_id(
    run_id: int, track_pk: int, episode_index: int, method: str, params_json: str
) -> str:
    digest = hashlib.sha256(
        f"{run_id}:{track_pk}:{episode_index}:{method}:{params_json}".encode()
    ).hexdigest()[:8]
    return f"ep_r{run_id}_t{track_pk}_{episode_index:03d}_{digest}"


def has_valid_bbox(obs: dict[str, Any]) -> bool:
    b = obs.get("bbox_xyxy")
    if not isinstance(b, (list, tuple)) or len(b) < 4:
        return False
    return (float(b[2]) - float(b[0])) > 1.0 and (float(b[3]) - float(b[1])) > 1.0


def _resolve_run_fps(
    conn: sqlite3.Connection, run_id: int, override_fps: float | None
) -> tuple[float, str]:
    if override_fps is not None and override_fps > 0:
        return float(override_fps), "override"
    row = conn.execute(
        "SELECT source_json_path, media_name, media_path, media_width, media_height, media_fps "
        "FROM runs WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"Run not found: run_id={run_id}")
    if row["media_fps"] is not None and float(row["media_fps"]) > 0:
        return float(row["media_fps"]), "runs.media_fps"

    src_path = Path(str(row["source_json_path"]))
    if src_path.is_file():
        try:
            data = json.loads(src_path.read_text(encoding="utf-8"))
            if data.get("fps"):
                fps_v = float(data["fps"])
                with conn:
                    conn.execute("UPDATE runs SET media_fps = ? WHERE run_id = ?", (fps_v, run_id))
                return fps_v, "records_json"
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    media_file = discover_media_path(src_path, str(row["media_name"]), row["media_path"])
    if media_file is not None:
        fps, w, h = probe_media_info(media_file)
        with conn:
            conn.execute(
                """
                UPDATE runs
                SET media_path = COALESCE(media_path, ?),
                    media_width = COALESCE(media_width, ?),
                    media_height = COALESCE(media_height, ?),
                    media_fps = COALESCE(media_fps, ?)
                WHERE run_id = ?
                """,
                (str(media_file), w, h, fps, run_id),
            )
        if fps is not None and fps > 0:
            return fps, "ffprobe"
    return 30.0, "default_fallback_30"


def derive_episodes_for_run(
    conn: sqlite3.Connection,
    *,
    run_id: int,
    gap_seconds: float = DEFAULT_GAP_SECONDS,
    gap_frames: int | None = None,
    fps_override: float | None = None,
    method: str = DEFAULT_DERIVATION_METHOD,
) -> dict[str, Any]:
    """Deterministically segment every native track in run_id into appearance episodes."""
    run_row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if run_row is None:
        raise ValueError(f"Run not found: run_id={run_id}")

    fps, fps_source = _resolve_run_fps(conn, run_id, fps_override)
    eff_gap_frames = (
        int(gap_frames) if gap_frames is not None else max(2, int(round(float(gap_seconds) * fps)))
    )
    eff_gap_seconds = round(eff_gap_frames / fps, 4) if fps > 0 else float(gap_seconds)
    params = {
        "fps": round(fps, 4),
        "fps_source": fps_source,
        "gap_frames": eff_gap_frames,
        "gap_seconds": eff_gap_seconds,
    }
    params_json = _canonical_params_json(params)

    tracks = conn.execute(
        "SELECT track_pk, native_track_id FROM native_tracks WHERE run_id = ? ORDER BY track_pk",
        (run_id,),
    ).fetchall()

    created_count = 0
    existing_count = 0
    episodes_out: list[dict[str, Any]] = []
    now = utc_now()

    with conn:
        for tr in tracks:
            tpk = int(tr["track_pk"])
            obs_rows = conn.execute(
                """
                SELECT obs_id, frame_index, timestamp_s
                FROM observations
                WHERE track_pk = ?
                ORDER BY COALESCE(frame_index, -1), obs_id
                """,
                (tpk,),
            ).fetchall()
            if not obs_rows:
                continue

            groups: list[list[sqlite3.Row]] = [[obs_rows[0]]]
            for obs in obs_rows[1:]:
                prev_f = groups[-1][-1]["frame_index"]
                cur_f = obs["frame_index"]
                if (
                    prev_f is not None
                    and cur_f is not None
                    and (int(cur_f) - int(prev_f)) >= eff_gap_frames
                ):
                    groups.append([obs])
                else:
                    groups[-1].append(obs)

            for ep_idx, grp in enumerate(groups):
                ep_id = _make_episode_id(run_id, tpk, ep_idx, method, params_json)
                f0 = grp[0]["frame_index"]
                f1 = grp[-1]["frame_index"]
                ts0 = (
                    float(grp[0]["timestamp_s"])
                    if grp[0]["timestamp_s"] is not None
                    else (round(int(f0) / fps, 4) if (f0 is not None and fps > 0) else None)
                )
                ts1 = (
                    float(grp[-1]["timestamp_s"])
                    if grp[-1]["timestamp_s"] is not None
                    else (round(int(f1) / fps, 4) if (f1 is not None and fps > 0) else None)
                )

                exists = conn.execute(
                    "SELECT episode_id FROM appearance_episodes WHERE episode_id = ?",
                    (ep_id,),
                ).fetchone()
                if exists is None:
                    conn.execute(
                        """
                        INSERT INTO appearance_episodes (
                            episode_id, run_id, track_pk, episode_index,
                            start_frame, end_frame, start_timestamp_s, end_timestamp_s,
                            obs_count, derivation_method, derivation_params_json, created_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ep_id,
                            run_id,
                            tpk,
                            ep_idx,
                            int(f0) if f0 is not None else None,
                            int(f1) if f1 is not None else None,
                            ts0,
                            ts1,
                            len(grp),
                            method,
                            params_json,
                            now,
                        ),
                    )
                    conn.executemany(
                        "INSERT OR IGNORE INTO episode_observations (episode_id, obs_id) "
                        "VALUES (?, ?)",
                        [(ep_id, int(o["obs_id"])) for o in grp],
                    )
                    created_count += 1
                else:
                    existing_count += 1

                episodes_out.append(
                    {
                        "episode_id": ep_id,
                        "track_pk": tpk,
                        "native_track_id": str(tr["native_track_id"]),
                        "episode_index": ep_idx,
                        "start_frame": int(f0) if f0 is not None else None,
                        "end_frame": int(f1) if f1 is not None else None,
                        "start_timestamp_s": ts0,
                        "end_timestamp_s": ts1,
                        "obs_count": len(grp),
                    }
                )

    return {
        "run_id": run_id,
        "media_name": str(run_row["media_name"]),
        "derivation_method": method,
        "derivation_params": params,
        "native_tracks": len(tracks),
        "episodes_total": len(episodes_out),
        "episodes_created": created_count,
        "episodes_reused_idempotent": existing_count,
        "episodes": episodes_out,
    }


def select_distinct_episode_obs(
    obs_list: list[dict[str, Any]], max_views: int
) -> list[dict[str, Any]]:
    """Deterministically pick up to max_views strictly distinct pre-decision observations.

    Deduplicates strictly by (run_id, frame_index), skips degenerate zero-area boxes when
    valid boxes exist, and spreads across distinct episodes before drawing multiple frames
    from the same episode.
    """
    if max_views < 1:
        raise ValueError("max_views must be >= 1")
    valid = [o for o in obs_list if has_valid_bbox(o)]
    pool = valid if valid else obs_list
    ordered = sorted(
        pool,
        key=lambda o: (
            int(o["run_id"]),
            o["timestamp_s"] if o.get("timestamp_s") is not None else -1.0,
            o["frame_index"] if o["frame_index"] is not None else -1,
            int(o["obs_id"]),
        ),
    )
    seen: set[tuple[int, int | None]] = set()
    uniq: list[dict[str, Any]] = []
    for o in ordered:
        key = (int(o["run_id"]), o["frame_index"])
        if key not in seen:
            seen.add(key)
            uniq.append(o)
    if len(uniq) <= max_views:
        return uniq
    if max_views == 1:
        return [uniq[-1]]

    by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ep_order: list[str] = []
    for o in uniq:
        eid = str(o.get("episode_id") or "")
        if eid not in by_ep:
            ep_order.append(eid)
        by_ep[eid].append(o)

    if len(ep_order) >= 2:
        if len(ep_order) >= max_views:
            ep_idxs = sorted(
                {round(i * (len(ep_order) - 1) / (max_views - 1)) for i in range(max_views)}
            )
            return [by_ep[ep_order[i]][len(by_ep[ep_order[i]]) // 2] for i in ep_idxs]
        picked: list[dict[str, Any]] = [by_ep[e][len(by_ep[e]) // 2] for e in ep_order]
        picked_ids = {int(o["obs_id"]) for o in picked}
        remaining = [o for o in uniq if int(o["obs_id"]) not in picked_ids]
        need = max_views - len(picked)
        if remaining and need > 0:
            if len(remaining) <= need:
                picked.extend(remaining)
            elif need == 1:
                picked.append(remaining[-1])
            else:
                r_idxs = sorted({round(i * (len(remaining) - 1) / (need - 1)) for i in range(need)})
                picked.extend(remaining[i] for i in r_idxs)
        return sorted(
            picked,
            key=lambda o: (
                int(o["run_id"]),
                o["timestamp_s"] if o.get("timestamp_s") is not None else -1.0,
                o["frame_index"] if o["frame_index"] is not None else -1,
                int(o["obs_id"]),
            ),
        )

    idxs = sorted({round(i * (len(uniq) - 1) / (max_views - 1)) for i in range(max_views)})
    return [uniq[i] for i in idxs]


def _format_obs_row(row: sqlite3.Row) -> dict[str, Any]:
    x1, y1 = float(row["bbox_x1"]), float(row["bbox_y1"])
    x2, y2 = float(row["bbox_x2"]), float(row["bbox_y2"])
    w = float(row["media_width"]) if row["media_width"] else 1.0
    h = float(row["media_height"]) if row["media_height"] else 1.0
    cx = (x1 + x2) / (2.0 * w)
    cy = (y1 + y2) / (2.0 * h)
    hz = "left" if cx < 0.33 else ("right" if cx > 0.67 else "center")
    vz = "top" if cy < 0.33 else ("bottom" if cy > 0.67 else "middle")
    f_idx = int(row["frame_index"]) if row["frame_index"] is not None else None
    fps = float(row["media_fps"]) if row["media_fps"] else 0.0
    ts_s = (
        float(row["timestamp_s"])
        if row["timestamp_s"] is not None
        else (round(f_idx / fps, 3) if (f_idx is not None and fps > 0) else None)
    )
    return {
        "obs_id": int(row["obs_id"]),
        "run_id": int(row["run_id"]),
        "media_name": str(row["media_name"]),
        "media_path": row["media_path"],
        "media_kind": str(row["media_kind"]),
        "source_json_path": str(row["source_json_path"]),
        "track_pk": int(row["track_pk"]),
        "native_track_id": str(row["native_track_id"]),
        "frame_index": f_idx,
        "timestamp_s": ts_s,
        "class_name": row["class_name"],
        "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        "center_norm": [round(cx, 3), round(cy, 3)],
        "zone": f"{vz}-{hz}",
        "confidence": float(row["confidence"]) if row["confidence"] is not None else None,
        "keyframe_path": row["keyframe_path"],
        "crop_path": row["crop_path"],
        "mask_json_ref": row["mask_json_ref"],
    }


def build_trusted_episode_gallery(
    conn: sqlite3.Connection,
    *,
    query_episode_id: str,
    max_views: int = 2,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build candidate gallery strictly from accepted episode links predating query_episode_id."""
    q_ep = conn.execute(
        """
        SELECT ep.*, t.native_track_id, r.media_name, r.media_width, r.media_height, r.prompt
        FROM appearance_episodes ep
        JOIN native_tracks t ON t.track_pk = ep.track_pk
        JOIN runs r ON r.run_id = ep.run_id
        WHERE ep.episode_id = ?
        """,
        (query_episode_id,),
    ).fetchone()
    if q_ep is None:
        raise ValueError(f"Query episode not found: {query_episode_id}")

    q_run_id = int(q_ep["run_id"])
    q_media_name = str(q_ep["media_name"])
    q_start_f = q_ep["start_frame"]
    q_start_t = q_ep["start_timestamp_s"]

    q_obs_rows = conn.execute(
        """
        SELECT o.*, t.native_track_id, r.media_name, r.media_path, r.media_kind,
               r.media_width, r.media_height, r.media_fps, r.source_json_path
        FROM episode_observations eo
        JOIN observations o ON o.obs_id = eo.obs_id
        JOIN native_tracks t ON t.track_pk = o.track_pk
        JOIN runs r ON r.run_id = o.run_id
        WHERE eo.episode_id = ?
        ORDER BY COALESCE(o.frame_index, -1), o.obs_id
        """,
        (query_episode_id,),
    ).fetchall()
    if not q_obs_rows:
        raise ValueError(f"Query episode {query_episode_id} has 0 observations.")
    q_obs_formatted = [_format_obs_row(r) for r in q_obs_rows]

    base_select = """
        SELECT e.entity_id, e.label, ep.episode_id,
               ep.start_timestamp_s AS ep_start_timestamp_s,
               ep.end_timestamp_s AS ep_end_timestamp_s,
               o.*, t.native_track_id, r.media_name, r.media_path, r.media_kind,
               r.media_width, r.media_height, r.media_fps, r.source_json_path
        FROM entities e
        JOIN entity_episode_links l
          ON l.entity_id = e.entity_id AND l.status = 'accepted'
        JOIN appearance_episodes ep ON ep.episode_id = l.episode_id
        JOIN runs r ON r.run_id = ep.run_id
        JOIN episode_observations eo ON eo.episode_id = ep.episode_id
        JOIN observations o ON o.obs_id = eo.obs_id
        JOIN native_tracks t ON t.track_pk = o.track_pk
    """
    if q_start_t is not None:
        cand_rows = conn.execute(
            base_select
            + """
            WHERE ep.episode_id != ?
              AND (
                    (r.media_name = ? AND ep.end_timestamp_s IS NOT NULL AND ep.end_timestamp_s < ?)
                 OR (r.media_name != ? AND ep.run_id < ?)
              )
            ORDER BY e.entity_id, ep.run_id, COALESCE(ep.start_timestamp_s, -1),
                     COALESCE(o.frame_index, -1), o.obs_id
            """,
            (query_episode_id, q_media_name, float(q_start_t), q_media_name, q_run_id),
        ).fetchall()
    elif q_start_f is not None:
        cand_rows = conn.execute(
            base_select
            + """
            WHERE ep.episode_id != ?
              AND (
                    (r.media_name = ? AND ep.end_frame IS NOT NULL AND ep.end_frame < ?)
                 OR (r.media_name != ? AND ep.run_id < ?)
              )
            ORDER BY e.entity_id, ep.run_id, COALESCE(ep.start_frame, -1),
                     COALESCE(o.frame_index, -1), o.obs_id
            """,
            (query_episode_id, q_media_name, int(q_start_f), q_media_name, q_run_id),
        ).fetchall()
    else:
        cand_rows = conn.execute(
            base_select
            + """
            WHERE ep.episode_id != ?
              AND ep.run_id < ?
            ORDER BY e.entity_id, ep.run_id, COALESCE(o.frame_index, -1), o.obs_id
            """,
            (query_episode_id, q_run_id),
        ).fetchall()

    by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ep_ids_by_entity: dict[str, set[str]] = defaultdict(set)
    labels: dict[str, str] = {}
    for r in cand_rows:
        eid = str(r["entity_id"])
        labels[eid] = str(r["label"] or eid)
        ep_ids_by_entity[eid].add(str(r["episode_id"]))
        rec = _format_obs_row(r)
        rec["episode_id"] = str(r["episode_id"])
        by_entity[eid].append(rec)

    gallery: list[dict[str, Any]] = []
    for eid in sorted(by_entity.keys()):
        all_past = by_entity[eid]
        selected = select_distinct_episode_obs(all_past, max_views=max_views)
        gallery.append(
            {
                "entity_id": eid,
                "label": labels[eid],
                "episode_ids": sorted(ep_ids_by_entity[eid]),
                "all_past_obs": all_past,
                "selected_obs": selected,
            }
        )

    valid_q = [o for o in q_obs_formatted if has_valid_bbox(o)] or q_obs_formatted
    query_info = {
        "episode_id": query_episode_id,
        "run_id": q_run_id,
        "track_pk": int(q_ep["track_pk"]),
        "native_track_id": str(q_ep["native_track_id"]),
        "start_frame": q_start_f,
        "end_frame": q_ep["end_frame"],
        "start_timestamp_s": q_start_t,
        "end_timestamp_s": q_ep["end_timestamp_s"],
        "prompt": str(q_ep["prompt"]),
        "all_obs": q_obs_formatted,
        "representative_obs": valid_q[len(valid_q) // 2],
    }
    return query_info, gallery


def compute_episode_motion_diagnostics(conn: sqlite3.Connection, episode_id: str) -> dict[str, Any]:
    """Compute observable intra-episode trajectory jump diagnostics."""
    rows = conn.execute(
        """
        SELECT o.frame_index, o.bbox_x1, o.bbox_y1, o.bbox_x2, o.bbox_y2,
               r.media_width, r.media_height
        FROM episode_observations eo
        JOIN observations o ON o.obs_id = eo.obs_id
        JOIN runs r ON r.run_id = o.run_id
        WHERE eo.episode_id = ?
        ORDER BY COALESCE(o.frame_index, -1), o.obs_id
        """,
        (episode_id,),
    ).fetchall()
    if len(rows) < 2:
        return {"episode_id": episode_id, "obs_count": len(rows), "max_step_jump_norm": 0.0}
    max_jump_px = 0.0
    max_jump_norm: float | None = (
        0.0 if (rows[0]["media_width"] and rows[0]["media_height"]) else None
    )
    max_jump_frames: tuple[int | None, int | None] = (None, None)
    prev_px: tuple[float, float] | None = None
    prev_norm: tuple[float, float] | None = None
    prev_f = None
    for r in rows:
        cx_px = (float(r["bbox_x1"]) + float(r["bbox_x2"])) / 2.0
        cy_px = (float(r["bbox_y1"]) + float(r["bbox_y2"])) / 2.0
        w = float(r["media_width"]) if r["media_width"] else None
        h = float(r["media_height"]) if r["media_height"] else None
        if prev_px is not None:
            d_px = math.hypot(cx_px - prev_px[0], cy_px - prev_px[1])
            if d_px > max_jump_px:
                max_jump_px = d_px
                max_jump_frames = (prev_f, r["frame_index"])
        if w and h:
            cn = (cx_px / w, cy_px / h)
            if prev_norm is not None:
                d_n = math.hypot(cn[0] - prev_norm[0], cn[1] - prev_norm[1])
                if max_jump_norm is None or d_n > max_jump_norm:
                    max_jump_norm = d_n
            prev_norm = cn
        else:
            max_jump_norm = None
        prev_px = (cx_px, cy_px)
        prev_f = r["frame_index"]
    return {
        "episode_id": episode_id,
        "obs_count": len(rows),
        "max_step_jump_px": round(max_jump_px, 2),
        "max_step_jump_norm": round(max_jump_norm, 4) if max_jump_norm is not None else None,
        "max_jump_frames": list(max_jump_frames),
    }
