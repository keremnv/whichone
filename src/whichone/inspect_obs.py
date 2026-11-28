"""Read-only visual observation inspector, contact-sheet renderer, and crop encoder."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .sql_query import open_strict_readonly
from .store import VIDEO_EXTS, discover_media_path

DEFAULT_PAD_FRAC = 0.10
DEFAULT_TILE_SIZE = 320
HARD_MAX_TILE_SIZE = 512
HARD_MAX_PANELS = 9
LETTERBOX_SIZE = 384
BG_RGB = (28, 30, 34)
PAD_RGB = (114, 114, 114)
HEADER_BG = (18, 20, 24)


class InspectError(RuntimeError):
    """Raised when an observation, episode, or source media file cannot be inspected."""


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table_name,)
    ).fetchone()
    return row is not None


def _fetch_obs_metadata(conn: sqlite3.Connection, obs_id: int) -> dict[str, Any]:
    row = conn.execute(
        """
        SELECT o.obs_id, o.run_id, o.track_pk, o.obs_index, o.frame_index,
               o.timestamp_s, o.class_name,
               o.bbox_x1, o.bbox_y1, o.bbox_x2, o.bbox_y2, o.confidence,
               o.keyframe_path, o.crop_path, o.mask_json_ref,
               t.native_track_id,
               r.media_kind, r.media_name, r.media_path, r.media_width, r.media_height,
               r.media_fps, r.model, r.prompt, r.source_json_path
        FROM observations o
        JOIN native_tracks t ON t.track_pk = o.track_pk
        JOIN runs r ON r.run_id = o.run_id
        WHERE o.obs_id = ?
        """,
        (obs_id,),
    ).fetchone()
    if row is None:
        raise InspectError(f"Observation not found: obs_id={obs_id}")

    rec = dict(row)
    rec["bbox_xyxy"] = [
        float(rec["bbox_x1"]),
        float(rec["bbox_y1"]),
        float(rec["bbox_x2"]),
        float(rec["bbox_y2"]),
    ]

    episode_id: str | None = None
    timestamp_s: float | None = (
        float(rec["timestamp_s"]) if rec["timestamp_s"] is not None else None
    )
    accepted_entities: list[str] = []
    proposed_entities: list[str] = []

    if _table_exists(conn, "episode_observations") and _table_exists(conn, "appearance_episodes"):
        ep_row = conn.execute(
            """
            SELECT ep.episode_id, ep.derivation_params_json
            FROM episode_observations eo
            JOIN appearance_episodes ep ON ep.episode_id = eo.episode_id
            WHERE eo.obs_id = ?
            ORDER BY ep.episode_id
            LIMIT 1
            """,
            (obs_id,),
        ).fetchone()
        if ep_row is not None:
            episode_id = str(ep_row["episode_id"])
            if timestamp_s is None and rec["frame_index"] is not None:
                try:
                    dparams = json.loads(ep_row["derivation_params_json"] or "{}")
                    fps = float(dparams.get("fps") or rec.get("media_fps") or 0.0)
                    if fps > 0:
                        timestamp_s = round(int(rec["frame_index"]) / fps, 3)
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
            if _table_exists(conn, "entity_episode_links"):
                links = conn.execute(
                    """
                    SELECT entity_id, status FROM entity_episode_links
                    WHERE episode_id = ? AND status IN ('accepted', 'proposed')
                    ORDER BY episode_link_id
                    """,
                    (episode_id,),
                ).fetchall()
                accepted_entities = sorted(
                    {str(lr["entity_id"]) for lr in links if lr["status"] == "accepted"}
                )
                proposed_entities = sorted(
                    {str(lr["entity_id"]) for lr in links if lr["status"] == "proposed"}
                )

    if timestamp_s is None and rec["frame_index"] is not None and rec.get("media_fps"):
        fps = float(rec["media_fps"])
        if fps > 0:
            timestamp_s = round(int(rec["frame_index"]) / fps, 3)

    rec["episode_id"] = episode_id
    rec["timestamp_s"] = timestamp_s
    rec["accepted_entity_ids"] = accepted_entities
    rec["proposed_entity_ids"] = proposed_entities
    return rec


def _resolve_existing_path(raw: str | None, source_json_path: str | None = None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    if source_json_path:
        cand = Path(source_json_path).parent / raw
        if cand.is_file():
            return cand
    return None


def extract_video_frame_exact(video_path: Path, frame_index: int) -> Image.Image:
    """Decode exact 0-based frame_index from video_path via ffmpeg into an RGB PIL Image."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"select=eq(n\\,{int(frame_index)})",
            "-vsync",
            "0",
            "-vframes",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise InspectError(
            f"ffmpeg failed extracting frame {frame_index} from {video_path}: {err or 'empty PNG'}"
        )
    with Image.open(io.BytesIO(proc.stdout)) as im:
        return im.convert("RGB")


def load_full_frame(obs_meta: dict[str, Any]) -> tuple[Image.Image, str]:
    """Load clean raw source frame, preferring direct video decode over detector keyframes."""
    src_raw = str(obs_meta.get("source_json_path") or "")
    src_path = Path(src_raw) if src_raw else None
    media_file = discover_media_path(
        src_path, str(obs_meta["media_name"]), obs_meta.get("media_path")
    )
    is_video_file = (
        media_file is not None
        and media_file.suffix.lower() in VIDEO_EXTS
        and obs_meta.get("frame_index") is not None
    )
    if is_video_file and media_file is not None:
        img = extract_video_frame_exact(media_file, int(obs_meta["frame_index"]))
        return img, f"video:{media_file.name}#f{obs_meta['frame_index']}"

    kf = _resolve_existing_path(obs_meta.get("keyframe_path"), src_raw)
    if kf is not None:
        with Image.open(kf) as im:
            return im.convert("RGB"), f"keyframe:{kf.name}"

    if media_file is None:
        raise InspectError(
            f"Source media not found on disk for obs_id={obs_meta['obs_id']} "
            f"(media_name={obs_meta['media_name']}, media_path={obs_meta.get('media_path')})."
        )
    with Image.open(media_file) as im:
        return im.convert("RGB"), f"image:{media_file.name}"


def crop_padded(
    frame_img: Image.Image, box: list[float], pad_frac: float = DEFAULT_PAD_FRAC
) -> Image.Image:
    w, h = frame_img.size
    x1, y1, x2, y2 = box
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * max(0.0, float(pad_frac))
    py = bh * max(0.0, float(pad_frac))
    left = max(0, int(math.floor(x1 - px)))
    top = max(0, int(math.floor(y1 - py)))
    right = min(w, int(math.ceil(x2 + px)))
    bottom = min(h, int(math.ceil(y2 + py)))
    if right <= left or bottom <= top:
        raise InspectError(f"Degenerate crop box {box} on frame size {w}x{h}.")
    return frame_img.crop((left, top, right, bottom))


def load_crop_image(
    obs_meta: dict[str, Any], pad_frac: float = DEFAULT_PAD_FRAC
) -> tuple[Image.Image, str]:
    cp = _resolve_existing_path(obs_meta.get("crop_path"), obs_meta.get("source_json_path"))
    if cp is not None:
        with Image.open(cp) as im:
            return im.convert("RGB"), f"crop:{cp.name}"
    frame_img, src = load_full_frame(obs_meta)
    return crop_padded(frame_img, obs_meta["bbox_xyxy"], pad_frac), src


def encode_letterbox_data_url(
    img: Image.Image, *, size: int = LETTERBOX_SIZE, pad_rgb: tuple[int, int, int] = PAD_RGB
) -> dict[str, Any]:
    """Encode an RGB PIL Image into a canonical square letterboxed PNG data URL + SHA-256."""
    w, h = img.size
    scale = min(size / max(1, w), size / max(1, h))
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), pad_rgb)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    raw = buf.getvalue()
    return {
        "bytes": len(raw),
        "sha256": _sha256_bytes(raw),
        "data_url": f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}",
    }


def _annotate_full_frame(frame_img: Image.Image, obs_meta: dict[str, Any]) -> Image.Image:
    out = frame_img.copy()
    draw = ImageDraw.Draw(out)
    x1, y1, x2, y2 = obs_meta["bbox_xyxy"]
    if obs_meta["accepted_entity_ids"]:
        color = (46, 204, 113)
    elif obs_meta["proposed_entity_ids"]:
        color = (241, 196, 15)
    else:
        color = (52, 172, 224)
    for k in range(3):
        draw.rectangle([x1 - k, y1 - k, x2 + k, y2 + k], outline=color)

    ts_txt = f"{obs_meta['timestamp_s']}s" if obs_meta["timestamp_s"] is not None else "?"
    acc_txt = ",".join(obs_meta["accepted_entity_ids"]) or "none"
    prop_txt = ",".join(obs_meta["proposed_entity_ids"]) or "none"
    conf_txt = f"{obs_meta['confidence']:.2f}" if obs_meta["confidence"] is not None else "?"
    cls_txt = f" | cls={obs_meta['class_name']}" if obs_meta.get("class_name") else ""
    banner = (
        f"obs={obs_meta['obs_id']} | f={obs_meta['frame_index']} ({ts_txt}) | "
        f"trk={obs_meta['native_track_id']}{cls_txt} | conf={conf_txt} | "
        f"accepted={acc_txt} | proposed={prop_txt}"
    )
    draw.rectangle([0, 0, out.width, 22], fill=HEADER_BG)
    draw.text((6, 5), banner, fill=(240, 240, 240))
    return out


def _make_labelled_tile(crop_img: Image.Image, lines: list[str], tile_size: int) -> Image.Image:
    header_h = 16 * len(lines) + 8
    tile = Image.new("RGB", (tile_size, tile_size + header_h), BG_RGB)
    draw = ImageDraw.Draw(tile)
    draw.rectangle([0, 0, tile_size, header_h], fill=HEADER_BG)
    for idx, line in enumerate(lines):
        draw.text((6, 4 + idx * 16), line[:44], fill=(235, 238, 245))

    cw, ch = crop_img.size
    scale = min(tile_size / max(1, cw), tile_size / max(1, ch))
    nw = max(1, round(cw * scale))
    nh = max(1, round(ch * scale))
    resized = crop_img.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (tile_size, tile_size), PAD_RGB)
    canvas.paste(resized, ((tile_size - nw) // 2, (tile_size - nh) // 2))
    tile.paste(canvas, (0, header_h))
    return tile


def _encode_image(img: Image.Image, *, image_format: str = "PNG") -> tuple[bytes, str, str]:
    buf = io.BytesIO()
    fmt = image_format.upper()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=85, optimize=True)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    raw = buf.getvalue()
    return raw, mime, _sha256_bytes(raw)


def _episode_obs_ids(conn: sqlite3.Connection, episode_id: str) -> list[int]:
    if not _table_exists(conn, "episode_observations"):
        raise InspectError("Database does not contain episode_observations table.")
    rows = conn.execute(
        """
        SELECT o.obs_id
        FROM episode_observations eo
        JOIN observations o ON o.obs_id = eo.obs_id
        WHERE eo.episode_id = ?
        ORDER BY COALESCE(o.frame_index, -1), o.obs_id
        """,
        (episode_id,),
    ).fetchall()
    if not rows:
        raise InspectError(f"Episode not found or has 0 observations: {episode_id}")
    return [int(r["obs_id"]) for r in rows]


def _pick_even_indices(n: int, k: int) -> list[int]:
    if n <= k:
        return list(range(n))
    if k <= 1:
        return [n // 2]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def inspect_observation_bytes(
    db_path: Path,
    *,
    obs_id: int | None = None,
    episode_id: str | None = None,
    view: str = "crop",
    pad_frac: float = DEFAULT_PAD_FRAC,
    max_frames: int = 3,
    tile_size: int = DEFAULT_TILE_SIZE,
    image_format: str = "PNG",
) -> tuple[bytes, str, dict[str, Any]]:
    """Render crop, annotated frame, or episode strip in memory using strict read-only SQLite."""
    eff_tile = max(64, min(HARD_MAX_TILE_SIZE, int(tile_size)))
    eff_max_frames = max(1, min(HARD_MAX_PANELS, int(max_frames)))
    conn = open_strict_readonly(db_path)
    try:
        if view == "strip":
            if not episode_id:
                raise InspectError("--view strip requires episode_id.")
            all_oids = _episode_obs_ids(conn, episode_id)
            chosen_oids = [all_oids[i] for i in _pick_even_indices(len(all_oids), eff_max_frames)]
            tiles: list[Image.Image] = []
            metas: list[dict[str, Any]] = []
            for oid in chosen_oids:
                meta = _fetch_obs_metadata(conn, oid)
                crop_im, src = load_crop_image(meta, pad_frac)
                meta["pixel_source"] = src
                metas.append(meta)
                ts_txt = f"{meta['timestamp_s']}s" if meta["timestamp_s"] is not None else "?"
                acc = ",".join(meta["accepted_entity_ids"]) or "-"
                prop = ",".join(meta["proposed_entity_ids"]) or "-"
                tiles.append(
                    _make_labelled_tile(
                        crop_im,
                        [
                            f"obs={oid} | f={meta['frame_index']} ({ts_txt})",
                            f"ep={episode_id[:20]} | trk={meta['native_track_id']}",
                            f"acc={acc} | prop={prop}",
                        ],
                        tile_size=eff_tile,
                    )
                )
            gap = 8
            tw, th = tiles[0].size
            sheet = Image.new("RGB", (len(tiles) * tw + (len(tiles) - 1) * gap, th), BG_RGB)
            for idx, tile in enumerate(tiles):
                sheet.paste(tile, (idx * (tw + gap), 0))
            raw, mime, sha = _encode_image(sheet, image_format=image_format)
            meta_out = {
                "view": "strip",
                "episode_id": episode_id,
                "obs_ids": chosen_oids,
                "total_episode_obs": len(all_oids),
                "size_wh": [sheet.width, sheet.height],
                "mime_type": mime,
                "bytes": len(raw),
                "sha256": sha,
                "observations": [
                    {
                        "obs_id": m["obs_id"],
                        "frame_index": m["frame_index"],
                        "timestamp_s": m["timestamp_s"],
                        "class_name": m.get("class_name"),
                        "accepted_entity_ids": m["accepted_entity_ids"],
                        "proposed_entity_ids": m["proposed_entity_ids"],
                        "pixel_source": m["pixel_source"],
                    }
                    for m in metas
                ],
            }
            return raw, mime, meta_out

        if obs_id is None:
            if not episode_id:
                raise InspectError("Provide obs_id or episode_id.")
            all_oids = _episode_obs_ids(conn, episode_id)
            obs_id = all_oids[len(all_oids) // 2]

        meta = _fetch_obs_metadata(conn, obs_id)
        if view == "crop":
            img, src = load_crop_image(meta, pad_frac)
        elif view == "frame":
            full_img, src = load_full_frame(meta)
            img = _annotate_full_frame(full_img, meta)
        else:
            raise InspectError(f"Unsupported view mode: {view}")

        raw, mime, sha = _encode_image(img, image_format=image_format)
        meta_out = {
            "view": view,
            "obs_id": meta["obs_id"],
            "episode_id": meta["episode_id"],
            "run_id": meta["run_id"],
            "media_name": meta["media_name"],
            "native_track_id": meta["native_track_id"],
            "class_name": meta.get("class_name"),
            "frame_index": meta["frame_index"],
            "timestamp_s": meta["timestamp_s"],
            "bbox_xyxy": meta["bbox_xyxy"],
            "confidence": meta["confidence"],
            "accepted_entity_ids": meta["accepted_entity_ids"],
            "proposed_entity_ids": meta["proposed_entity_ids"],
            "pixel_source": src,
            "size_wh": [img.width, img.height],
            "mime_type": mime,
            "bytes": len(raw),
            "sha256": sha,
        }
        return raw, mime, meta_out
    finally:
        conn.close()


def inspect_observation(
    db_path: Path,
    *,
    obs_id: int | None = None,
    episode_id: str | None = None,
    view: str = "crop",
    pad_frac: float = DEFAULT_PAD_FRAC,
    max_frames: int = 3,
    tile_size: int = DEFAULT_TILE_SIZE,
    out_path: Path,
) -> dict[str, Any]:
    raw, _mime, meta = inspect_observation_bytes(
        db_path,
        obs_id=obs_id,
        episode_id=episode_id,
        view=view,
        pad_frac=pad_frac,
        max_frames=max_frames,
        tile_size=tile_size,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    meta["output_path"] = str(out_path)
    return meta


def compare_observations_bytes(
    db_path: Path,
    *,
    obs_ids: list[int] | None = None,
    episode_ids: list[str] | None = None,
    pad_frac: float = DEFAULT_PAD_FRAC,
    tile_size: int = DEFAULT_TILE_SIZE,
    cols: int = 3,
    image_format: str = "PNG",
) -> tuple[bytes, str, dict[str, Any]]:
    """Render a bounded side-by-side comparison contact sheet in memory."""
    eff_tile = max(64, min(HARD_MAX_TILE_SIZE, int(tile_size)))
    conn = open_strict_readonly(db_path)
    try:
        resolved_oids: list[int] = list(obs_ids or [])
        for ep_id in episode_ids or []:
            ep_oids = _episode_obs_ids(conn, ep_id)
            resolved_oids.append(ep_oids[len(ep_oids) // 2])
        if len(resolved_oids) < 2:
            raise InspectError("compare requires at least 2 observations/episodes.")
        if len(resolved_oids) > HARD_MAX_PANELS:
            raise InspectError(
                f"compare supports at most {HARD_MAX_PANELS} panels (got {len(resolved_oids)})."
            )

        tiles: list[Image.Image] = []
        items_out: list[dict[str, Any]] = []
        for idx, oid in enumerate(resolved_oids, 1):
            meta = _fetch_obs_metadata(conn, oid)
            crop_im, src = load_crop_image(meta, pad_frac)
            ts_txt = f"{meta['timestamp_s']}s" if meta["timestamp_s"] is not None else "?"
            acc = ",".join(meta["accepted_entity_ids"]) or "-"
            prop = ",".join(meta["proposed_entity_ids"]) or "-"
            ep_short = (meta["episode_id"] or "no-ep")[:20]
            tiles.append(
                _make_labelled_tile(
                    crop_im,
                    [
                        f"#{idx} obs={oid} | f={meta['frame_index']} ({ts_txt})",
                        f"ep={ep_short} | trk={meta['native_track_id']}",
                        f"acc={acc} | prop={prop}",
                    ],
                    tile_size=eff_tile,
                )
            )
            items_out.append(
                {
                    "panel": idx,
                    "obs_id": oid,
                    "episode_id": meta["episode_id"],
                    "run_id": meta["run_id"],
                    "class_name": meta.get("class_name"),
                    "frame_index": meta["frame_index"],
                    "timestamp_s": meta["timestamp_s"],
                    "accepted_entity_ids": meta["accepted_entity_ids"],
                    "proposed_entity_ids": meta["proposed_entity_ids"],
                    "pixel_source": src,
                }
            )

        n_cols = max(1, min(int(cols), len(tiles)))
        n_rows = math.ceil(len(tiles) / n_cols)
        gap = 8
        tw, th = tiles[0].size
        sheet = Image.new(
            "RGB",
            (n_cols * tw + (n_cols - 1) * gap, n_rows * th + (n_rows - 1) * gap),
            BG_RGB,
        )
        for i, tile in enumerate(tiles):
            r, c = divmod(i, n_cols)
            sheet.paste(tile, (c * (tw + gap), r * (th + gap)))

        raw, mime, sha = _encode_image(sheet, image_format=image_format)
        meta_out = {
            "mode": "compare",
            "panel_count": len(tiles),
            "size_wh": [sheet.width, sheet.height],
            "mime_type": mime,
            "bytes": len(raw),
            "sha256": sha,
            "panels": items_out,
        }
        return raw, mime, meta_out
    finally:
        conn.close()


def compare_observations(
    db_path: Path,
    *,
    obs_ids: list[int] | None = None,
    episode_ids: list[str] | None = None,
    pad_frac: float = DEFAULT_PAD_FRAC,
    tile_size: int = DEFAULT_TILE_SIZE,
    cols: int = 3,
    out_path: Path,
) -> dict[str, Any]:
    raw, _mime, meta = compare_observations_bytes(
        db_path,
        obs_ids=obs_ids,
        episode_ids=episode_ids,
        pad_frac=pad_frac,
        tile_size=tile_size,
        cols=cols,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    meta["output_path"] = str(out_path)
    return meta
