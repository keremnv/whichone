"""FPS-calibrated short-buffer greedy tracker for low- and standard-FPS video streams.

Why this ships in Core:
  30fps-tuned ByteTrack defaults silently break on low-FPS streams (e.g. 2 fps):
    - 1st-frame unconfirmed detections are dropped under fast hand motion,
    - track_buffer=30 stretches to 15 seconds at 2 fps, causing cross-absence merges.
  ShortBufferTracker scales its disappearance buffer to actual stream FPS, emits detections
  on frame 1 without unconfirmed-track lag, and falls back from IoU to normalized center
  distance for rapid displacements while respecting optional class matching.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def box_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


@dataclass
class ShortBufferTracker:
    """FPS-calibrated short-buffer greedy multi-object tracker."""

    max_gap_seconds: float = 1.0
    min_iou: float = 0.15
    max_center_dist_norm: float = 0.30
    match_same_class: bool = False

    def track(
        self,
        per_frame_dets: list[list[dict[str, Any]]],
        *,
        width: int,
        height: int,
        fps: float = 2.0,
        max_gap_frames: int | None = None,
    ) -> list[dict[str, Any]]:
        """Assign run-local native track IDs (`object_id`) to per-frame detections."""
        eff_gap = (
            int(max_gap_frames)
            if max_gap_frames is not None
            else max(1, int(round(self.max_gap_seconds * max(0.1, float(fps)))))
        )
        w = max(1.0, float(width))
        h = max(1.0, float(height))

        active: list[dict[str, Any]] = []
        next_tid = 1
        out_obs: list[dict[str, Any]] = []

        def norm_box(b: list[float]) -> list[float]:
            return [b[0] / w, b[1] / h, b[2] / w, b[3] / h]

        def center_norm(b: list[float]) -> tuple[float, float]:
            return ((b[0] + b[2]) / (2.0 * w), (b[1] + b[3]) / (2.0 * h))

        for f_idx, dets in enumerate(per_frame_dets):
            active = [t for t in active if (f_idx - t["last_frame"]) <= eff_gap]
            used_tracks: set[int] = set()
            used_dets: set[int] = set()

            pairs: list[tuple[float, int, int]] = []
            for ti, tr in enumerate(active):
                tr_bn = norm_box(tr["last_box"])
                tr_c = center_norm(tr["last_box"])
                for di, det in enumerate(dets):
                    if (
                        self.match_same_class
                        and tr.get("class_name")
                        and det.get("class_name")
                        and tr["class_name"] != det["class_name"]
                    ):
                        continue
                    dbn = norm_box(det["bbox_xyxy"])
                    iou_v = box_iou(tr_bn, dbn)
                    dc = center_norm(det["bbox_xyxy"])
                    dist = math.hypot(dc[0] - tr_c[0], dc[1] - tr_c[1])
                    if iou_v >= self.min_iou:
                        pairs.append((2.0 + iou_v, ti, di))
                    elif dist <= self.max_center_dist_norm:
                        pairs.append((1.0 - dist, ti, di))

            pairs.sort(key=lambda x: x[0], reverse=True)
            det_to_tid: dict[int, str] = {}
            for _score, ti, di in pairs:
                if ti in used_tracks or di in used_dets:
                    continue
                used_tracks.add(ti)
                used_dets.add(di)
                active[ti]["last_frame"] = f_idx
                active[ti]["last_box"] = dets[di]["bbox_xyxy"]
                if dets[di].get("class_name"):
                    active[ti]["class_name"] = dets[di]["class_name"]
                det_to_tid[di] = active[ti]["tid"]

            for di, det in enumerate(dets):
                if di not in det_to_tid:
                    tid = str(next_tid)
                    next_tid += 1
                    active.append(
                        {
                            "tid": tid,
                            "last_frame": f_idx,
                            "last_box": det["bbox_xyxy"],
                            "class_name": det.get("class_name"),
                        }
                    )
                    det_to_tid[di] = tid
                ts_s = det.get("timestamp_s")
                if ts_s is None and fps > 0:
                    ts_s = round(f_idx / float(fps), 4)
                out_obs.append(
                    {
                        **det,
                        "frame_index": f_idx,
                        "timestamp_s": ts_s,
                        "object_id": det_to_tid[di],
                    }
                )

        return out_obs
