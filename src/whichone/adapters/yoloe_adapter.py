"""Local open-vocabulary YOLOE-26 perception adapter (`[yoloe]` optional AGPL-3.0 extra).

Supports:
  - Single or multi-class text prompts (`prompt="person, cup, book"` or `["person", "cup"]`),
  - Prompt-free 4,585-class LRPC discovery (`prompt=None` with `*-pf.pt` checkpoints),
  - Core's FPS-calibrated `ShortBufferTracker` (recommended for low-FPS video) or Ultralytics
    ByteTrack.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..store import probe_media_info, utc_now
from ..tracking import ShortBufferTracker


@dataclass
class YOLOEAdapter:
    """PerceptionAdapter wrapping ultralytics.YOLOE + Core's ShortBufferTracker."""

    weights_path: Path
    model_tag: str | None = None
    nms_free: bool = True
    device: str = "cpu"
    tracker: ShortBufferTracker = field(
        default_factory=lambda: ShortBufferTracker(
            max_gap_seconds=1.0, min_iou=0.15, max_center_dist_norm=0.30, match_same_class=False
        )
    )

    def run(
        self,
        media_path: Path,
        *,
        prompt: str | list[str] | None = None,
        conf: float = 0.25,
        out_records_json: Path | None = None,
        match_same_class: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        from ultralytics import YOLOE

        weights_p = Path(self.weights_path).resolve()
        weights_p.parent.mkdir(parents=True, exist_ok=True)
        prev_cwd = Path.cwd()
        os.chdir(weights_p.parent)
        try:
            model = YOLOE(str(weights_p))
            prompt_list: list[str] | None = None
            if isinstance(prompt, str) and prompt.strip():
                prompt_list = [p.strip() for p in prompt.split(",") if p.strip()]
            elif isinstance(prompt, list) and prompt:
                prompt_list = [str(p).strip() for p in prompt if str(p).strip()]
            if prompt_list:
                model.set_classes(prompt_list, model.get_text_pe(prompt_list))
        finally:
            os.chdir(prev_cwd)

        fps, w, h = probe_media_info(media_path)
        eff_fps = float(fps or 2.0)

        t0 = time.perf_counter()
        per_frame_dets: list[list[dict[str, Any]]] = []
        stream = model.predict(
            source=str(media_path),
            conf=conf,
            nms=(not self.nms_free),
            stream=True,
            verbose=False,
            device=self.device,
        )
        for res in stream:
            if w is None or h is None:
                h, w = int(res.orig_shape[0]), int(res.orig_shape[1])
            frame_dets: list[dict[str, Any]] = []
            boxes = res.boxes
            names = res.names or {}
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                clss = boxes.cls.cpu().tolist()
                for bb, cf, cl in zip(xyxy, confs, clss, strict=True):
                    cls_id = int(cl)
                    cls_name = (
                        names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                    )
                    frame_dets.append(
                        {
                            "class_name": str(cls_name),
                            "bbox_xyxy": [round(float(v), 2) for v in bb],
                            "confidence": round(float(cf), 4),
                            "mask": None,
                        }
                    )
            per_frame_dets.append(frame_dets)

        elapsed_s = time.perf_counter() - t0
        eff_w = int(w or 1)
        eff_h = int(h or 1)
        tracker = self.tracker
        if match_same_class is not None:
            tracker = ShortBufferTracker(
                max_gap_seconds=self.tracker.max_gap_seconds,
                min_iou=self.tracker.min_iou,
                max_center_dist_norm=self.tracker.max_center_dist_norm,
                match_same_class=match_same_class,
            )
        observations = tracker.track(per_frame_dets, width=eff_w, height=eff_h, fps=eff_fps)
        tracks = sorted({str(o["object_id"]) for o in observations})
        prompt_str = ", ".join(prompt_list) if prompt_list else "<prompt-free>"
        n_frames = len(per_frame_dets)

        records = {
            "timestamp_utc": utc_now(),
            "model": self.model_tag or weights_p.stem,
            "media": media_path.name,
            "media_path": str(media_path.resolve()),
            "media_size_wh": [eff_w, eff_h],
            "fps": round(eff_fps, 4),
            "prompt": prompt_str,
            "outcome": "completed",
            "frame_count": n_frames,
            "elapsed_s": round(elapsed_s, 3),
            "ms_per_frame": round((elapsed_s / max(1, n_frames)) * 1000.0, 1),
            "tracks": tracks,
            "observations": observations,
        }
        if out_records_json is not None:
            out_records_json.parent.mkdir(parents=True, exist_ok=True)
            out_records_json.write_text(json.dumps(records, indent=2), encoding="utf-8")
        return records
