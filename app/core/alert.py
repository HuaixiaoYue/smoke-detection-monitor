from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


@dataclass
class AlertEvent:
    timestamp: str
    source_type: str
    source_id: str
    confidence: float
    raw_image_path: str
    annotated_image_path: str
    message: str


class AlertManager:
    def __init__(self, output_root: str = "outputs/events", log_name: str = "events.jsonl"):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_root / log_name

    def save_event(
        self,
        frame: np.ndarray,
        annotated_frame: np.ndarray,
        source_type: str,
        source_id: str,
        confidence: float,
        message: str = "检测到吸烟违规行为",
    ) -> AlertEvent:
        now = datetime.now()
        day_dir = self.output_root / now.strftime("%Y%m%d")
        day_dir.mkdir(parents=True, exist_ok=True)

        base_name = now.strftime("%H%M%S_%f")[:-3]
        safe_source = str(source_id).replace("/", "_").replace("\\", "_").replace(":", "_")
        stem = f"{base_name}_{source_type}_{safe_source}_conf{confidence:.2f}"
        raw_path = day_dir / f"{stem}_raw.jpg"
        ann_path = day_dir / f"{stem}_ann.jpg"

        cv2.imwrite(str(raw_path), frame)
        cv2.imwrite(str(ann_path), annotated_frame)

        event = AlertEvent(
            timestamp=now.isoformat(timespec="seconds"),
            source_type=source_type,
            source_id=source_id,
            confidence=confidence,
            raw_image_path=str(raw_path),
            annotated_image_path=str(ann_path),
            message=message,
        )
        self._append_log(event)
        return event

    def _append_log(self, event: AlertEvent) -> None:
        payload = {
            "timestamp": event.timestamp,
            "source_type": event.source_type,
            "source_id": event.source_id,
            "confidence": event.confidence,
            "raw_image_path": event.raw_image_path,
            "annotated_image_path": event.annotated_image_path,
            "message": event.message,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
