from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    bbox_xyxy: list[float]


class YoloDetector:
    def __init__(self, model_path: str, device: str = "0"):
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_file}")
        self.model_path = str(model_file)
        self.device = device
        self.model = YOLO(self.model_path)

    def predict(self, frame: np.ndarray, conf: float) -> tuple[np.ndarray, list[Detection], dict[str, Any]]:
        results = self.model.predict(
            source=frame,
            conf=conf,
            device=self.device,
            show=False,
            verbose=False,
        )
        result = results[0]
        annotated = result.plot()
        names = result.names
        detections: list[Detection] = []
        if result.boxes is not None:
            boxes = result.boxes
            for xyxy, score, cls_tensor in zip(boxes.xyxy.cpu(), boxes.conf.cpu(), boxes.cls.cpu()):
                cls_id = int(cls_tensor.item())
                detections.append(
                    Detection(
                        cls_id=cls_id,
                        cls_name=names.get(cls_id, str(cls_id)),
                        conf=float(score.item()),
                        bbox_xyxy=[float(v) for v in xyxy.tolist()],
                    )
                )

        info = {
            "orig_shape": result.orig_shape,
            "path": result.path,
        }
        return annotated, detections, info
