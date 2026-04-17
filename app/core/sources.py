from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class FramePacket:
    frame: np.ndarray
    source_type: str
    source_id: str
    frame_index: int
    timestamp_ms: float


class BaseSource:
    def open(self) -> None:
        raise NotImplementedError

    def read(self) -> Optional[FramePacket]:
        raise NotImplementedError

    def release(self) -> None:
        raise NotImplementedError


class ImageSource(BaseSource):
    def __init__(self, image_path: str):
        self.image_path = str(Path(image_path))
        self._has_sent = False

    def open(self) -> None:
        if not Path(self.image_path).exists():
            raise FileNotFoundError(f"图片不存在: {self.image_path}")
        self._has_sent = False

    def read(self) -> Optional[FramePacket]:
        if self._has_sent:
            return None
        frame = cv2.imread(self.image_path)
        if frame is None:
            raise RuntimeError(f"无法读取图片: {self.image_path}")
        self._has_sent = True
        return FramePacket(
            frame=frame,
            source_type="image",
            source_id=self.image_path,
            frame_index=0,
            timestamp_ms=cv2.getTickCount() / cv2.getTickFrequency() * 1000.0,
        )

    def release(self) -> None:
        return


class VideoCaptureSource(BaseSource):
    def __init__(self, source: int | str, source_type: str):
        self.source = source
        self.source_type = source_type
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_index = 0

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开输入源: {self.source}")
        self._frame_index = 0

    def read(self) -> Optional[FramePacket]:
        if self._cap is None:
            raise RuntimeError("输入源尚未打开")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        packet = FramePacket(
            frame=frame,
            source_type=self.source_type,
            source_id=str(self.source),
            frame_index=self._frame_index,
            timestamp_ms=cv2.getTickCount() / cv2.getTickFrequency() * 1000.0,
        )
        self._frame_index += 1
        return packet

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def create_source(source_type: str, file_path: str = "", camera_index: int = 0) -> BaseSource:
    if source_type == "图片":
        return ImageSource(file_path)
    if source_type == "视频":
        if not file_path:
            raise ValueError("视频模式下必须提供文件路径")
        return VideoCaptureSource(file_path, source_type="video")
    if source_type == "摄像头":
        return VideoCaptureSource(camera_index, source_type="camera")
    raise ValueError(f"不支持的输入源类型: {source_type}")
