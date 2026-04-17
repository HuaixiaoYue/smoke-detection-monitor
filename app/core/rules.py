from __future__ import annotations

import time
from dataclasses import dataclass

from app.core.detector import Detection


@dataclass
class RuleDecision:
    active: bool
    triggered: bool
    best_conf: float
    reason: str


class ViolationRuleEngine:
    def __init__(
        self,
        target_class: str = "smoking",
        conf_threshold: float = 0.5,
        consecutive_frames: int = 3,
        cooldown_seconds: float = 10.0,
    ):
        self.target_class = target_class
        self.conf_threshold = conf_threshold
        self.consecutive_frames = consecutive_frames
        self.cooldown_seconds = cooldown_seconds
        self._hit_frames = 0
        self._last_trigger_ts = 0.0

    def reset(self) -> None:
        self._hit_frames = 0
        self._last_trigger_ts = 0.0

    def evaluate(self, detections: list[Detection], now_ts: float | None = None) -> RuleDecision:
        now = time.time() if now_ts is None else now_ts
        matched = [
            d for d in detections if d.cls_name == self.target_class and d.conf >= self.conf_threshold
        ]
        best_conf = max((d.conf for d in matched), default=0.0)

        if matched:
            self._hit_frames += 1
        else:
            self._hit_frames = 0
            return RuleDecision(False, False, 0.0, "未检测到违规目标")

        if self._hit_frames < self.consecutive_frames:
            return RuleDecision(False, False, best_conf, f"连续命中帧不足: {self._hit_frames}/{self.consecutive_frames}")

        # 达到连续命中条件后，active 持续为 True；triggered 仅用于控制截图/日志频率。
        if now - self._last_trigger_ts < self.cooldown_seconds:
            return RuleDecision(True, False, best_conf, "告警冷却中")

        self._last_trigger_ts = now
        return RuleDecision(True, True, best_conf, "触发违规告警")
