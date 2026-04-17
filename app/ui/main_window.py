from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.alert import AlertManager, AlertEvent
from app.core.detector import YoloDetector
from app.core.rules import ViolationRuleEngine
from app.core.sources import create_source


def bgr_to_qpixmap(frame: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


class DetectionWorker(QThread):
    frame_ready = pyqtSignal(object, float, int, str)
    alert_ready = pyqtSignal(object)
    error = pyqtSignal(str)
    finished_by_source = pyqtSignal(str)

    def __init__(
        self,
        source_type: str,
        source_path: str,
        camera_index: int,
        model_path: str,
        conf_threshold: float,
        device: str,
        consecutive_frames: int,
        cooldown_seconds: float,
        output_dir: str,
    ):
        super().__init__()
        self.source_type = source_type
        self.source_path = source_path
        self.camera_index = camera_index
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.device = device
        self.consecutive_frames = consecutive_frames
        self.cooldown_seconds = cooldown_seconds
        self.output_dir = output_dir
        self._running = True

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        source = None
        try:
            source = create_source(self.source_type, self.source_path, self.camera_index)
            source.open()

            detector = YoloDetector(self.model_path, device=self.device)
            rule_engine = ViolationRuleEngine(
                target_class="smoking",
                conf_threshold=self.conf_threshold,
                consecutive_frames=self.consecutive_frames,
                cooldown_seconds=self.cooldown_seconds,
            )
            alert_manager = AlertManager(output_root=self.output_dir)

            last_time = time.perf_counter()
            while self._running:
                packet = source.read()
                if packet is None:
                    break

                annotated, detections, _ = detector.predict(packet.frame, conf=self.conf_threshold)

                now = time.perf_counter()
                dt = max(now - last_time, 1e-6)
                fps = 1.0 / dt
                last_time = now

                decision = rule_engine.evaluate(detections)
                status = "违规持续中" if decision.active else "正常"
                if decision.triggered:
                    event = alert_manager.save_event(
                        frame=packet.frame,
                        annotated_frame=annotated,
                        source_type=packet.source_type,
                        source_id=packet.source_id,
                        confidence=decision.best_conf,
                    )
                    self.alert_ready.emit(event)
                    status = "违规告警"

                self.frame_ready.emit(annotated, fps, len(detections), status)

                if packet.source_type == "image":
                    break

            self.finished_by_source.emit("输入流结束")
        except Exception as e:
            self.error.emit(str(e))
        finally:
            if source is not None:
                source.release()


class MainWindow(QMainWindow):
    def __init__(self, config: dict):
        super().__init__()
        self.setWindowTitle("吸烟行为监控软件")
        self.resize(1200, 760)
        self.worker: DetectionWorker | None = None
        self.config = config
        self._build_ui()
        self._bind_defaults()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)
        self._apply_theme()

        title = QLabel("吸烟行为监控系统")
        title.setObjectName("titleLabel")
        subtitle = QLabel("支持图片 / 视频 / 摄像头输入，实时检测与违规告警截图")
        subtitle.setObjectName("subtitleLabel")
        root.addWidget(title)
        root.addWidget(subtitle)

        content_row = QHBoxLayout()
        content_row.setSpacing(12)
        root.addLayout(content_row, stretch=1)

        controls_box = QGroupBox("参数与输入控制")
        controls_wrap = QVBoxLayout(controls_box)
        controls_wrap.setSpacing(10)
        controls = QFormLayout()
        controls.setLabelAlignment(Qt.AlignRight)
        controls.setFormAlignment(Qt.AlignTop)
        controls.setHorizontalSpacing(10)
        controls.setVerticalSpacing(10)
        self.source_combo = QComboBox()
        self.source_combo.addItems(["摄像头", "视频", "图片"])
        self.source_combo.currentTextChanged.connect(self._on_source_changed)

        self.path_edit = QLineEdit()
        self.browse_btn = QPushButton("选择文件")
        self.browse_btn.clicked.connect(self._choose_file)

        self.camera_index = QSpinBox()
        self.camera_index.setRange(0, 10)

        self.model_path_edit = QLineEdit()
        self.model_btn = QPushButton("选择模型")
        self.model_btn.clicked.connect(self._choose_model)

        self.device_edit = QLineEdit("0")
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 0.99)
        self.conf_spin.setSingleStep(0.05)

        self.consecutive_spin = QSpinBox()
        self.consecutive_spin.setRange(1, 99)
        self.cooldown_spin = QDoubleSpinBox()
        self.cooldown_spin.setRange(0.0, 120.0)
        self.cooldown_spin.setSingleStep(1.0)

        self.output_edit = QLineEdit()
        self.output_btn = QPushButton("选择输出目录")
        self.output_btn.clicked.connect(self._choose_output_dir)
        self.open_output_btn = QPushButton("打开存储目录")
        self.open_output_btn.clicked.connect(self._open_output_dir)

        self.start_btn = QPushButton("开始检测")
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start_detection)
        self.stop_btn.clicked.connect(self.stop_detection)

        controls.addRow("输入类型", self.source_combo)

        file_row = QHBoxLayout()
        file_row.setSpacing(8)
        file_row.addWidget(self.path_edit, stretch=1)
        file_row.addWidget(self.browse_btn)
        controls.addRow("文件路径", file_row)

        controls.addRow("摄像头索引", self.camera_index)

        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        model_row.addWidget(self.model_path_edit, stretch=1)
        model_row.addWidget(self.model_btn)
        controls.addRow("模型路径", model_row)

        controls.addRow("推理设备", self.device_edit)
        controls.addRow("置信度阈值", self.conf_spin)
        controls.addRow("连续命中帧", self.consecutive_spin)
        controls.addRow("冷却时间(秒)", self.cooldown_spin)

        output_row = QHBoxLayout()
        output_row.setSpacing(8)
        output_row.addWidget(self.output_edit, stretch=1)
        output_row.addWidget(self.output_btn)
        controls.addRow("输出目录", output_row)
        controls.addRow("", self.open_output_btn)

        button_row = QHBoxLayout()
        button_row.addWidget(self.start_btn)
        button_row.addWidget(self.stop_btn)
        controls_wrap.addLayout(controls)
        controls_wrap.addLayout(button_row)
        controls_wrap.addStretch(1)

        controls_box.setMaximumWidth(420)
        controls_box.setMinimumWidth(420)
        content_row.addWidget(controls_box, stretch=0)

        right_col = QVBoxLayout()
        right_col.setSpacing(10)
        content_row.addLayout(right_col, stretch=1)

        view_box = QGroupBox("实时画面")
        view_layout = QVBoxLayout(view_box)
        self.video_label = QLabel("等待输入")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumHeight(520)
        self.video_label.setObjectName("videoPanel")
        view_layout.addWidget(self.video_label)
        right_col.addWidget(view_box, stretch=1)

        info_row = QHBoxLayout()
        info_row.setSpacing(10)
        self.status_label = self._create_info_card("运行状态", "空闲")
        self.metric_label = self._create_info_card("性能指标", "FPS: 0.00 | 检测数: 0")
        self.alert_label = self._create_info_card("告警状态", "无")
        info_row.addWidget(self.status_label)
        info_row.addWidget(self.metric_label)
        info_row.addWidget(self.alert_label)
        right_col.addLayout(info_row)

        log_box = QGroupBox("告警日志")
        log_layout = QVBoxLayout(log_box)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setPlaceholderText("触发违规后，这里会显示时间、置信度和截图路径")
        self.log_text.setMaximumHeight(140)
        log_layout.addWidget(self.log_text)
        right_col.addWidget(log_box)

    def _create_info_card(self, title: str, value: str) -> QLabel:
        label = QLabel(f"{title}\n{value}")
        label.setObjectName("infoCard")
        label.setAlignment(Qt.AlignCenter)
        return label

    def _apply_theme(self) -> None:
        self.setFont(QFont("Microsoft YaHei UI", 10))
        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #f4f6fb;
            }
            QLabel#titleLabel {
                font-size: 24px;
                font-weight: 700;
                color: #1f2a44;
                margin-bottom: 2px;
            }
            QLabel#subtitleLabel {
                color: #61708a;
                margin-bottom: 8px;
            }
            QGroupBox {
                font-weight: 600;
                color: #2f3b52;
                border: 1px solid #d8e0ee;
                border-radius: 10px;
                margin-top: 8px;
                padding-top: 14px;
                background-color: #ffffff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QPushButton {
                background-color: #3f7bfa;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                padding: 6px 12px;
                min-height: 28px;
            }
            QPushButton:hover {
                background-color: #3467cf;
            }
            QPushButton:disabled {
                background-color: #b2bfd8;
            }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                border: 1px solid #c6d2e8;
                border-radius: 6px;
                padding: 5px 8px;
                background-color: #ffffff;
                min-height: 26px;
            }
            QLabel#videoPanel {
                background-color: #101826;
                color: #d7dfef;
                border: 1px solid #23314f;
                border-radius: 8px;
            }
            QLabel#infoCard {
                background-color: #ffffff;
                border: 1px solid #d8e0ee;
                border-radius: 8px;
                color: #27344c;
                padding: 8px;
                min-height: 52px;
                font-weight: 600;
            }
            QTextEdit {
                border: 1px solid #d8e0ee;
                border-radius: 8px;
                background-color: #ffffff;
                padding: 6px;
            }
            """
        )

    def _bind_defaults(self) -> None:
        self.model_path_edit.setText(self.config.get("model_path", "runs/detect/train/weights/best.pt"))
        self.conf_spin.setValue(float(self.config.get("conf_threshold", 0.5)))
        self.device_edit.setText(str(self.config.get("device", "0")))
        self.camera_index.setValue(int(self.config.get("camera_index", 0)))
        self.output_edit.setText(self.config.get("output_dir", "outputs/events"))
        self.consecutive_spin.setValue(int(self.config.get("consecutive_frames", 3)))
        self.cooldown_spin.setValue(float(self.config.get("cooldown_seconds", 10.0)))
        self._on_source_changed(self.source_combo.currentText())

    def _on_source_changed(self, source_type: str) -> None:
        is_file = source_type in {"视频", "图片"}
        self.path_edit.setEnabled(is_file)
        self.browse_btn.setEnabled(is_file)
        self.camera_index.setEnabled(source_type == "摄像头")

    def _choose_file(self) -> None:
        source_type = self.source_combo.currentText()
        if source_type == "视频":
            path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Video (*.mp4 *.avi *.mov *.mkv)")
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image (*.jpg *.jpeg *.png *.bmp)")
        if path:
            self.path_edit.setText(path)

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择模型权重", "", "Model (*.pt)")
        if path:
            self.model_path_edit.setText(path)

    def _choose_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择告警输出目录")
        if path:
            self.output_edit.setText(path)

    def _open_output_dir(self) -> None:
        out_path = Path(self.output_edit.text().strip())
        if not out_path.exists():
            QMessageBox.warning(self, "目录不存在", f"存储目录不存在:\n{out_path}")
            return
        try:
            os.startfile(str(out_path))
        except Exception as e:
            QMessageBox.critical(self, "打开失败", f"无法打开目录:\n{e}")

    def _validate_inputs(self) -> str | None:
        model_path = Path(self.model_path_edit.text().strip())
        if not model_path.exists():
            return f"模型不存在: {model_path}"
        source_type = self.source_combo.currentText()
        if source_type in {"视频", "图片"}:
            file_path = Path(self.path_edit.text().strip())
            if not file_path.exists():
                return f"输入文件不存在: {file_path}"
        return None

    def start_detection(self) -> None:
        err = self._validate_inputs()
        if err:
            QMessageBox.warning(self, "参数错误", err)
            return

        self.worker = DetectionWorker(
            source_type=self.source_combo.currentText(),
            source_path=self.path_edit.text().strip(),
            camera_index=self.camera_index.value(),
            model_path=self.model_path_edit.text().strip(),
            conf_threshold=self.conf_spin.value(),
            device=self.device_edit.text().strip(),
            consecutive_frames=self.consecutive_spin.value(),
            cooldown_seconds=self.cooldown_spin.value(),
            output_dir=self.output_edit.text().strip(),
        )
        self.worker.frame_ready.connect(self.on_frame_ready)
        self.worker.alert_ready.connect(self.on_alert_ready)
        self.worker.error.connect(self.on_error)
        self.worker.finished_by_source.connect(self.on_finished)
        self.worker.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText("运行状态\n运行中")

    def stop_detection(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(1500)
            self.worker = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("运行状态\n已停止")

    def on_frame_ready(self, frame: np.ndarray, fps: float, det_count: int, status: str) -> None:
        pix = bgr_to_qpixmap(frame).scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_label.setPixmap(pix)
        self.metric_label.setText(f"性能指标\nFPS: {fps:.2f} | 检测数: {det_count}")
        self.alert_label.setText(f"告警状态\n{status}")

    def on_alert_ready(self, event: AlertEvent) -> None:
        QApplication.beep()
        self.alert_label.setText(f"告警状态\n违规({event.confidence:.2f})")
        self.log_text.append(
            f"[{event.timestamp}] {event.message} | conf={event.confidence:.2f} | "
            f"ann={event.annotated_image_path}"
        )

    def on_error(self, message: str) -> None:
        QMessageBox.critical(self, "运行错误", message)
        self.stop_detection()

    def on_finished(self, message: str) -> None:
        self.status_label.setText(f"运行状态\n{message}")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
