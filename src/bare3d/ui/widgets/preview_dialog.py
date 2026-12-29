"""单帧 3D 与深度图即时预览对话框（基于 PySide6-Fluent-Widgets-Liber）。"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ComboBox,
    DoubleSpinBox,
    FluentIcon,
    IndeterminateProgressBar,
    MessageBoxBase,
    PushButton,
    SubtitleLabel,
)

from bare3d.core.depth_worker import DepthEstimator
from bare3d.core.ffmpeg_service import FFmpegService
from bare3d.core.stereo_worker import StereoViewGenerator


def _bgr_to_qpixmap(img_bgr: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class SingleFramePreviewWorker(QThread):
    """后台抽取单帧并生成红蓝 3D、并排 3D 与彩色深度图预览（支持复用已加载模型与安全取消）。"""

    preview_ready = Signal(dict, str)  # {"anaglyph": np.ndarray, "sbs": np.ndarray, "depth": np.ndarray}, meta
    preview_failed = Signal(str)

    def __init__(
        self,
        ffmpeg_path: str,
        input_video: str,
        timestamp_sec: float,
        models_dir: str,
        model_type: str,
        depth_accel: str,
        stereo_accel: str,
        stereo_engine: str,
        shift_strength: float,
        convergence: float,
        edge_dilation: int,
        occlusion_heal: bool,
        sbs_mode: str = "full",
        cached_estimator: Optional[DepthEstimator] = None,
        cached_stereo: Optional[StereoViewGenerator] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.ffmpeg_path = ffmpeg_path
        self.input_video = input_video
        self.timestamp_sec = timestamp_sec
        self.models_dir = models_dir
        self.model_type = model_type
        self.depth_accel = depth_accel
        self.stereo_accel = stereo_accel
        self.stereo_engine = stereo_engine
        self.shift_strength = shift_strength
        self.convergence = convergence
        self.edge_dilation = edge_dilation
        self.occlusion_heal = occlusion_heal
        self.sbs_mode = sbs_mode
        self._cached_estimator = cached_estimator
        self._cached_stereo = cached_stereo
        self.result_estimator: Optional[DepthEstimator] = cached_estimator
        self.result_stereo: Optional[StereoViewGenerator] = cached_stereo
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        estimator: Optional[DepthEstimator] = self._cached_estimator
        stereo: Optional[StereoViewGenerator] = self._cached_stereo
        created_estimator = False
        created_stereo = False
        try:
            import cv2

            t0 = time.monotonic()
            svc = FFmpegService(self.ffmpeg_path)
            frame = svc.extract_single_frame(self.input_video, self.timestamp_sec)
            if self._cancelled:
                return
            if frame is None:
                self.preview_failed.emit("抽帧失败，请检查视频路径或时间戳是否超出视频时长")
                return

            reused_model = estimator is not None
            if estimator is None:
                estimator = DepthEstimator(self.models_dir, self.model_type, self.depth_accel)
                if not estimator.load_model():
                    if not self._cancelled:
                        self.preview_failed.emit(f"深度模型加载失败: {self.model_type}")
                    return
                created_estimator = True
                self.result_estimator = estimator

            if self._cancelled:
                return

            depth_raw = estimator.infer_frame(frame)
            if self._cancelled:
                return

            lo = float(np.percentile(depth_raw, 1.0))
            hi = float(np.percentile(depth_raw, 99.0))
            if hi - lo > 1e-6:
                depth_norm = np.clip((depth_raw - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
            else:
                depth_norm = np.zeros_like(depth_raw, dtype=np.float32)

            if stereo is None:
                use_depth_cuda = estimator.device is not None and estimator.device.type == "cuda"
                eff_stereo_accel = "cuda" if use_depth_cuda else self.stereo_accel
                stereo = StereoViewGenerator(
                    shift_strength=self.shift_strength,
                    hardware_accel=eff_stereo_accel,
                    use_parallel=False,
                    num_workers=1,
                    convergence=self.convergence,
                    edge_dilation=self.edge_dilation,
                    occlusion_heal=self.occlusion_heal,
                    stereo_engine=self.stereo_engine,
                    models_dir=self.models_dir,
                )
                stereo.prepare()
                created_stereo = True
                self.result_stereo = stereo

            if self._cancelled:
                return

            left_bgr, right_bgr = stereo.synthesize(frame, depth_norm)
            if self._cancelled:
                return

            # 1. 红蓝 3D（左眼红通道 + 右眼绿蓝通道）
            anaglyph = np.empty_like(left_bgr)
            anaglyph[:, :, 2] = left_bgr[:, :, 2]
            anaglyph[:, :, 1] = right_bgr[:, :, 1]
            anaglyph[:, :, 0] = right_bgr[:, :, 0]

            # 2. 并排 3D（支持 Full / Half）
            h, w = left_bgr.shape[:2]
            if self.sbs_mode == "half":
                hw = max(2, (w // 2) - ((w // 2) % 2))
                l_sbs = cv2.resize(left_bgr, (hw, h), interpolation=cv2.INTER_AREA)
                r_sbs = cv2.resize(right_bgr, (hw, h), interpolation=cv2.INTER_AREA)
                sbs = np.hstack((l_sbs, r_sbs))
            else:
                sbs = np.hstack((left_bgr, right_bgr))

            # 3. 彩色深度图（Turbo 色图：暖色近景、冷色远景）
            depth_u8 = np.clip(depth_norm * 255.0, 0, 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)

            elapsed = time.monotonic() - t0
            cache_tag = " · 已复用缓存模型" if reused_model else ""
            meta = (
                f"时间点 {self.timestamp_sec:.1f}s · 原图 {w}×{h} · "
                f"视差 {self.shift_strength:.3f} · 会聚面 {self.convergence:.2f} · 耗时 {elapsed:.2f}s{cache_tag}"
            )
            if not self._cancelled:
                self.preview_ready.emit({"anaglyph": anaglyph, "sbs": sbs, "depth": depth_color}, meta)
        except Exception as exc:
            if not self._cancelled:
                self.preview_failed.emit(f"预览生成异常: {exc}")
        finally:
            if self._cancelled:
                if created_stereo and stereo is not None:
                    stereo.release()
                    self.result_stereo = None
                if created_estimator and estimator is not None:
                    estimator.release()
                    self.result_estimator = None


class StereoPreviewDialog(MessageBoxBase):
    """原生 Fluent 单帧 3D / 深度图预览弹窗（弹窗生命周期内复用模型并在关闭时释放显存）。"""

    def __init__(self, preview_kwargs: dict, duration_sec: float = 0.0, parent=None) -> None:
        super().__init__(parent)
        self._kwargs = dict(preview_kwargs)
        self._duration = max(0.0, float(duration_sec))
        self._images: Dict[str, np.ndarray] = {}
        self._worker: Optional[SingleFramePreviewWorker] = None
        self._cached_estimator: Optional[DepthEstimator] = None
        self._cached_stereo: Optional[StereoViewGenerator] = None
        self._cleaned_up = False

        self.titleLabel = SubtitleLabel("单帧 3D / 深度图即时预览", self)
        self.viewLayout.addWidget(self.titleLabel)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(BodyLabel("预览模式:", self))
        self.mode_combo = ComboBox(self)
        self.mode_combo.addItem("红蓝 3D (Anaglyph · 直观查看视差)", userData="anaglyph")
        self.mode_combo.addItem("并排 3D (Side-by-Side · 实际输出效果)", userData="sbs")
        self.mode_combo.addItem("AI 深度图 (暖色近 / 冷色远)", userData="depth")
        self.mode_combo.currentIndexChanged.connect(self._render_current_mode)
        ctrl_row.addWidget(self.mode_combo)

        ctrl_row.addSpacing(12)
        ctrl_row.addWidget(BodyLabel("抽帧时间:", self))
        self.time_spin = DoubleSpinBox(self)
        self.time_spin.setDecimals(1)
        self.time_spin.setSingleStep(1.0)
        self.time_spin.setRange(0.0, max(1.0, self._duration))
        self.time_spin.setValue(min(self._duration * 0.2, max(0.0, self._duration - 0.5)) if self._duration > 1.0 else 0.0)
        self.time_spin.setSuffix(" s")
        ctrl_row.addWidget(self.time_spin)

        self.resample_btn = PushButton(FluentIcon.SYNC, "重新抽帧", self)
        self.resample_btn.clicked.connect(self._start_preview)
        ctrl_row.addWidget(self.resample_btn)
        ctrl_row.addStretch()
        self.viewLayout.addLayout(ctrl_row)

        self.loading_bar = IndeterminateProgressBar(self)
        self.viewLayout.addWidget(self.loading_bar)

        self.image_label = QLabel("正在加载模型并生成单帧预览...", self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(760, 420)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setStyleSheet("background-color: #161616; color: #cccccc; border-radius: 8px;")
        self.viewLayout.addWidget(self.image_label)

        self.meta_label = CaptionLabel("提示：调大视差强度增强立体感，调高会聚面可让前景更偏向出屏", self)
        self.viewLayout.addWidget(self.meta_label)

        self.yesButton.setText("关闭预览")
        self.cancelButton.hide()
        self.widget.setMinimumWidth(840)

        self._start_preview()

    def _start_preview(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.resample_btn.setEnabled(False)
        self.loading_bar.setVisible(True)
        self.loading_bar.start()
        self.image_label.setPixmap(QPixmap())
        if self._cached_estimator is not None:
            self.image_label.setText("正在抽帧并复用模型快速生成预览...")
        else:
            self.image_label.setText("正在抽帧并执行 AI 深度估计与立体合成...")

        kw = dict(self._kwargs)
        kw["timestamp_sec"] = self.time_spin.value()
        self._worker = SingleFramePreviewWorker(
            cached_estimator=self._cached_estimator,
            cached_stereo=self._cached_stereo,
            parent=self,
            **kw,
        )
        self._worker.preview_ready.connect(self._on_ready)
        self._worker.preview_failed.connect(self._on_failed)
        self._worker.start()

    def _on_ready(self, images: dict, meta: str) -> None:
        if self._cleaned_up:
            return
        if self._worker is not None:
            self._cached_estimator = self._worker.result_estimator
            self._cached_stereo = self._worker.result_stereo
        self._images = images
        self.loading_bar.stop()
        self.loading_bar.setVisible(False)
        self.resample_btn.setEnabled(True)
        self.meta_label.setText(meta)
        self._render_current_mode()

    def _on_failed(self, msg: str) -> None:
        if self._cleaned_up:
            return
        if self._worker is not None:
            self._cached_estimator = self._worker.result_estimator
            self._cached_stereo = self._worker.result_stereo
        self.loading_bar.stop()
        self.loading_bar.setVisible(False)
        self.resample_btn.setEnabled(True)
        self.image_label.setText(msg)
        self.meta_label.setText("预览失败")

    def _render_current_mode(self) -> None:
        key = self.mode_combo.currentData() or "anaglyph"
        img = self._images.get(key)
        if img is None:
            return
        pix = _bgr_to_qpixmap(img)
        scaled = pix.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled)

    def _cleanup_resources(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True

        worker = self._worker
        if worker is not None:
            worker.cancel()
            try:
                worker.preview_ready.disconnect(self._on_ready)
            except (TypeError, RuntimeError):
                pass
            try:
                worker.preview_failed.disconnect(self._on_failed)
            except (TypeError, RuntimeError):
                pass
            if worker.isRunning():
                worker.wait(2500)
            if worker.result_stereo is not None and worker.result_stereo is not self._cached_stereo:
                self._cached_stereo = worker.result_stereo
            if worker.result_estimator is not None and worker.result_estimator is not self._cached_estimator:
                self._cached_estimator = worker.result_estimator

        if self._cached_stereo is not None:
            self._cached_stereo.release()
            self._cached_stereo = None
        if self._cached_estimator is not None:
            self._cached_estimator.release()
            self._cached_estimator = None

    def done(self, r: int) -> None:
        self._cleanup_resources()
        super().done(r)

    def closeEvent(self, e) -> None:
        self._cleanup_resources()
        super().closeEvent(e)
