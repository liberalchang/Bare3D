"""深度图版（AI 深度估计 + 立体视图生成）裸眼 3D 转换工作台。"""

from __future__ import annotations

import os
from typing import Dict, Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBox,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    ScrollArea,
    Slider,
    SpinBox,
    StrongBodyLabel,
    SubtitleLabel,
    SwitchButton,
    TitleLabel,
)

from bare3d.config import ConfigManager
from bare3d.core import (
    DepthPipelineConfig,
    DepthPipelineWorker,
    FFmpegService,
    scan_local_models,
)
from bare3d.core.depth_worker import NO_MODEL_PLACEHOLDER

DEVICE_PRESETS = [
    ("手机 / 平板 (0.020 - 0.050)", 0.020, 0.050),
    ("显示器 / 电视 (0.050 - 0.080)", 0.050, 0.080),
    ("影院 / VR 头显 (0.080 - 0.120)", 0.080, 0.120),
]


class DepthView(ScrollArea):
    """深度图版工作台：分帧 -> AI 深度图 -> 左右眼视角 -> 合成视频 -> 可选自动合并。"""

    log_emitted = Signal(str)
    stereo_videos_ready = Signal(str, str)  # left_video, right_video

    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("depthView")
        self.config_manager = config_manager
        self.worker: Optional[DepthPipelineWorker] = None
        self.min_strength = 0.020
        self.max_strength = 0.050

        self._init_ui()
        self.refresh_models()
        self.enableTransparentBackground()

    def _init_ui(self) -> None:
        container = QWidget(self)
        container.setObjectName("depthContainer")
        self.setWidget(container)
        self.setWidgetResizable(True)

        root = QVBoxLayout(container)
        root.setContentsMargins(32, 24, 32, 28)
        root.setSpacing(16)

        root.addWidget(TitleLabel("深度图版 · AI 裸眼 3D 生成", container))
        root.addWidget(
            CaptionLabel(
                "通过深度学习模型逐帧预测景深并生成真实左右眼视差，支持一键自动合并为并排裸眼 3D 视频。",
                container,
            )
        )

        # 卡片 1：输入视频与模型设置
        input_card = CardWidget(container)
        input_layout = QVBoxLayout(input_card)
        input_layout.setContentsMargins(20, 16, 20, 16)
        input_layout.setSpacing(12)
        input_layout.addWidget(SubtitleLabel("视频与深度模型", input_card))

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)

        # 输入视频
        grid.addWidget(BodyLabel("输入视频:", input_card), 0, 0)
        video_row = QHBoxLayout()
        self.video_path_edit = LineEdit(input_card)
        self.video_path_edit.setReadOnly(True)
        self.video_path_edit.setPlaceholderText("请选择待转换的 2D 视频文件")
        self.browse_video_btn = PushButton(FluentIcon.VIDEO, "选择视频", input_card)
        self.browse_video_btn.clicked.connect(self._select_video)
        video_row.addWidget(self.video_path_edit, 1)
        video_row.addWidget(self.browse_video_btn)
        grid.addLayout(video_row, 0, 1)

        # 帧率
        grid.addWidget(BodyLabel("采样帧率 (FPS):", input_card), 1, 0)
        fps_row = QHBoxLayout()
        self.fps_spin = SpinBox(input_card)
        self.fps_spin.setRange(1, 120)
        self.fps_spin.setValue(30)
        self.fps_spin.setSuffix(" fps")
        self.video_meta_label = CaptionLabel("选择视频后将自动探测原始帧率", input_card)
        fps_row.addWidget(self.fps_spin)
        fps_row.addSpacing(8)
        fps_row.addWidget(self.video_meta_label)
        fps_row.addStretch()
        grid.addLayout(fps_row, 1, 1)

        # 深度模型
        grid.addWidget(BodyLabel("深度估计模型:", input_card), 2, 0)
        model_row = QHBoxLayout()
        self.model_combo = ComboBox(input_card)
        self.model_combo.setMinimumWidth(260)
        self.refresh_model_btn = PushButton(FluentIcon.SYNC, "刷新模型", input_card)
        self.open_models_btn = PushButton(FluentIcon.FOLDER, "打开模型目录", input_card)
        self.refresh_model_btn.clicked.connect(self.refresh_models)
        self.open_models_btn.clicked.connect(self._open_models_dir)
        model_row.addWidget(self.model_combo)
        model_row.addWidget(self.refresh_model_btn)
        model_row.addWidget(self.open_models_btn)
        model_row.addStretch()
        grid.addLayout(model_row, 2, 1)

        input_layout.addLayout(grid)
        root.addWidget(input_card)

        # 卡片 2：视差强度与输出选项
        stereo_card = CardWidget(container)
        stereo_layout = QVBoxLayout(stereo_card)
        stereo_layout.setContentsMargins(20, 16, 20, 16)
        stereo_layout.setSpacing(12)
        stereo_layout.addWidget(SubtitleLabel("立体视差与输出选项", stereo_card))

        sgrid = QGridLayout()
        sgrid.setHorizontalSpacing(16)
        sgrid.setVerticalSpacing(12)

        # 观看设备预设
        sgrid.addWidget(BodyLabel("目标观看设备:", stereo_card), 0, 0)
        self.device_combo = ComboBox(stereo_card)
        self.device_combo.setMinimumWidth(260)
        for label, _, _ in DEVICE_PRESETS:
            self.device_combo.addItem(label)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        sgrid.addWidget(self.device_combo, 0, 1, alignment=Qt.AlignLeft)

        # 视差强度滑块
        sgrid.addWidget(BodyLabel("视差强度调节:", stereo_card), 1, 0)
        slider_row = QHBoxLayout()
        self.strength_slider = Slider(Qt.Horizontal, stereo_card)
        self.strength_slider.setRange(0, 100)
        self.strength_slider.setValue(50)
        self.strength_slider.valueChanged.connect(self._update_strength_label)
        self.strength_value_label = StrongBodyLabel("0.035", stereo_card)
        self.strength_value_label.setMinimumWidth(56)
        slider_row.addWidget(self.strength_slider, 1)
        slider_row.addWidget(self.strength_value_label)
        sgrid.addLayout(slider_row, 1, 1)

        # 自动合并并排 3D
        sgrid.addWidget(BodyLabel("完成后自动合并 3D:", stereo_card), 2, 0)
        merge_row = QHBoxLayout()
        self.auto_merge_switch = SwitchButton(stereo_card)
        self.auto_merge_switch.setChecked(True)
        self.auto_merge_switch.setOnText("自动合并")
        self.auto_merge_switch.setOffText("仅输出左右眼")
        self.black_line_switch = SwitchButton(stereo_card)
        self.black_line_switch.setOnText("添加黑线")
        self.black_line_switch.setOffText("无分隔线")
        self.line_width_spin = SpinBox(stereo_card)
        self.line_width_spin.setRange(1, 100)
        self.line_width_spin.setValue(20)
        self.line_width_spin.setSuffix(" px")
        self.line_width_spin.setEnabled(False)
        self.black_line_switch.checkedChanged.connect(self.line_width_spin.setEnabled)
        merge_row.addWidget(self.auto_merge_switch)
        merge_row.addSpacing(12)
        merge_row.addWidget(self.black_line_switch)
        merge_row.addWidget(self.line_width_spin)
        merge_row.addStretch()
        sgrid.addLayout(merge_row, 2, 1)

        # 自动清理中间帧
        sgrid.addWidget(BodyLabel("完成后清理中间帧:", stereo_card), 3, 0)
        self.clean_temp_switch = SwitchButton(stereo_card)
        self.clean_temp_switch.setChecked(False)
        self.clean_temp_switch.setOnText("自动清理")
        self.clean_temp_switch.setOffText("保留中间目录")
        sgrid.addWidget(self.clean_temp_switch, 3, 1, alignment=Qt.AlignLeft)

        stereo_layout.addLayout(sgrid)
        root.addWidget(stereo_card)

        # 卡片 3：流水线进度与控制
        prog_card = CardWidget(container)
        prog_layout = QVBoxLayout(prog_card)
        prog_layout.setContentsMargins(20, 16, 20, 16)
        prog_layout.setSpacing(10)

        stage_row = QHBoxLayout()
        self.stage_label = StrongBodyLabel("准备就绪", prog_card)
        self.stage_pct_label = CaptionLabel("当前阶段 0%", prog_card)
        stage_row.addWidget(self.stage_label)
        stage_row.addStretch()
        stage_row.addWidget(self.stage_pct_label)
        prog_layout.addLayout(stage_row)

        self.stage_bar = ProgressBar(prog_card)
        self.stage_bar.setRange(0, 100)
        prog_layout.addWidget(self.stage_bar)

        overall_row = QHBoxLayout()
        overall_row.addWidget(CaptionLabel("总流水线进度", prog_card))
        overall_row.addStretch()
        self.overall_pct_label = CaptionLabel("0%", prog_card)
        overall_row.addWidget(self.overall_pct_label)
        prog_layout.addLayout(overall_row)

        self.overall_bar = ProgressBar(prog_card)
        self.overall_bar.setRange(0, 100)
        prog_layout.addWidget(self.overall_bar)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.cancel_btn = PushButton(FluentIcon.CANCEL, "取消任务", prog_card)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_task)
        self.start_btn = PrimaryPushButton(FluentIcon.PLAY, "开始 AI 3D 转换", prog_card)
        self.start_btn.clicked.connect(self._start_task)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.start_btn)
        prog_layout.addLayout(btn_row)

        root.addWidget(prog_card)
        root.addStretch()

        self._on_device_changed(0)

    def _current_shift_strength(self) -> float:
        ratio = self.strength_slider.value() / 100.0
        return round(self.min_strength + ratio * (self.max_strength - self.min_strength), 3)

    def _on_device_changed(self, index: int) -> None:
        if 0 <= index < len(DEVICE_PRESETS):
            _, self.min_strength, self.max_strength = DEVICE_PRESETS[index]
        self._update_strength_label()

    def _update_strength_label(self) -> None:
        self.strength_value_label.setText(f"{self._current_shift_strength():.3f}")

    def refresh_models(self) -> None:
        models_dir = self.config_manager.config.models_dir
        models = scan_local_models(models_dir)
        self.model_combo.clear()
        if models:
            for m in models:
                self.model_combo.addItem(m)
            self.log_emitted.emit(f"[深度图版] 在 {models_dir} 发现 {len(models)} 个模型: {', '.join(models)}")
        else:
            self.model_combo.addItem(NO_MODEL_PLACEHOLDER)

    def _open_models_dir(self) -> None:
        models_dir = self.config_manager.config.models_dir
        os.makedirs(models_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(models_dir))

    def _select_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择输入视频", "", "视频文件 (*.mp4 *.avi *.mkv *.mov *.wmv);;所有文件 (*)"
        )
        if not path:
            return
        self.video_path_edit.setText(path)
        self.log_emitted.emit(f"[深度图版] 已选择视频: {path}")

        ffmpeg_path = self.config_manager.config.ffmpeg_path
        if ffmpeg_path and os.path.exists(ffmpeg_path):
            svc = FFmpegService(ffmpeg_path, self.config_manager.config.ffprobe_path)
            info = svc.probe_video(path)
            if info:
                detected_fps = max(1, min(120, int(round(info.fps))))
                self.fps_spin.setValue(detected_fps)
                self.video_meta_label.setText(
                    f"已探测: {info.width}×{info.height} · {info.fps:.2f} fps · {info.duration:.1f}s"
                )
                return
        self.video_meta_label.setText("未探测到视频元信息，可手动设置帧率")

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def stop_if_running(self) -> None:
        if self.is_running() and self.worker is not None:
            self.worker.stop()
            self.worker.wait()

    def _start_task(self) -> None:
        cfg = self.config_manager.config
        if not cfg.ffmpeg_path or not os.path.exists(cfg.ffmpeg_path):
            InfoBar.warning("未配置 FFmpeg", "请先前往「系统设置」配置 ffmpeg.exe 路径", parent=self, position=InfoBarPosition.TOP)
            return

        input_video = self.video_path_edit.text().strip()
        if not input_video or not os.path.exists(input_video):
            InfoBar.warning("未选择视频", "请先选择有效的输入视频文件", parent=self, position=InfoBarPosition.TOP)
            return

        model_type = self.model_combo.currentText()
        if not model_type or model_type == NO_MODEL_PLACEHOLDER:
            InfoBar.warning("缺少深度模型", "请先将 MiDaS 或 Depth-Anything 权重文件 (.pt/.pth) 放入模型目录", parent=self, position=InfoBarPosition.TOP)
            return

        pipeline_cfg = DepthPipelineConfig(
            ffmpeg_path=cfg.ffmpeg_path,
            input_video=input_video,
            fps=self.fps_spin.value(),
            models_dir=cfg.models_dir,
            model_type=model_type,
            shift_strength=self._current_shift_strength(),
            ffmpeg_accel=cfg.ffmpeg_hw_accel,
            depth_accel=cfg.depth_hw_accel,
            stereo_accel=cfg.stereo_hw_accel,
            stereo_parallel=cfg.stereo_parallel,
            stereo_workers=cfg.stereo_workers,
            auto_merge=self.auto_merge_switch.isChecked(),
            black_line=self.black_line_switch.isChecked(),
            black_line_width=self.line_width_spin.value(),
            clean_intermediate_after=self.clean_temp_switch.isChecked(),
        )

        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.stage_bar.setValue(0)
        self.overall_bar.setValue(0)

        self.worker = DepthPipelineWorker(pipeline_cfg, self)
        self.worker.stage_changed.connect(self.stage_label.setText)
        self.worker.stage_progress.connect(self._on_stage_progress)
        self.worker.overall_progress.connect(self._on_overall_progress)
        self.worker.log_message.connect(self.log_emitted.emit)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.start()

    def _cancel_task(self) -> None:
        if not self.is_running():
            return
        box = MessageBox("确认取消", "确定要中止当前深度图 3D 转换流程吗？", self.window())
        if box.exec():
            self.stage_label.setText("正在中止流水线...")
            self.stop_if_running()

    def _on_stage_progress(self, pct: int) -> None:
        self.stage_bar.setValue(pct)
        self.stage_pct_label.setText(f"当前阶段 {pct}%")

    def _on_overall_progress(self, pct: int) -> None:
        self.overall_bar.setValue(pct)
        self.overall_pct_label.setText(f"{pct}%")

    def _on_finished(self, ok: bool, message: str, outputs: Dict[str, str]) -> None:
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.stage_label.setText(message)
        if ok:
            self.overall_bar.setValue(100)
            if "left_video" in outputs and "right_video" in outputs:
                self.stereo_videos_ready.emit(outputs["left_video"], outputs["right_video"])
            detail = outputs.get("merged_video") or outputs.get("left_video", "")
            InfoBar.success("转换完成", f"{message}\n{detail}", parent=self, duration=5000, position=InfoBarPosition.TOP)
        else:
            InfoBar.error("转换未完成", message, parent=self, duration=5000, position=InfoBarPosition.TOP)
