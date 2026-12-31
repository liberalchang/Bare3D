"""深度图版（AI 深度估计 + 时序稳定 + GPU/神经立体合成）裸眼 3D 转换工作台。"""

from __future__ import annotations

import os
from typing import Dict, Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget
from fluentkit import (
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
    TransparentPushButton,
)

from bare3d.config import ConfigManager, get_model_search_dirs, resolve_writable_models_dir
from bare3d.core import (
    STEREO_ENGINE_GPU_GRID,
    STEREO_ENGINE_NEURAL_MLBW,
    STEREO_ENGINE_OPENCV_CPU,
    DepthPipelineConfig,
    DepthPipelineWorker,
    FFmpegService,
    describe_model,
    detect_model_family,
    scan_local_models,
    scan_stereo_models,
)
from bare3d.core.depth_worker import NO_MODEL_PLACEHOLDER
from bare3d.ui.dialog_utils import native_dialog_parent
from bare3d.ui.widgets import StereoPreviewDialog

DEVICE_PRESETS = [
    ("手机 / 平板 (0.020 - 0.050)", 0.020, 0.050),
    ("显示器 / 电视 (0.050 - 0.080)", 0.050, 0.080),
    ("影院 / VR 头显 (0.080 - 0.120)", 0.080, 0.120),
]

QUALITY_PRESETS = [
    {
        "id": "fast",
        "label": "极速档 · 快速预览（GPU 重映射，低时序平滑）",
        "desc": "速度优先：启用 PyTorch GPU 重映射与 EMA 防闪烁，适合长视频快速预览与初筛。",
        "stereo_engine": STEREO_ENGINE_GPU_GRID,
        "ema_normalize": True,
        "temporal_smooth": 0.15,
        "edge_dilation": 1,
        "occlusion_heal": False,
    },
    {
        "id": "balanced",
        "label": "均衡推荐 · 日常主力（GPU 重映射 + 边缘膨胀 + 遮挡修复）",
        "desc": "推荐配置：6–8 GB 显存最佳平衡，兼顾流畅速度、帧间抗闪烁与前景边缘洁净度。",
        "stereo_engine": STEREO_ENGINE_GPU_GRID,
        "ema_normalize": True,
        "temporal_smooth": 0.35,
        "edge_dilation": 2,
        "occlusion_heal": True,
    },
    {
        "id": "high_quality",
        "label": "高质量 · 强时序稳定 + 边缘与遮挡修复",
        "desc": "画质优先：启用更强时序平滑与前景边缘修复；若已下载 iw3 MLBW 立体模型（models/stereo/）则优先神经立体合成，否则自动使用 PyTorch GPU 高质量重映射。",
        "stereo_engine": STEREO_ENGINE_NEURAL_MLBW,
        "ema_normalize": True,
        "temporal_smooth": 0.45,
        "edge_dilation": 3,
        "occlusion_heal": True,
    },
]

STEREO_ENGINE_OPTIONS = [
    ("PyTorch GPU 高质量重映射（推荐）", STEREO_ENGINE_GPU_GRID),
    ("神经立体合成（iw3 MLBW · models/stereo）", STEREO_ENGINE_NEURAL_MLBW),
    ("OpenCV CPU 兼容重映射", STEREO_ENGINE_OPENCV_CPU),
]

STEREO_ENGINE_DESCRIPTIONS = {
    STEREO_ENGINE_GPU_GRID: "根据深度图做 GPU 几何像素偏移（含会聚面、边缘膨胀与遮挡柔化），无需额外模型，速度快、显存低，日常主力推荐。",
    STEREO_ENGINE_NEURAL_MLBW: "神经立体合成：在「下载模型」中选择 iw3 MLBW 权重（约 1 MB，自动保存至 models/stereo/）即可启用；也可手动放置兼容 TorchScript 模型，未放置时自动回退 GPU 高质量重映射。",
    STEREO_ENGINE_OPENCV_CPU: "纯 CPU 双边滤波 + remap 兼容兜底，适合无 GPU 或排查兼容性问题时使用，处理速度较慢。",
}

SBS_MODE_OPTIONS = [
    ("Full-SBS 全宽并排（清晰度最高）", "full"),
    ("Half-SBS 半宽并排（兼容 3D 电视/4K 省码率）", "half"),
]

FAMILY_BADGE = {
    "video_depth_anything": "VDA 时序",
    "depth_anything_v2": "DA-V2",
    "midas": "MiDaS",
    "torchscript": "TorchScript",
}


class DepthView(ScrollArea):
    """深度图版工作台：三线程异步零落盘流式管道 · 单帧预览 · Full/Half-SBS 与参数持久化。"""

    log_emitted = Signal(str)
    stereo_videos_ready = Signal(str, str)  # left_video, right_video

    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("depthView")
        self.config_manager = config_manager
        self.worker: Optional[DepthPipelineWorker] = None
        self.min_strength = 0.020
        self.max_strength = 0.050
        self._model_names: list[str] = []
        self._applying_preset = False
        self._video_duration: float = 0.0
        self._last_output_dir: str = ""

        self._init_ui()
        self.refresh_models()
        self._load_saved_preferences()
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
                "三线程异步零落盘流式直出：AI 深度估计 → 跨帧 EMA 防闪烁与时序稳定 → PyTorch GPU / 神经立体合成 → 硬件编码并保留原音轨。",
                container,
            )
        )

        # ==================== 卡片 1：输入视频、质量档位与深度模型 ====================
        input_card = CardWidget(container)
        input_layout = QVBoxLayout(input_card)
        input_layout.setContentsMargins(20, 16, 20, 16)
        input_layout.setSpacing(12)
        input_layout.addWidget(SubtitleLabel("视频、质量档位与深度引擎", input_card))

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

        # 输出目录
        grid.addWidget(BodyLabel("输出目录:", input_card), 1, 0)
        out_row = QHBoxLayout()
        self.output_dir_edit = LineEdit(input_card)
        self.output_dir_edit.setPlaceholderText("留空则默认保存到输入视频所在目录")
        self.browse_out_btn = PushButton(FluentIcon.FOLDER, "选择目录", input_card)
        self.browse_out_btn.clicked.connect(self._select_output_dir)
        out_row.addWidget(self.output_dir_edit, 1)
        out_row.addWidget(self.browse_out_btn)
        grid.addLayout(out_row, 1, 1)

        # 采样帧率
        grid.addWidget(BodyLabel("采样帧率 (FPS):", input_card), 2, 0)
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
        grid.addLayout(fps_row, 2, 1)

        # 质量档位预设
        grid.addWidget(BodyLabel("管线质量档位:", input_card), 3, 0)
        preset_col = QVBoxLayout()
        preset_col.setSpacing(4)
        self.preset_combo = ComboBox(input_card)
        self.preset_combo.setMinimumWidth(380)
        for p in QUALITY_PRESETS:
            self.preset_combo.addItem(p["label"])
        self.preset_combo.currentIndexChanged.connect(self._apply_quality_preset)
        self.preset_desc_label = CaptionLabel("", input_card)
        self.preset_desc_label.setWordWrap(True)
        preset_col.addWidget(self.preset_combo, alignment=Qt.AlignLeft)
        preset_col.addWidget(self.preset_desc_label)
        grid.addLayout(preset_col, 3, 1)

        # 深度模型
        grid.addWidget(BodyLabel("深度估计模型:", input_card), 4, 0)
        model_col = QVBoxLayout()
        model_col.setSpacing(4)
        model_row = QHBoxLayout()
        self.model_combo = ComboBox(input_card)
        self.model_combo.setMinimumWidth(280)
        self.model_combo.currentIndexChanged.connect(self._update_model_desc)
        self.download_model_btn = PushButton(FluentIcon.DOWNLOAD, "下载模型", input_card)
        self.refresh_model_btn = PushButton(FluentIcon.SYNC, "刷新模型", input_card)
        self.open_models_btn = PushButton(FluentIcon.FOLDER, "打开模型目录", input_card)
        self.download_model_btn.clicked.connect(self._open_model_downloader)
        self.refresh_model_btn.clicked.connect(self.refresh_models)
        self.open_models_btn.clicked.connect(self._open_models_dir)
        model_row.addWidget(self.model_combo)
        model_row.addWidget(self.download_model_btn)
        model_row.addWidget(self.refresh_model_btn)
        model_row.addWidget(self.open_models_btn)
        model_row.addStretch()
        self.model_desc_label = CaptionLabel("", input_card)
        self.model_desc_label.setWordWrap(True)
        model_col.addLayout(model_row)
        model_col.addWidget(self.model_desc_label)
        grid.addLayout(model_col, 4, 1)

        input_layout.addLayout(grid)
        root.addWidget(input_card)

        # ==================== 卡片 2：立体视差、会聚面与输出选项 ====================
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

        # 会聚面（出屏/入屏平衡）
        sgrid.addWidget(BodyLabel("会聚面 (出屏平衡):", stereo_card), 2, 0)
        conv_row = QHBoxLayout()
        self.convergence_slider = Slider(Qt.Horizontal, stereo_card)
        self.convergence_slider.setRange(0, 100)
        self.convergence_slider.setValue(50)
        self.convergence_slider.valueChanged.connect(self._update_convergence_label)
        self.convergence_value_label = StrongBodyLabel("0.50 (均衡)", stereo_card)
        self.convergence_value_label.setMinimumWidth(96)
        conv_row.addWidget(self.convergence_slider, 1)
        conv_row.addWidget(self.convergence_value_label)
        sgrid.addLayout(conv_row, 2, 1)

        # 输出格式（Full-SBS / Half-SBS + 自动合并 + 分隔线）
        sgrid.addWidget(BodyLabel("输出格式:", stereo_card), 3, 0)
        merge_row = QHBoxLayout()
        self.auto_merge_switch = SwitchButton(stereo_card)
        self.auto_merge_switch.setChecked(True)
        self.auto_merge_switch.setOnText("直出并排 3D")
        self.auto_merge_switch.setOffText("分别输出左右眼")
        self.sbs_mode_combo = ComboBox(stereo_card)
        self.sbs_mode_combo.setMinimumWidth(260)
        for label, code in SBS_MODE_OPTIONS:
            self.sbs_mode_combo.addItem(label, userData=code)
        self.auto_merge_switch.checkedChanged.connect(self.sbs_mode_combo.setEnabled)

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
        merge_row.addSpacing(8)
        merge_row.addWidget(self.sbs_mode_combo)
        merge_row.addSpacing(12)
        merge_row.addWidget(self.black_line_switch)
        merge_row.addWidget(self.line_width_spin)
        merge_row.addStretch()
        sgrid.addLayout(merge_row, 3, 1)

        stereo_layout.addLayout(sgrid)

        # 可折叠：高级管线自定义区
        self.adv_toggle_btn = TransparentPushButton(FluentIcon.DOWN, "展开高级管线自定义", stereo_card)
        self.adv_toggle_btn.clicked.connect(self._toggle_advanced)
        stereo_layout.addWidget(self.adv_toggle_btn, alignment=Qt.AlignLeft)

        self.adv_panel = QWidget(stereo_card)
        adv_grid = QGridLayout(self.adv_panel)
        adv_grid.setContentsMargins(0, 4, 0, 0)
        adv_grid.setHorizontalSpacing(16)
        adv_grid.setVerticalSpacing(10)

        # 立体合成引擎
        adv_grid.addWidget(BodyLabel("立体合成引擎:", self.adv_panel), 0, 0)
        engine_col = QVBoxLayout()
        engine_col.setSpacing(4)
        engine_row = QHBoxLayout()
        self.stereo_engine_combo = ComboBox(self.adv_panel)
        self.stereo_engine_combo.setMinimumWidth(280)
        for label, _ in STEREO_ENGINE_OPTIONS:
            self.stereo_engine_combo.addItem(label)
        self.stereo_engine_combo.currentIndexChanged.connect(self._update_stereo_engine_desc)
        self.open_stereo_dir_btn = PushButton(FluentIcon.FOLDER, "立体模型目录", self.adv_panel)
        self.open_stereo_dir_btn.clicked.connect(self._open_stereo_models_dir)
        self.stereo_model_hint = CaptionLabel("", self.adv_panel)
        self.stereo_model_hint.setWordWrap(True)
        engine_row.addWidget(self.stereo_engine_combo)
        engine_row.addWidget(self.open_stereo_dir_btn)
        engine_row.addSpacing(8)
        engine_row.addWidget(self.stereo_model_hint, 1)
        self.stereo_engine_desc_label = CaptionLabel("", self.adv_panel)
        self.stereo_engine_desc_label.setWordWrap(True)
        engine_col.addLayout(engine_row)
        engine_col.addWidget(self.stereo_engine_desc_label)
        adv_grid.addLayout(engine_col, 0, 1)

        # EMA 防闪烁归一化 + 遮挡拉伸柔化
        adv_grid.addWidget(BodyLabel("防闪烁与遮挡修复:", self.adv_panel), 1, 0)
        flags_row = QHBoxLayout()
        self.ema_switch = SwitchButton(self.adv_panel)
        self.ema_switch.setChecked(True)
        self.ema_switch.setOnText("EMA 防闪烁开")
        self.ema_switch.setOffText("EMA 防闪烁关")
        self.occlusion_switch = SwitchButton(self.adv_panel)
        self.occlusion_switch.setChecked(True)
        self.occlusion_switch.setOnText("遮挡柔化开")
        self.occlusion_switch.setOffText("遮挡柔化关")
        flags_row.addWidget(self.ema_switch)
        flags_row.addSpacing(12)
        flags_row.addWidget(self.occlusion_switch)
        flags_row.addStretch()
        adv_grid.addLayout(flags_row, 1, 1)

        # 运动门控时序平滑
        adv_grid.addWidget(BodyLabel("帧间时序平滑:", self.adv_panel), 2, 0)
        temp_row = QHBoxLayout()
        self.temporal_slider = Slider(Qt.Horizontal, self.adv_panel)
        self.temporal_slider.setRange(0, 75)
        self.temporal_slider.setValue(35)
        self.temporal_slider.valueChanged.connect(self._update_temporal_label)
        self.temporal_value_label = StrongBodyLabel("0.35", self.adv_panel)
        self.temporal_value_label.setMinimumWidth(56)
        temp_row.addWidget(self.temporal_slider, 1)
        temp_row.addWidget(self.temporal_value_label)
        adv_grid.addLayout(temp_row, 2, 1)

        # 前景边缘膨胀
        adv_grid.addWidget(BodyLabel("前景边缘膨胀:", self.adv_panel), 3, 0)
        dilate_row = QHBoxLayout()
        self.dilation_spin = SpinBox(self.adv_panel)
        self.dilation_spin.setRange(0, 6)
        self.dilation_spin.setValue(2)
        self.dilation_spin.setSuffix(" px")
        dilate_row.addWidget(self.dilation_spin)
        dilate_row.addSpacing(8)
        dilate_row.addWidget(CaptionLabel("消除前景边缘背景色渗出（推荐 1-3 px）", self.adv_panel))
        dilate_row.addStretch()
        adv_grid.addLayout(dilate_row, 3, 1)

        self.adv_panel.setVisible(False)
        stereo_layout.addWidget(self.adv_panel)
        root.addWidget(stereo_card)

        # ==================== 卡片 3：流水线进度与控制 ====================
        prog_card = CardWidget(container)
        prog_layout = QVBoxLayout(prog_card)
        prog_layout.setContentsMargins(20, 16, 20, 16)
        prog_layout.setSpacing(10)

        stage_row = QHBoxLayout()
        self.stage_label = StrongBodyLabel("准备就绪（三线程异步零落盘流式直出，不产生临时帧）", prog_card)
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
        self.open_output_btn = PushButton(FluentIcon.FOLDER, "打开输出目录", prog_card)
        self.open_output_btn.setEnabled(False)
        self.open_output_btn.clicked.connect(self._open_last_output_dir)
        btn_row.addWidget(self.open_output_btn)
        btn_row.addStretch()

        self.preview_btn = PushButton(FluentIcon.VIEW, "单帧预览", prog_card)
        self.preview_btn.clicked.connect(self._open_preview)
        self.cancel_btn = PushButton(FluentIcon.CANCEL, "取消任务", prog_card)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_task)
        self.start_btn = PrimaryPushButton(FluentIcon.PLAY, "开始 AI 3D 转换", prog_card)
        self.start_btn.clicked.connect(self._start_task)
        btn_row.addWidget(self.preview_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.start_btn)
        prog_layout.addLayout(btn_row)

        root.addWidget(prog_card)
        root.addStretch()

        self._on_device_changed(0)
        self._update_stereo_engine_desc()

    def _load_saved_preferences(self) -> None:
        cfg = self.config_manager.config
        preset_idx = 1
        for i, p in enumerate(QUALITY_PRESETS):
            if p["id"] == cfg.depth_quality_preset:
                preset_idx = i
                break
        self._apply_quality_preset(preset_idx)

        dev_idx = max(0, min(len(DEVICE_PRESETS) - 1, int(cfg.depth_device_preset)))
        self.device_combo.setCurrentIndex(dev_idx)
        self.strength_slider.setValue(max(0, min(100, int(cfg.depth_shift_slider))))
        self.convergence_slider.setValue(max(0, min(100, int(round(cfg.depth_convergence * 100)))))
        for i in range(self.sbs_mode_combo.count()):
            if self.sbs_mode_combo.itemData(i) == cfg.depth_sbs_mode:
                self.sbs_mode_combo.setCurrentIndex(i)
                break
        if cfg.depth_output_dir:
            self.output_dir_edit.setText(cfg.depth_output_dir)
        self._update_strength_label()
        self._update_convergence_label()

    def _save_preferences(self) -> None:
        cfg = self.config_manager.config
        idx = self.preset_combo.currentIndex()
        cfg.depth_quality_preset = QUALITY_PRESETS[idx]["id"] if 0 <= idx < len(QUALITY_PRESETS) else "balanced"
        cfg.depth_device_preset = self.device_combo.currentIndex()
        cfg.depth_shift_slider = self.strength_slider.value()
        cfg.depth_convergence = self._current_convergence()
        cfg.depth_sbs_mode = self._current_sbs_mode()
        cfg.depth_output_dir = self.output_dir_edit.text().strip()
        self.config_manager.save()

    def _toggle_advanced(self) -> None:
        visible = not self.adv_panel.isVisible()
        self.adv_panel.setVisible(visible)
        self.adv_toggle_btn.setText("收起高级管线自定义" if visible else "展开高级管线自定义")
        self.adv_toggle_btn.setIcon(FluentIcon.UP if visible else FluentIcon.DOWN)

    def _apply_quality_preset(self, index: int) -> None:
        if not (0 <= index < len(QUALITY_PRESETS)):
            return
        self._applying_preset = True
        try:
            preset = QUALITY_PRESETS[index]
            if self.preset_combo.currentIndex() != index:
                self.preset_combo.setCurrentIndex(index)
            self.preset_desc_label.setText(preset["desc"])

            target_engine = preset["stereo_engine"]
            for idx, (_, code) in enumerate(STEREO_ENGINE_OPTIONS):
                if code == target_engine:
                    self.stereo_engine_combo.setCurrentIndex(idx)
                    break

            self.ema_switch.setChecked(bool(preset["ema_normalize"]))
            self.temporal_slider.setValue(int(round(preset["temporal_smooth"] * 100)))
            self.dilation_spin.setValue(int(preset["edge_dilation"]))
            self.occlusion_switch.setChecked(bool(preset["occlusion_heal"]))
            self._update_temporal_label()
            self._update_stereo_engine_desc()
        finally:
            self._applying_preset = False

    def _current_shift_strength(self) -> float:
        ratio = self.strength_slider.value() / 100.0
        return round(self.min_strength + ratio * (self.max_strength - self.min_strength), 3)

    def _current_convergence(self) -> float:
        return round(self.convergence_slider.value() / 100.0, 2)

    def _current_stereo_engine(self) -> str:
        idx = self.stereo_engine_combo.currentIndex()
        if 0 <= idx < len(STEREO_ENGINE_OPTIONS):
            return STEREO_ENGINE_OPTIONS[idx][1]
        return STEREO_ENGINE_GPU_GRID

    def _current_sbs_mode(self) -> str:
        return self.sbs_mode_combo.currentData() or "full"

    def _on_device_changed(self, index: int) -> None:
        if 0 <= index < len(DEVICE_PRESETS):
            _, self.min_strength, self.max_strength = DEVICE_PRESETS[index]
        self._update_strength_label()

    def _update_strength_label(self) -> None:
        self.strength_value_label.setText(f"{self._current_shift_strength():.3f}")

    def _update_convergence_label(self) -> None:
        val = self._current_convergence()
        if val < 0.35:
            tag = "偏入屏"
        elif val > 0.65:
            tag = "偏出屏"
        else:
            tag = "均衡"
        self.convergence_value_label.setText(f"{val:.2f} ({tag})")

    def _update_temporal_label(self) -> None:
        self.temporal_value_label.setText(f"{self.temporal_slider.value() / 100.0:.2f}")

    def _update_model_desc(self) -> None:
        self.model_desc_label.setText(describe_model(self._selected_model_name()))

    def _update_stereo_engine_desc(self) -> None:
        engine = self._current_stereo_engine()
        self.stereo_engine_desc_label.setText(STEREO_ENGINE_DESCRIPTIONS.get(engine, ""))

    def _model_search_dirs(self) -> list[str]:
        return get_model_search_dirs(self.config_manager.config.models_dir)

    def _writable_models_dir(self) -> str:
        return resolve_writable_models_dir(self.config_manager.config.models_dir)

    def refresh_models(self) -> None:
        prev_model = self._selected_model_name()
        search_dirs = self._model_search_dirs()
        primary_dir = search_dirs[0] if search_dirs else self.config_manager.config.models_dir
        extra_dirs = search_dirs[1:]
        models = scan_local_models(primary_dir, extra_dirs=extra_dirs)
        stereo_models = scan_stereo_models(primary_dir, extra_dirs=extra_dirs)
        self._model_names = list(models)
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        if models:
            for m in models:
                fam = detect_model_family(m)
                badge = FAMILY_BADGE.get(fam, "模型")
                self.model_combo.addItem(f"[{badge}] {m}")
            target_idx = models.index(prev_model) if prev_model in models else 0
            self.model_combo.setCurrentIndex(target_idx)
            self.log_emitted.emit(
                f"[深度图版] 在 {', '.join(search_dirs)} 发现 {len(models)} 个深度模型: {', '.join(models)}"
            )
        else:
            self.model_combo.addItem(NO_MODEL_PLACEHOLDER)
        self.model_combo.blockSignals(False)
        self._update_model_desc()

        if stereo_models:
            names = ", ".join(os.path.basename(p) for p in stereo_models)
            self.stereo_model_hint.setText(f"已检测到神经立体模型: {names}")
        else:
            self.stereo_model_hint.setText("未检测到 iw3 MLBW / models/stereo 模型，可在「下载模型」中下载；未放置时自动使用 GPU 高质量重映射")

    def _selected_model_name(self) -> str:
        idx = self.model_combo.currentIndex()
        if 0 <= idx < len(self._model_names):
            return self._model_names[idx]
        return ""

    def _open_models_dir(self) -> None:
        models_dir = self._writable_models_dir()
        os.makedirs(models_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(models_dir))

    def _select_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(native_dialog_parent(self), "选择输出目录")
        if folder:
            self.output_dir_edit.setText(folder)

    def _open_last_output_dir(self) -> None:
        target = self._last_output_dir or self.output_dir_edit.text().strip()
        if target and os.path.isdir(target):
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))

    def _select_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            native_dialog_parent(self), "选择输入视频", "", "视频文件 (*.mp4 *.avi *.mkv *.mov *.wmv);;所有文件 (*)"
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
                self._video_duration = info.duration
                detected_fps = max(1, min(120, int(round(info.fps))))
                self.fps_spin.setValue(detected_fps)
                self.video_meta_label.setText(
                    f"已探测: {info.width}×{info.height} · {info.fps:.2f} fps · {info.duration:.1f}s"
                )
                return
        self._video_duration = 0.0
        self.video_meta_label.setText("未探测到视频元信息，可手动设置帧率")

    def _open_model_downloader(self) -> None:
        from bare3d.ui.widgets.model_download_dialog import ModelDownloadDialog

        models_dir = self.config_manager.config.models_dir
        search_dirs = self._model_search_dirs()
        dlg = ModelDownloadDialog(models_dir, self.window(), search_dirs=search_dirs)
        dlg.exec()
        if dlg.downloaded_any:
            self.refresh_models()
            self.log_emitted.emit(f"[深度图版] 已下载新深度模型至 {dlg.models_dir}")

    def _open_stereo_models_dir(self) -> None:
        stereo_dir = os.path.join(self._writable_models_dir(), "stereo")
        os.makedirs(stereo_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(stereo_dir))

    def _ensure_ai_runtime_ready(self) -> bool:
        from bare3d.core.ai_env_manager import (
            check_ai_runtime_status,
            get_cached_ai_runtime_status,
            invalidate_ai_runtime_cache,
        )
        from bare3d.ui.widgets.ai_env_dialog import AIRuntimeSetupDialog

        status = get_cached_ai_runtime_status()
        if status is not None:
            return True
        status = check_ai_runtime_status()
        if status.is_ready:
            return True
        dlg = AIRuntimeSetupDialog(status, self.window())
        dlg.exec()
        if dlg.install_succeeded:
            invalidate_ai_runtime_cache()
        if dlg.install_succeeded and dlg.requires_restart:
            InfoBar.warning(
                "需要重启生效",
                "新 AI 深度推理环境已安装并验证通过，请重启 Bare3D 后再开始深度推理。",
                parent=self,
                duration=5000,
                position=InfoBarPosition.TOP,
            )
            self.log_emitted.emit("[深度图版] 新 AI 推理环境已安装并验证通过，请重启 Bare3D 后生效。")
            return False
        if dlg.install_succeeded:
            self.refresh_models()
            return True
        return False

    def _open_preview(self) -> None:
        if self.is_running():
            InfoBar.warning("任务运行中", "请先等待当前转换完成或取消后再预览", parent=self, position=InfoBarPosition.TOP)
            return
        if not self._ensure_ai_runtime_ready():
            return
        cfg = self.config_manager.config
        if not cfg.ffmpeg_path or not os.path.exists(cfg.ffmpeg_path):
            InfoBar.warning("未配置 FFmpeg", "请先前往「系统设置」配置 ffmpeg.exe 路径", parent=self, position=InfoBarPosition.TOP)
            return
        input_video = self.video_path_edit.text().strip()
        if not input_video or not os.path.exists(input_video):
            InfoBar.warning("未选择视频", "请先选择有效的输入视频文件", parent=self, position=InfoBarPosition.TOP)
            return
        model_type = self._selected_model_name()
        if not model_type:
            InfoBar.warning("缺少深度模型", "请先将深度模型权重放入模型目录", parent=self, position=InfoBarPosition.TOP)
            return

        self._save_preferences()
        search_dirs = self._model_search_dirs()
        primary_dir = search_dirs[0] if search_dirs else cfg.models_dir
        extra_dirs = search_dirs[1:]
        dlg = StereoPreviewDialog(
            preview_kwargs={
                "ffmpeg_path": cfg.ffmpeg_path,
                "input_video": input_video,
                "models_dir": primary_dir,
                "extra_models_dirs": extra_dirs,
                "model_type": model_type,
                "depth_accel": cfg.depth_hw_accel,
                "stereo_accel": cfg.stereo_hw_accel,
                "stereo_engine": self._current_stereo_engine(),
                "shift_strength": self._current_shift_strength(),
                "convergence": self._current_convergence(),
                "edge_dilation": self.dilation_spin.value(),
                "occlusion_heal": self.occlusion_switch.isChecked(),
                "sbs_mode": self._current_sbs_mode(),
            },
            duration_sec=self._video_duration,
            parent=self.window(),
        )
        dlg.exec()

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def stop_if_running(self) -> None:
        if self.is_running() and self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)

    def _start_task(self) -> None:
        if not self._ensure_ai_runtime_ready():
            return
        cfg = self.config_manager.config
        if not cfg.ffmpeg_path or not os.path.exists(cfg.ffmpeg_path):
            InfoBar.warning(
                "未配置 FFmpeg", "请先前往「系统设置」配置 ffmpeg.exe 路径", parent=self, position=InfoBarPosition.TOP
            )
            return

        input_video = self.video_path_edit.text().strip()
        if not input_video or not os.path.exists(input_video):
            InfoBar.warning("未选择视频", "请先选择有效的输入视频文件", parent=self, position=InfoBarPosition.TOP)
            return

        model_type = self._selected_model_name()
        if not model_type:
            InfoBar.warning(
                "缺少深度模型",
                "请先将 MiDaS / Depth-Anything-V2 / VDA 权重文件 (.pt/.pth) 放入模型目录",
                parent=self,
                position=InfoBarPosition.TOP,
            )
            return

        self._save_preferences()
        preset_idx = self.preset_combo.currentIndex()
        preset_id = QUALITY_PRESETS[preset_idx]["id"] if 0 <= preset_idx < len(QUALITY_PRESETS) else "balanced"

        search_dirs = self._model_search_dirs()
        primary_dir = search_dirs[0] if search_dirs else cfg.models_dir
        extra_dirs = tuple(search_dirs[1:])
        pipeline_cfg = DepthPipelineConfig(
            ffmpeg_path=cfg.ffmpeg_path,
            input_video=input_video,
            fps=self.fps_spin.value(),
            models_dir=primary_dir,
            extra_models_dirs=extra_dirs,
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
            clean_intermediate_after=False,
            quality_preset=preset_id,
            stereo_engine=self._current_stereo_engine(),
            convergence=self._current_convergence(),
            edge_dilation=self.dilation_spin.value(),
            ema_normalize=self.ema_switch.isChecked(),
            temporal_smooth=round(self.temporal_slider.value() / 100.0, 2),
            occlusion_heal=self.occlusion_switch.isChecked(),
            sbs_mode=self._current_sbs_mode(),
            output_dir=self.output_dir_edit.text().strip(),
        )

        self.start_btn.setEnabled(False)
        self.preview_btn.setEnabled(False)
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
        if not self.is_running() or self.worker is None:
            return
        box = MessageBox("确认取消", "确定要中止当前深度图 3D 转换流程吗？", self.window())
        if box.exec():
            self.cancel_btn.setEnabled(False)
            self.stage_label.setText("正在中止流水线，等待当前帧结束并释放显存...")
            self.worker.stop()

    def _on_stage_progress(self, pct: int) -> None:
        self.stage_bar.setValue(pct)
        self.stage_pct_label.setText(f"当前阶段 {pct}%")

    def _on_overall_progress(self, pct: int) -> None:
        self.overall_bar.setValue(pct)
        self.overall_pct_label.setText(f"{pct}%")

    def _on_finished(self, ok: bool, message: str, outputs: Dict[str, str]) -> None:
        self.start_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.stage_label.setText(message)
        if ok:
            self.overall_bar.setValue(100)
            if "left_video" in outputs and "right_video" in outputs:
                self.stereo_videos_ready.emit(outputs["left_video"], outputs["right_video"])
            detail = outputs.get("merged_video") or outputs.get("left_video", "")
            if detail:
                self._last_output_dir = os.path.dirname(detail)
                self.open_output_btn.setEnabled(True)
            InfoBar.success(
                "转换完成", f"{message}\n{detail}", parent=self, duration=5000, position=InfoBarPosition.TOP
            )
        else:
            InfoBar.error("转换未完成", message, parent=self, duration=5000, position=InfoBarPosition.TOP)
