"""视频比例裁切工具页（基于 Fluent 控件重构并增加实时裁切参数预览）。"""

from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFileDialog, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget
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
    RadioButton,
    ScrollArea,
    SpinBox,
    StrongBodyLabel,
    SubtitleLabel,
    TitleLabel,
)

from bare3d.ui.dialog_utils import native_dialog_parent
from bare3d.config import ConfigManager
from bare3d.core import (
    CropMethod,
    FFmpegService,
    VideoCropWorker,
    VideoInfo,
    calculate_crop_params,
    closest_ratio_label,
)

RATIO_OPTIONS = [
    ("2:1", (2.0, 1.0)),
    ("1:2", (1.0, 2.0)),
    ("16:9", (16.0, 9.0)),
    ("9:16", (9.0, 16.0)),
    ("2.35:1", (2.35, 1.0)),
    ("1:2.35", (1.0, 2.35)),
    ("一半 (减半裁切)", "half"),
    ("自定义比例", "custom"),
]


class CropView(ScrollArea):
    """按指定方式与目标宽高比裁切视频并保留原音轨。"""

    log_emitted = Signal(str)

    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("cropView")
        self.config_manager = config_manager
        self.video_info: Optional[VideoInfo] = None
        self.worker: Optional[VideoCropWorker] = None

        self._init_ui()
        self.enableTransparentBackground()

    def _init_ui(self) -> None:
        container = QWidget(self)
        self.setWidget(container)
        self.setWidgetResizable(True)

        root = QVBoxLayout(container)
        root.setContentsMargins(32, 24, 32, 28)
        root.setSpacing(16)

        root.addWidget(TitleLabel("视频比例裁切", container))
        root.addWidget(CaptionLabel("在制作 3D 视频前后快速裁切画面比例，支持自动偶数对齐与无损音频直通。", container))

        # 文件与信息卡片
        file_card = CardWidget(container)
        file_layout = QVBoxLayout(file_card)
        file_layout.setContentsMargins(20, 16, 20, 16)
        file_layout.setSpacing(10)
        file_layout.addWidget(SubtitleLabel("输入视频与元信息", file_card))

        row = QHBoxLayout()
        self.file_edit = LineEdit(file_card)
        self.file_edit.setReadOnly(True)
        self.file_edit.setPlaceholderText("请选择需要裁切的视频文件")
        browse_btn = PushButton(FluentIcon.VIDEO, "选择视频", file_card)
        browse_btn.clicked.connect(self._browse_video)
        row.addWidget(self.file_edit, 1)
        row.addWidget(browse_btn)
        file_layout.addLayout(row)

        self.info_label = CaptionLabel("尚未分析视频信息", file_card)
        file_layout.addWidget(self.info_label)
        root.addWidget(file_card)

        # 裁切方式与目标比例卡片
        opt_card = CardWidget(container)
        opt_layout = QVBoxLayout(opt_card)
        opt_layout.setContentsMargins(20, 16, 20, 16)
        opt_layout.setSpacing(12)
        opt_layout.addWidget(SubtitleLabel("裁切参数", opt_card))

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)

        grid.addWidget(BodyLabel("裁切方式:", opt_card), 0, 0, alignment=Qt.AlignTop)
        method_box = QHBoxLayout()
        self.method_group = QButtonGroup(self)
        methods = [
            (CropMethod.TOP_BOTTOM, "上下裁切"),
            (CropMethod.LEFT_RIGHT, "左右裁切"),
            (CropMethod.LEFT_ONLY, "仅裁左侧"),
            (CropMethod.RIGHT_ONLY, "仅裁右侧"),
            (CropMethod.MIXED, "混合均匀"),
        ]
        self._method_buttons: dict[int, CropMethod] = {}
        for idx, (m_enum, label) in enumerate(methods):
            rb = RadioButton(label, opt_card)
            if idx == 0:
                rb.setChecked(True)
            self.method_group.addButton(rb, idx)
            self._method_buttons[idx] = m_enum
            method_box.addWidget(rb)
        method_box.addStretch()
        self.method_group.idClicked.connect(lambda _: self._update_preview())
        grid.addLayout(method_box, 0, 1)

        grid.addWidget(BodyLabel("目标比例:", opt_card), 1, 0)
        ratio_row = QHBoxLayout()
        self.ratio_combo = ComboBox(opt_card)
        self.ratio_combo.setMinimumWidth(200)
        for text, data in RATIO_OPTIONS:
            self.ratio_combo.addItem(text, userData=data)
        self.ratio_combo.currentIndexChanged.connect(self._on_ratio_changed)
        ratio_row.addWidget(self.ratio_combo)

        self.custom_widget = QWidget(opt_card)
        cw_layout = QHBoxLayout(self.custom_widget)
        cw_layout.setContentsMargins(8, 0, 0, 0)
        self.width_spin = SpinBox(self.custom_widget)
        self.width_spin.setRange(1, 100)
        self.width_spin.setValue(16)
        self.height_spin = SpinBox(self.custom_widget)
        self.height_spin.setRange(1, 100)
        self.height_spin.setValue(9)
        self.width_spin.valueChanged.connect(lambda _: self._update_preview())
        self.height_spin.valueChanged.connect(lambda _: self._update_preview())
        cw_layout.addWidget(self.width_spin)
        cw_layout.addWidget(BodyLabel(":", self.custom_widget))
        cw_layout.addWidget(self.height_spin)
        self.custom_widget.setVisible(False)
        ratio_row.addWidget(self.custom_widget)
        ratio_row.addStretch()
        grid.addLayout(ratio_row, 1, 1)

        grid.addWidget(BodyLabel("裁切结果预览:", opt_card), 2, 0)
        self.preview_label = StrongBodyLabel("选择视频后自动计算输出尺寸与裁切区域", opt_card)
        grid.addWidget(self.preview_label, 2, 1)

        opt_layout.addLayout(grid)
        root.addWidget(opt_card)

        # 进度与操作卡片
        action_card = CardWidget(container)
        action_layout = QVBoxLayout(action_card)
        action_layout.setContentsMargins(20, 16, 20, 16)
        action_layout.setSpacing(12)

        status_row = QHBoxLayout()
        self.status_label = StrongBodyLabel("准备就绪", action_card)
        self.pct_label = CaptionLabel("0%", action_card)
        status_row.addWidget(self.status_label)
        status_row.addStretch()
        status_row.addWidget(self.pct_label)
        action_layout.addLayout(status_row)

        self.progress_bar = ProgressBar(action_card)
        self.progress_bar.setRange(0, 100)
        action_layout.addWidget(self.progress_bar)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.cancel_btn = PushButton(FluentIcon.CANCEL, "取消裁切", action_card)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_crop)
        self.start_btn = PrimaryPushButton(FluentIcon.CUT, "开始裁切", action_card)
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._start_crop)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.start_btn)
        action_layout.addLayout(btn_row)

        root.addWidget(action_card)
        root.addStretch()

    def _on_ratio_changed(self) -> None:
        self.custom_widget.setVisible(self.ratio_combo.currentData() == "custom")
        self._update_preview()

    def _current_target_spec(self):
        data = self.ratio_combo.currentData()
        if data == "custom":
            return (float(self.width_spin.value()), float(self.height_spin.value()))
        return data

    def _browse_video(self) -> None:
        cfg = self.config_manager.config
        if not cfg.ffmpeg_path or not os.path.exists(cfg.ffmpeg_path):
            InfoBar.warning("未配置 FFmpeg", "请先前往「系统设置」配置 ffmpeg.exe 路径", parent=self, position=InfoBarPosition.TOP)
            return

        path, _ = QFileDialog.getOpenFileName(
            native_dialog_parent(self), "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mkv *.mov *.wmv);;所有文件 (*)"
        )
        if not path:
            return
        self.file_edit.setText(path)
        svc = FFmpegService(cfg.ffmpeg_path, cfg.ffprobe_path)
        info = svc.probe_video(path, log=self.log_emitted.emit)
        self.video_info = info
        if info and info.width > 0 and info.height > 0:
            approx = closest_ratio_label(info.aspect_ratio)
            self.info_label.setText(
                f"分辨率: {info.width}×{info.height} · 宽高比: {approx} ({info.aspect_ratio:.3f}) · 时长: {info.duration:.1f}s"
            )
            self.start_btn.setEnabled(True)
            self._update_preview()
        else:
            self.info_label.setText("无法读取该视频分辨率信息，请确认 ffprobe 位于 FFmpeg 同目录")
            self.start_btn.setEnabled(False)

    def _update_preview(self) -> None:
        if not self.video_info:
            return
        method = self._method_buttons[self.method_group.checkedId()]
        params, err = calculate_crop_params(self.video_info, method, self._current_target_spec())
        if err or params is None:
            self.preview_label.setText(f"⚠ {err}")
        else:
            self.preview_label.setText(
                f"输出尺寸: {params.width}×{params.height}  (起点 x={params.x}, y={params.y})"
            )

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def stop_if_running(self) -> None:
        if self.is_running() and self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)

    def _start_crop(self) -> None:
        if not self.video_info:
            return
        method = self._method_buttons[self.method_group.checkedId()]
        params, err = calculate_crop_params(self.video_info, method, self._current_target_spec())
        if err or params is None:
            InfoBar.warning("裁切参数不适用", err or "无法计算裁切参数", parent=self, position=InfoBarPosition.TOP)
            return

        input_video = self.file_edit.text().strip()
        stem, _ = os.path.splitext(input_video)
        default_out = f"{stem}_cropped.mp4"
        output_file, _ = QFileDialog.getSaveFileName(native_dialog_parent(self), "保存裁切后的视频", default_out, "MP4 视频 (*.mp4)")
        if not output_file:
            return
        if not output_file.lower().endswith(".mp4"):
            output_file += ".mp4"

        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("正在裁切视频...")

        cfg = self.config_manager.config
        self.worker = VideoCropWorker(
            ffmpeg_path=cfg.ffmpeg_path,
            input_video=input_video,
            output_video=output_file,
            crop_params=params,
            hw_accel=cfg.ffmpeg_hw_accel,
            parent=self,
        )
        self.worker.progress_updated.connect(self._on_progress)
        self.worker.log_message.connect(self.log_emitted.emit)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.start()

    def _cancel_crop(self) -> None:
        if not self.is_running() or self.worker is None:
            return
        box = MessageBox("确认取消", "确定要中止当前视频裁切吗？", self.window())
        if box.exec():
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("正在取消...")
            self.worker.stop()

    def _on_progress(self, pct: int) -> None:
        self.progress_bar.setValue(pct)
        self.pct_label.setText(f"{pct}%")

    def _on_finished(self, ok: bool, message: str) -> None:
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        if ok:
            self.status_label.setText("裁切完成")
            self.progress_bar.setValue(100)
            InfoBar.success("裁切完成", f"已输出: {message}", parent=self, duration=4000, position=InfoBarPosition.TOP)
        else:
            self.status_label.setText(message)
            InfoBar.error("裁切失败", message, parent=self, duration=4000, position=InfoBarPosition.TOP)
