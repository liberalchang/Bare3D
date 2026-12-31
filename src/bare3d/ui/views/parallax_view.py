"""视差版（时间偏移）裸眼 3D 视频批量转换工作台。"""

from __future__ import annotations

import os
from typing import List, Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget
from fluentkit import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    DoubleSpinBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    ListWidget,
    MessageBox,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    ScrollArea,
    SpinBox,
    StrongBodyLabel,
    SubtitleLabel,
    SwitchButton,
    TitleLabel,
)

from bare3d.config import ConfigManager
from bare3d.core import ParallaxConfig, ParallaxWorker
from bare3d.ui.dialog_utils import native_dialog_parent
from bare3d.ui.widgets import WatermarkPreviewDialog

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov", ".wmv")

HW_ENC_LABELS = {
    "cpu": "CPU (libx264 · 兼容性最佳)",
    "nvidia": "NVIDIA GPU (h264_nvenc)",
    "amd": "AMD GPU (h264_amf)",
    "qsv": "Intel Quick Sync (h264_qsv)",
}


class ParallaxView(ScrollArea):
    """视差版工作台：通过左右眼时间差快速批量合成并排裸眼 3D 视频。"""

    log_emitted = Signal(str)

    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("parallaxView")
        self.config_manager = config_manager
        self.input_files: List[str] = []
        self.custom_watermark_path: str = ""
        self.last_output_dir: str = ""
        self.worker: Optional[ParallaxWorker] = None

        self._init_ui()
        self.enableTransparentBackground()

    def _init_ui(self) -> None:
        container = QWidget(self)
        container.setObjectName("parallaxContainer")
        self.setWidget(container)
        self.setWidgetResizable(True)

        root = QVBoxLayout(container)
        root.setContentsMargins(32, 24, 32, 28)
        root.setSpacing(16)

        # 页头
        root.addWidget(TitleLabel("视差版 · 裸眼 3D 批量转换", container))
        root.addWidget(
            CaptionLabel(
                "利用左右眼画面时间差与并排合成生成裸眼 3D 效果，速度快、支持批量处理与硬件编码加速。",
                container,
            )
        )

        # 卡片 1：输入视频队列与输出目录
        files_card = CardWidget(container)
        files_layout = QVBoxLayout(files_card)
        files_layout.setContentsMargins(20, 16, 20, 16)
        files_layout.setSpacing(12)

        header_row = QHBoxLayout()
        header_row.addWidget(SubtitleLabel("输入视频队列", files_card))
        header_row.addStretch()
        self.count_label = CaptionLabel("尚未添加文件", files_card)
        header_row.addWidget(self.count_label)
        files_layout.addLayout(header_row)

        btn_row = QHBoxLayout()
        self.add_files_btn = PushButton(FluentIcon.DOCUMENT, "添加视频文件", files_card)
        self.add_folder_btn = PushButton(FluentIcon.FOLDER, "导入文件夹", files_card)
        self.remove_btn = PushButton(FluentIcon.DELETE, "移除选中", files_card)
        self.clear_btn = PushButton(FluentIcon.BROOM, "清空队列", files_card)
        self.add_files_btn.clicked.connect(self._select_files)
        self.add_folder_btn.clicked.connect(self._select_folder)
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn.clicked.connect(self._clear_files)
        btn_row.addWidget(self.add_files_btn)
        btn_row.addWidget(self.add_folder_btn)
        btn_row.addWidget(self.remove_btn)
        btn_row.addWidget(self.clear_btn)
        btn_row.addStretch()
        files_layout.addLayout(btn_row)

        self.file_list = ListWidget(files_card)
        self.file_list.setMinimumHeight(130)
        self.file_list.setMaximumHeight(200)
        files_layout.addWidget(self.file_list)

        out_row = QHBoxLayout()
        out_row.addWidget(BodyLabel("输出目录（留空则输出至原视频同目录）:", files_card))
        self.output_dir_edit = LineEdit(files_card)
        self.output_dir_edit.setPlaceholderText("默认保存在原视频所在目录，文件名后缀 _3D")
        self.output_dir_edit.setClearButtonEnabled(True)
        self.output_dir_btn = PushButton(FluentIcon.FOLDER_ADD, "选择目录", files_card)
        self.output_dir_btn.clicked.connect(self._select_output_dir)
        out_row.addWidget(self.output_dir_edit, 1)
        out_row.addWidget(self.output_dir_btn)
        files_layout.addLayout(out_row)

        root.addWidget(files_card)

        # 卡片 2：视差与画面参数
        param_card = CardWidget(container)
        param_layout = QVBoxLayout(param_card)
        param_layout.setContentsMargins(20, 16, 20, 16)
        param_layout.setSpacing(14)
        param_layout.addWidget(SubtitleLabel("视差与合成参数", param_card))

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)

        # 时间偏移
        grid.addWidget(BodyLabel("时间偏移 (毫秒):", param_card), 0, 0)
        offset_box = QHBoxLayout()
        self.offset_spin = SpinBox(param_card)
        self.offset_spin.setRange(1, 500)
        self.offset_spin.setValue(30)
        self.offset_spin.setSuffix(" ms")
        self.preset_short_btn = PushButton("短片 30ms", param_card)
        self.preset_drama_btn = PushButton("电视剧 20ms", param_card)
        self.preset_short_btn.clicked.connect(lambda: self.offset_spin.setValue(30))
        self.preset_drama_btn.clicked.connect(lambda: self.offset_spin.setValue(20))
        offset_box.addWidget(self.offset_spin)
        offset_box.addWidget(self.preset_short_btn)
        offset_box.addWidget(self.preset_drama_btn)
        offset_box.addStretch()
        grid.addLayout(offset_box, 0, 1)

        # 硬件加速
        grid.addWidget(BodyLabel("编码硬件加速:", param_card), 1, 0)
        self.hw_combo = ComboBox(param_card)
        self.hw_combo.setMinimumWidth(260)
        self.update_available_encoders(["cpu"])
        grid.addWidget(self.hw_combo, 1, 1, alignment=Qt.AlignLeft)

        # 中间黑色分隔线
        grid.addWidget(BodyLabel("中间黑色分隔线:", param_card), 2, 0)
        line_box = QHBoxLayout()
        self.black_line_switch = SwitchButton(param_card)
        self.black_line_switch.setOnText("开启")
        self.black_line_switch.setOffText("关闭")
        self.black_line_spin = SpinBox(param_card)
        self.black_line_spin.setRange(1, 100)
        self.black_line_spin.setValue(2)
        self.black_line_spin.setSuffix(" px")
        self.black_line_spin.setEnabled(False)
        self.black_line_switch.checkedChanged.connect(self.black_line_spin.setEnabled)
        line_box.addWidget(self.black_line_switch)
        line_box.addSpacing(12)
        line_box.addWidget(BodyLabel("线宽:", param_card))
        line_box.addWidget(self.black_line_spin)
        line_box.addStretch()
        grid.addLayout(line_box, 2, 1)

        # 底部水印标记
        grid.addWidget(BodyLabel("底部标记水印:", param_card), 3, 0)
        wm_box = QHBoxLayout()
        self.watermark_switch = SwitchButton(param_card)
        self.watermark_switch.setOnText("开启")
        self.watermark_switch.setOffText("关闭")
        self.watermark_scale_spin = DoubleSpinBox(param_card)
        self.watermark_scale_spin.setRange(0.1, 5.0)
        self.watermark_scale_spin.setSingleStep(0.1)
        self.watermark_scale_spin.setValue(1.0)
        self.watermark_scale_spin.setSuffix(" x")
        self.watermark_scale_spin.setEnabled(False)
        self.custom_wm_btn = PushButton(FluentIcon.PHOTO, "自定义图片", param_card)
        self.preview_wm_btn = PushButton(FluentIcon.VIEW, "预览水印", param_card)
        self.custom_wm_btn.clicked.connect(self._select_custom_watermark)
        self.preview_wm_btn.clicked.connect(self._preview_watermark)
        self.watermark_switch.checkedChanged.connect(self.watermark_scale_spin.setEnabled)
        wm_box.addWidget(self.watermark_switch)
        wm_box.addSpacing(12)
        wm_box.addWidget(BodyLabel("缩放:", param_card))
        wm_box.addWidget(self.watermark_scale_spin)
        wm_box.addWidget(self.custom_wm_btn)
        wm_box.addWidget(self.preview_wm_btn)
        wm_box.addStretch()
        grid.addLayout(wm_box, 3, 1)

        param_layout.addLayout(grid)
        root.addWidget(param_card)

        # 卡片 3：执行进度与操作
        action_card = CardWidget(container)
        action_layout = QVBoxLayout(action_card)
        action_layout.setContentsMargins(20, 16, 20, 16)
        action_layout.setSpacing(12)

        status_row = QHBoxLayout()
        self.status_label = StrongBodyLabel("准备就绪", action_card)
        self.percent_label = CaptionLabel("0%", action_card)
        status_row.addWidget(self.status_label)
        status_row.addStretch()
        status_row.addWidget(self.percent_label)
        action_layout.addLayout(status_row)

        self.progress_bar = ProgressBar(action_card)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        action_layout.addWidget(self.progress_bar)

        ctrl_row = QHBoxLayout()
        self.open_out_btn = PushButton(FluentIcon.FOLDER, "打开输出目录", action_card)
        self.open_out_btn.setEnabled(False)
        self.open_out_btn.clicked.connect(self._open_output_dir)
        ctrl_row.addWidget(self.open_out_btn)
        ctrl_row.addStretch()
        self.cancel_btn = PushButton(FluentIcon.CANCEL, "取消任务", action_card)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_task)
        self.start_btn = PrimaryPushButton(FluentIcon.PLAY, "开始批量转换", action_card)
        self.start_btn.clicked.connect(self._start_task)
        ctrl_row.addWidget(self.cancel_btn)
        ctrl_row.addWidget(self.start_btn)
        action_layout.addLayout(ctrl_row)

        root.addWidget(action_card)
        root.addStretch()

    def update_available_encoders(self, encoders: List[str]) -> None:
        preferred = self.config_manager.config.parallax_hw_accel or self.hw_combo.currentData() or "cpu"
        self.hw_combo.blockSignals(True)
        self.hw_combo.clear()
        for key in encoders:
            self.hw_combo.addItem(HW_ENC_LABELS.get(key, key), userData=key)
        idx = self.hw_combo.findData(preferred)
        self.hw_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.hw_combo.blockSignals(False)

    def _refresh_file_list(self) -> None:
        self.file_list.clear()
        for path in self.input_files:
            self.file_list.addItem(path)
        self.count_label.setText(f"共 {len(self.input_files)} 个视频文件" if self.input_files else "尚未添加文件")

    def _select_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            native_dialog_parent(self), "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mkv *.mov *.wmv);;所有文件 (*)"
        )
        added = 0
        for p in paths:
            if p not in self.input_files:
                self.input_files.append(p)
                added += 1
        if added:
            self._refresh_file_list()
            self.log_emitted.emit(f"[视差版] 已添加 {added} 个视频文件")

    def _select_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(native_dialog_parent(self), "选择包含视频的文件夹")
        if not folder:
            return
        added = 0
        for name in sorted(os.listdir(folder)):
            full = os.path.join(folder, name)
            if os.path.isfile(full) and name.lower().endswith(VIDEO_EXTENSIONS):
                if full not in self.input_files:
                    self.input_files.append(full)
                    added += 1
        self._refresh_file_list()
        if added == 0:
            InfoBar.warning("未找到视频", "所选文件夹中没有支持格式的新视频文件", parent=self, position=InfoBarPosition.TOP)
        else:
            self.log_emitted.emit(f"[视差版] 从目录 {folder} 导入了 {added} 个视频")

    def _remove_selected(self) -> None:
        row = self.file_list.currentRow()
        if 0 <= row < len(self.input_files):
            self.input_files.pop(row)
            self._refresh_file_list()

    def _clear_files(self) -> None:
        self.input_files.clear()
        self._refresh_file_list()

    def _select_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(native_dialog_parent(self), "选择输出目录")
        if folder:
            self.output_dir_edit.setText(folder)

    def _select_custom_watermark(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            native_dialog_parent(self), "选择自定义水印图片", "", "图片文件 (*.png *.jpg *.jpeg *.webp)"
        )
        if path:
            self.custom_watermark_path = path
            self.watermark_switch.setChecked(True)
            InfoBar.success("已选择自定义水印", os.path.basename(path), parent=self, position=InfoBarPosition.TOP)

    def _preview_watermark(self) -> None:
        dlg = WatermarkPreviewDialog(
            custom_path=self.custom_watermark_path,
            scale=self.watermark_scale_spin.value(),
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
        ffmpeg_path = self.config_manager.config.ffmpeg_path
        if not ffmpeg_path or not os.path.exists(ffmpeg_path):
            InfoBar.warning(
                "未配置 FFmpeg",
                "请先前往「系统设置」指定有效的 ffmpeg.exe 路径",
                parent=self,
                position=InfoBarPosition.TOP,
            )
            return
        if not self.input_files:
            InfoBar.warning("队列为空", "请先添加至少一个视频文件", parent=self, position=InfoBarPosition.TOP)
            return

        hw_accel = self.hw_combo.currentData() or "cpu"
        self.config_manager.config.parallax_hw_accel = hw_accel
        self.config_manager.save()

        cfg = ParallaxConfig(
            ffmpeg_path=ffmpeg_path,
            input_files=list(self.input_files),
            time_offset_ms=self.offset_spin.value(),
            add_black_line=self.black_line_switch.isChecked(),
            black_line_width=self.black_line_spin.value(),
            add_watermark=self.watermark_switch.isChecked(),
            watermark_size=self.watermark_scale_spin.value(),
            custom_watermark_path=self.custom_watermark_path,
            hw_accel=hw_accel,
            output_dir=self.output_dir_edit.text().strip(),
        )

        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.open_out_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.percent_label.setText("0%")

        self.worker = ParallaxWorker(cfg, self)
        self.worker.overall_progress.connect(self._on_overall_progress)
        self.worker.status_changed.connect(self.status_label.setText)
        self.worker.log_message.connect(self.log_emitted.emit)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.start()

    def _cancel_task(self) -> None:
        if not self.is_running() or self.worker is None:
            return
        box = MessageBox("确认取消", "确定要中止当前视差 3D 批量转换任务吗？", self.window())
        if box.exec():
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("正在中止任务...")
            self.worker.stop()

    def _on_overall_progress(self, pct: int, label: str) -> None:
        self.progress_bar.setValue(pct)
        self.percent_label.setText(label)

    def _open_output_dir(self) -> None:
        target = self.last_output_dir or self.output_dir_edit.text().strip()
        if not target and self.input_files:
            target = os.path.dirname(self.input_files[0])
        if target and os.path.isdir(target):
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))

    def _on_finished(self, ok: bool, message: str) -> None:
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status_label.setText(message)
        if self.worker is not None and self.worker.last_output_dir:
            self.last_output_dir = self.worker.last_output_dir
        if ok:
            self.progress_bar.setValue(100)
            self.open_out_btn.setEnabled(bool(self.last_output_dir))
            InfoBar.success("处理完成", message, parent=self, duration=4000, position=InfoBarPosition.TOP)
        else:
            InfoBar.warning("任务结束", message, parent=self, duration=4000, position=InfoBarPosition.TOP)
