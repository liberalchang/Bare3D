"""左右眼视频独立合并工具页。"""

from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget
from fluentkit import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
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

from bare3d.ui.dialog_utils import native_dialog_parent
from bare3d.config import ConfigManager
from bare3d.core import VideoMergeWorker


class MergeView(ScrollArea):
    """将已生成的左眼与右眼视频水平拼接为并排裸眼 3D 视频。"""

    log_emitted = Signal(str)

    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("mergeView")
        self.config_manager = config_manager
        self.worker: Optional[VideoMergeWorker] = None

        self._init_ui()
        self.enableTransparentBackground()

    def _init_ui(self) -> None:
        container = QWidget(self)
        self.setWidget(container)
        self.setWidgetResizable(True)

        root = QVBoxLayout(container)
        root.setContentsMargins(32, 24, 32, 28)
        root.setSpacing(16)

        root.addWidget(TitleLabel("左右眼视频合并", container))
        root.addWidget(
            CaptionLabel("选择左右眼独立视频并水平拼接为并排格式，可选在中间插入黑色分隔线。", container)
        )

        # 文件选择卡片
        card = CardWidget(container)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(SubtitleLabel("视频路径与分隔线设置", card))

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)

        grid.addWidget(BodyLabel("左眼视频:", card), 0, 0)
        self.left_edit = LineEdit(card)
        self.left_edit.setReadOnly(True)
        self.left_edit.setPlaceholderText("选择左眼视频文件")
        left_btn = PushButton(FluentIcon.VIDEO, "浏览", card)
        left_btn.clicked.connect(self._select_left)
        left_row = QHBoxLayout()
        left_row.addWidget(self.left_edit, 1)
        left_row.addWidget(left_btn)
        grid.addLayout(left_row, 0, 1)

        grid.addWidget(BodyLabel("右眼视频:", card), 1, 0)
        self.right_edit = LineEdit(card)
        self.right_edit.setReadOnly(True)
        self.right_edit.setPlaceholderText("选择右眼视频文件")
        right_btn = PushButton(FluentIcon.VIDEO, "浏览", card)
        right_btn.clicked.connect(self._select_right)
        right_row = QHBoxLayout()
        right_row.addWidget(self.right_edit, 1)
        right_row.addWidget(right_btn)
        grid.addLayout(right_row, 1, 1)

        grid.addWidget(BodyLabel("输出视频:", card), 2, 0)
        self.output_edit = LineEdit(card)
        self.output_edit.setPlaceholderText("留空则默认保存至左眼视频同目录 3D_output.mp4")
        out_btn = PushButton(FluentIcon.SAVE, "另存为", card)
        out_btn.clicked.connect(self._select_output)
        out_row = QHBoxLayout()
        out_row.addWidget(self.output_edit, 1)
        out_row.addWidget(out_btn)
        grid.addLayout(out_row, 2, 1)

        grid.addWidget(BodyLabel("中间黑色分隔线:", card), 3, 0)
        line_row = QHBoxLayout()
        self.black_line_switch = SwitchButton(card)
        self.black_line_switch.setOnText("开启")
        self.black_line_switch.setOffText("关闭")
        self.line_width_spin = SpinBox(card)
        self.line_width_spin.setRange(1, 100)
        self.line_width_spin.setValue(20)
        self.line_width_spin.setSuffix(" px")
        self.line_width_spin.setEnabled(False)
        self.black_line_switch.checkedChanged.connect(self.line_width_spin.setEnabled)
        line_row.addWidget(self.black_line_switch)
        line_row.addSpacing(12)
        line_row.addWidget(BodyLabel("线宽:", card))
        line_row.addWidget(self.line_width_spin)
        line_row.addStretch()
        grid.addLayout(line_row, 3, 1)

        layout.addLayout(grid)
        root.addWidget(card)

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
        self.cancel_btn = PushButton(FluentIcon.CANCEL, "取消合并", action_card)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_merge)
        self.start_btn = PrimaryPushButton(FluentIcon.PLAY, "开始合并", action_card)
        self.start_btn.clicked.connect(self._start_merge)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.start_btn)
        action_layout.addLayout(btn_row)

        root.addWidget(action_card)
        root.addStretch()

    def prefill_stereo_videos(self, left_path: str, right_path: str) -> None:
        self.left_edit.setText(left_path)
        self.right_edit.setText(right_path)
        if not self.output_edit.text().strip() and left_path:
            default_out = os.path.join(os.path.dirname(left_path), "3D_output.mp4")
            self.output_edit.setText(default_out)

    def _select_left(self) -> None:
        path, _ = QFileDialog.getOpenFileName(native_dialog_parent(self), "选择左眼视频", "", "视频文件 (*.mp4 *.avi *.mkv *.mov)")
        if path:
            self.left_edit.setText(path)
            if not self.output_edit.text().strip():
                self.output_edit.setText(os.path.join(os.path.dirname(path), "3D_output.mp4"))

    def _select_right(self) -> None:
        path, _ = QFileDialog.getOpenFileName(native_dialog_parent(self), "选择右眼视频", "", "视频文件 (*.mp4 *.avi *.mkv *.mov)")
        if path:
            self.right_edit.setText(path)

    def _select_output(self) -> None:
        default_path = self.output_edit.text().strip() or "3D_output.mp4"
        path, _ = QFileDialog.getSaveFileName(native_dialog_parent(self), "设置输出视频", default_path, "MP4 视频 (*.mp4)")
        if path:
            if not path.lower().endswith(".mp4"):
                path += ".mp4"
            self.output_edit.setText(path)

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def stop_if_running(self) -> None:
        if self.is_running() and self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)

    def _start_merge(self) -> None:
        cfg = self.config_manager.config
        if not cfg.ffmpeg_path or not os.path.exists(cfg.ffmpeg_path):
            InfoBar.warning("未配置 FFmpeg", "请先前往「系统设置」配置 ffmpeg.exe 路径", parent=self, position=InfoBarPosition.TOP)
            return

        left_video = self.left_edit.text().strip()
        right_video = self.right_edit.text().strip()
        if not left_video or not os.path.exists(left_video):
            InfoBar.warning("缺少左眼视频", "请先选择有效的左眼视频", parent=self, position=InfoBarPosition.TOP)
            return
        if not right_video or not os.path.exists(right_video):
            InfoBar.warning("缺少右眼视频", "请先选择有效的右眼视频", parent=self, position=InfoBarPosition.TOP)
            return

        output_video = self.output_edit.text().strip() or os.path.join(os.path.dirname(left_video), "3D_output.mp4")
        self.output_edit.setText(output_video)

        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("正在合并左右眼视频...")

        self.worker = VideoMergeWorker(
            ffmpeg_path=cfg.ffmpeg_path,
            left_video=left_video,
            right_video=right_video,
            output_video=output_video,
            black_line=self.black_line_switch.isChecked(),
            black_line_width=self.line_width_spin.value(),
            hw_accel=cfg.ffmpeg_hw_accel,
            parent=self,
        )
        self.worker.progress_updated.connect(self._on_progress)
        self.worker.log_message.connect(self.log_emitted.emit)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.start()

    def _cancel_merge(self) -> None:
        if not self.is_running() or self.worker is None:
            return
        box = MessageBox("确认取消", "确定要中止当前合并任务吗？", self.window())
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
            self.status_label.setText("合并完成")
            self.progress_bar.setValue(100)
            InfoBar.success("合并成功", f"已输出: {message}", parent=self, duration=4000, position=InfoBarPosition.TOP)
        else:
            self.status_label.setText(message)
            InfoBar.error("合并未完成", message, parent=self, duration=4000, position=InfoBarPosition.TOP)
