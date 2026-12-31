"""全局实时运行日志控制台页面。"""

from __future__ import annotations

from datetime import datetime

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QVBoxLayout, QWidget
from bare3d.ui.dialog_utils import native_dialog_parent
from fluentkit import (
    CaptionLabel,
    CardWidget,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    PlainTextEdit,
    PushButton,
    SwitchButton,
    TitleLabel,
)


class LogView(QWidget):
    """集中展示来自视差版、深度图版、合并、裁切与硬件检测的实时日志。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("logView")
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 28)
        root.setSpacing(14)

        root.addWidget(TitleLabel("运行日志", self))
        root.addWidget(CaptionLabel("记录 FFmpeg 命令、硬件加速探测、深度估计与视频合成的完整输出。", self))

        card = CardWidget(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)

        toolbar = QHBoxLayout()
        self.auto_scroll_switch = SwitchButton(card)
        self.auto_scroll_switch.setChecked(True)
        self.auto_scroll_switch.setOnText("自动滚动")
        self.auto_scroll_switch.setOffText("暂停滚动")

        copy_btn = PushButton(FluentIcon.COPY, "复制日志", card)
        export_btn = PushButton(FluentIcon.SAVE, "导出 .log", card)
        clear_btn = PushButton(FluentIcon.DELETE, "清空日志", card)

        copy_btn.clicked.connect(self._copy_logs)
        export_btn.clicked.connect(self._export_logs)
        clear_btn.clicked.connect(self.clear_logs)

        toolbar.addWidget(self.auto_scroll_switch)
        toolbar.addStretch()
        toolbar.addWidget(copy_btn)
        toolbar.addWidget(export_btn)
        toolbar.addWidget(clear_btn)
        layout.addLayout(toolbar)

        self.log_editor = PlainTextEdit(card)
        self.log_editor.setReadOnly(True)
        self.log_editor.setMaximumBlockCount(3000)
        self.log_editor.setFont(QFont("Consolas", 10))
        layout.addWidget(self.log_editor, 1)

        root.addWidget(card, 1)

    def append_log(self, message: str) -> None:
        if not message:
            return
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_editor.appendPlainText(f"[{timestamp}] {message}")
        if self.auto_scroll_switch.isChecked():
            sb = self.log_editor.verticalScrollBar()
            sb.setValue(sb.maximum())

    def clear_logs(self) -> None:
        self.log_editor.clear()

    def _copy_logs(self) -> None:
        QApplication.clipboard().setText(self.log_editor.toPlainText())
        InfoBar.success("已复制", "全部日志内容已复制到剪贴板", parent=self, duration=2000, position=InfoBarPosition.TOP)

    def _export_logs(self) -> None:
        path, _ = QFileDialog.getSaveFileName(native_dialog_parent(self), "导出日志文件", "bare3d.log", "日志文件 (*.log *.txt)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.log_editor.toPlainText())
            InfoBar.success("导出成功", path, parent=self, duration=3000, position=InfoBarPosition.TOP)
        except OSError as exc:
            InfoBar.error("导出失败", str(exc), parent=self, duration=3000, position=InfoBarPosition.TOP)
