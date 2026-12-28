"""基于 Fluent MessageBoxBase + Pivot 的 GPU 与 FFmpeg 兼容性诊断弹窗。"""

from __future__ import annotations

from typing import Dict

from PySide6.QtWidgets import QStackedWidget
from qfluentwidgets import MessageBoxBase, Pivot, PlainTextEdit, SubtitleLabel


class GpuInfoDialog(MessageBoxBase):
    """展示 FFmpeg 版本及 NVIDIA / AMD / Intel 硬件编码器详情。"""

    def __init__(self, diagnostics: Dict[str, str], parent=None) -> None:
        super().__init__(parent)
        self.titleLabel = SubtitleLabel("GPU 与 FFmpeg 兼容性诊断", self)
        self.pivot = Pivot(self)
        self.stack = QStackedWidget(self)

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.pivot)
        self.viewLayout.addWidget(self.stack)

        tabs = [
            ("ffmpeg", "FFmpeg 版本", diagnostics.get("ffmpeg", "")),
            ("nvidia", "NVIDIA", diagnostics.get("nvidia", "")),
            ("amd", "AMD", diagnostics.get("amd", "")),
            ("intel", "Intel QSV", diagnostics.get("intel", "")),
        ]

        for route_key, label, text in tabs:
            editor = PlainTextEdit(self)
            editor.setReadOnly(True)
            editor.setPlainText(text)
            editor.setObjectName(route_key)
            self.stack.addWidget(editor)
            self.pivot.addItem(
                routeKey=route_key,
                text=label,
                onClick=lambda checked=False, w=editor: self.stack.setCurrentWidget(w),
            )

        self.pivot.setCurrentItem("ffmpeg")
        self.stack.setCurrentIndex(0)

        self.yesButton.setText("关闭")
        self.cancelButton.hide()
        self.widget.setMinimumSize(720, 480)
