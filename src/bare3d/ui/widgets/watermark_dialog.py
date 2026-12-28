"""基于 Fluent MessageBoxBase 的底部水印预览弹窗。"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from qfluentwidgets import BodyLabel, CaptionLabel, ImageLabel, MessageBoxBase, SubtitleLabel

from bare3d.resources import get_watermark_pixmap


class WatermarkPreviewDialog(MessageBoxBase):
    """预览即将叠加在视频底部的标记水印图片。"""

    def __init__(self, custom_path: str = "", scale: float = 1.0, parent=None) -> None:
        super().__init__(parent)
        self.titleLabel = SubtitleLabel("底部标记水印预览", self)

        if custom_path and os.path.exists(custom_path):
            pixmap = QPixmap(custom_path)
            source_desc = f"来源：自定义图片 ({os.path.basename(custom_path)})"
        else:
            pixmap = get_watermark_pixmap()
            source_desc = "来源：内置默认水印 (mark.png)"

        self.descLabel = BodyLabel(f"{source_desc}  ·  当前缩放倍数：{scale:.2f}x", self)
        self.hintLabel = CaptionLabel("水印将居中叠加在视频底部上方 10px 处。", self)

        self.imageLabel = ImageLabel(self)
        if not pixmap.isNull():
            target_w = max(24, min(360, int(pixmap.width() * scale)))
            target_h = max(24, min(240, int(pixmap.height() * scale)))
            scaled = pixmap.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.imageLabel.setPixmap(scaled)
        self.imageLabel.setAlignment(Qt.AlignCenter)

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.descLabel)
        self.viewLayout.addWidget(self.hintLabel)
        self.viewLayout.addWidget(self.imageLabel, alignment=Qt.AlignCenter)

        self.yesButton.setText("知道了")
        self.cancelButton.hide()
        self.widget.setMinimumWidth(420)
