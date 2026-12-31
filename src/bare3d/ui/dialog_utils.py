"""原生文件对话框父窗口辅助：避免 Windows 上把 Fluent 子控件提升为原生 QWidgetWindow。"""

from __future__ import annotations

import sys
from typing import Optional

from PySide6.QtWidgets import QWidget


def native_dialog_parent(widget: QWidget) -> Optional[QWidget]:
    """返回原生 QFileDialog 使用的父窗口。

    Windows 上 Qt 原生对话框会以当前活动顶层窗口作为 owner；若显式传入子控件作为 parent，
    Qt 会把 Fluent 页面、滚动区等子控件提升为原生 QWidgetWindow，造成界面重影与退出时的
    External WM_DESTROY 警告。
    """
    if sys.platform == "win32":
        return None
    return widget.window()
