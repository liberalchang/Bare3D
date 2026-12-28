"""Bare3D 应用入口：初始化高分屏支持、Fluent 主题并启动主窗口。"""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from qfluentwidgets import Theme, setTheme, setThemeColor

from bare3d.config import ConfigManager
from bare3d.ui import Bare3DMainWindow


def _apply_initial_theme(mode: str, color: str) -> None:
    if mode == "light":
        setTheme(Theme.LIGHT)
    elif mode == "dark":
        setTheme(Theme.DARK)
    else:
        setTheme(Theme.AUTO)
    if color:
        setThemeColor(color)


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)

    config_manager = ConfigManager()
    _apply_initial_theme(
        config_manager.config.theme_mode,
        config_manager.config.theme_color,
    )

    window = Bare3DMainWindow(config_manager)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
