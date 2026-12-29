"""Bare3D 应用入口：初始化高分屏支持、Fluent 主题并启动主窗口。"""

from __future__ import annotations

import sys

from bare3d.core.ai_env_manager import attach_external_ai_site_packages

# 优先挂载外置 AI 依赖目录（full 离线版同级 ai_deps/ 或 lite 版自动安装目录）
attach_external_ai_site_packages()

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication
from qfluentwidgets import Theme, setTheme, setThemeColor

from bare3d.config import ConfigManager
from bare3d.resources import apply_windows_taskbar_icon, get_app_icon
from bare3d.ui import Bare3DMainWindow


def _set_windows_app_user_model_id() -> None:
    """设置 Windows AppUserModelID，确保任务栏独立显示 Bare3D 图标而非通用 Python 图标。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Bare3D.Studio.App.2")
    except Exception:
        pass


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
    _set_windows_app_user_model_id()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setWindowIcon(get_app_icon())

    config_manager = ConfigManager()
    _apply_initial_theme(
        config_manager.config.theme_mode,
        config_manager.config.theme_color,
    )

    window = Bare3DMainWindow(config_manager)
    window.show()
    apply_windows_taskbar_icon(window)
    QTimer.singleShot(0, lambda: apply_windows_taskbar_icon(window))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
