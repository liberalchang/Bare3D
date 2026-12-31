"""Bare3D 应用入口：初始化高分屏支持、Fluent 主题并启动主窗口。"""

from __future__ import annotations

import faulthandler
import os
import sys
import traceback

_CRASH_LOG_HANDLE = None


def _install_crash_logger() -> None:
    """启用 faulthandler 与未捕获异常落盘，便于排查打包后的原生崩溃。"""
    global _CRASH_LOG_HANDLE
    try:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        log_dir = os.path.join(base, "Bare3D")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "crash.log")
        _CRASH_LOG_HANDLE = open(log_path, "a", encoding="utf-8", buffering=1)
        faulthandler.enable(file=_CRASH_LOG_HANDLE, all_threads=True)

        def _excepthook(exc_type, exc_value, exc_tb):
            if _CRASH_LOG_HANDLE is not None:
                _CRASH_LOG_HANDLE.write("\n=== Unhandled Exception ===\n")
                traceback.print_exception(exc_type, exc_value, exc_tb, file=_CRASH_LOG_HANDLE)
                _CRASH_LOG_HANDLE.flush()
            sys.__excepthook__(exc_type, exc_value, exc_tb)

        sys.excepthook = _excepthook
    except Exception:
        pass


_install_crash_logger()

from bare3d.core.ai_env_manager import attach_external_ai_site_packages

# 挂载外置 AI 依赖目录（追加至 sys.path 末尾，不遮蔽内置 PySide6 / numpy / cv2）
attach_external_ai_site_packages()

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication
from fluentkit import Theme, setTheme, setThemeColor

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
    if "--self-test" in sys.argv:
        from bare3d.self_test import run_self_test

        idx = sys.argv.index("--self-test")
        out_path = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else ""
        return run_self_test(out_path)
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
