"""跨平台子进程辅助工具：Windows 隐藏控制台窗口与安全终止进程树。"""

from __future__ import annotations

import platform
import subprocess
from typing import Any, Dict, Optional


def hidden_subprocess_kwargs() -> Dict[str, Any]:
    """返回隐藏子进程控制台窗口的 subprocess 关键字参数。"""
    if platform.system() != "Windows":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": startupinfo,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }


def terminate_process(proc: Optional[subprocess.Popen]) -> None:
    """安全终止正在运行的子进程及其子进程树。"""
    if proc is None or proc.poll() is not None:
        return
    try:
        if platform.system() == "Windows":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **hidden_subprocess_kwargs(),
            )
        else:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:
        pass
