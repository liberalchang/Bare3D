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
    """安全且非阻塞地终止正在运行的子进程及其子进程树。"""
    if proc is None or proc.poll() is not None:
        return
    # 先关闭标准流以解除阻塞读写
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
    try:
        # 优先直接调用 OS 级 kill（毫秒级立即终止，不会阻塞 UI）
        proc.kill()
    except Exception:
        pass
    try:
        if platform.system() == "Windows" and proc.poll() is None:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                **hidden_subprocess_kwargs(),
            )
        else:
            proc.wait(timeout=1.5)
    except Exception:
        pass
