"""内置应用图标 (SVG) 与默认底部水印图片 (PNG)。"""

from __future__ import annotations

import base64
from PySide6.QtGui import QIcon, QPixmap

_APP_ICON_SVG_B64 = (
    "PD94bWwgdmVyc2lvbj0iMS4wIiBzdGFuZGFsb25lPSJubyI/PjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIg"
    "Imh0dHA6Ly93d3cudzMub3JnL0dyYXBoaWNzL1NWRy8xLjEvRFREL3N2ZzExLmR0ZCI+PHN2ZyB0PSIxNzQyNDQyMTIxMTk1IiBjbGFzcz0iaWNv"
    "biIgdmlld0JveD0iMCAwIDEwMjQgMTAyNCIgdmVyc2lvbj0iMS4xIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHAtaWQ9IjI3"
    "NDkiIHhtbG5zOnhsaW5rPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5L3hsaW5rIiB3aWR0aD0iMjAwIiBoZWlnaHQ9IjIwMCI+PHBhdGggZD0iTTEw"
    "MTkuOTUzNDkzIDYzNS40NDg4ODljLTcuMTY4IDIzLjM4MTMzMy0yMC40OCA0Mi4yNjg0NDQtMzUuODQgNTcuODU2LTE1LjM2IDE1LjUzMDY2Ny0z"
    "Mi43MTExMTEgMjguODQyNjY3LTUxLjE0MzExMSA0MS4xMzA2NjctNzMuNjcxMTExIDQ3Ljg0MzU1Ni0xNTguNjYzMTExIDc0LjQ2NzU1Ni0yMzQu"
    "MzgyMjIyIDkyLjI3Mzc3N2ExMTg5LjU0NjY2NyAxMTg5LjU0NjY2NyAwIDAgMS05MS4wNzkxMTEgMTUuNTg3NTU2di0xMTkuMDExNTU2YzIzLjU1"
    "MiAwIDUwLjExOTExMSAwIDc3Ljc2NzExMS0yLjIxODY2NiA3MC41OTkxMTEtNC40MzczMzMgMTUyLjUxOTExMS0xNS41ODc1NTYgMjIxLjEyNzEx"
    "MS00My4zNDkzMzQgMzMuNzM1MTExLTE0LjQ0OTc3OCA2NS40NzkxMTEtMzMuMzkzNzc4IDc4Ljc5MTExMS01OC45MzY4ODlhNTQuOTU0NjY3IDU0"
    "Ljk1NDY2NyAwIDAgMCA1LjEyLTQwLjA0OTc3NyAxMTEuODQzNTU2IDExMS44NDM1NTYgMCAwIDAtMTkuNTY5Nzc4LTM2LjY5MzMzNCAyNTUuNDMx"
    "MTExIDI1NS40MzExMTEgMCAwIDAtNDguMDE0MjIyLTQ0LjQ4NzExMWMtMTMuMzEyLTguODE3Nzc4LTIwLjQ4LTEzLjMxMi0yMC40OC0xMy4zMTJz"
    "OC4xOTIgMi4yMTg2NjcgMjIuNTI4IDguOTMxNTU2YzE0LjMzNiA2LjY1NiAzNS44NCAxNS41MzA2NjcgNTguMzExMTExIDM0LjQ3NDY2NiAxMS4y"
    "NjQgOC44MTc3NzggMjMuNTUyIDIxLjEwNTc3OCAzMi43NjggNDIuMjExNTU2IDkuMjE2IDE3LjgwNjIyMiAxMS4yNjQgNDMuNDA2MjIyIDQuMDk2"
    "IDY1LjU5Mjg4OXogbS0zNjYuMTkzNzc3LTEwMi42ODQ0NDVoLTExNy43NlYxMjEuNzk5MTExaDExMy4zMjI2NjZjMTI2LjEyMjY2NyAwIDIwNC4y"
    "ODggNjQuOTY3MTExIDIwNC4yODggMjAzLjc3NiAwIDEzOC4yOTY4ODktNzguMTY1MzMzIDIwNy4xODkzMzMtMTk5Ljg1MDY2NiAyMDcuMTg5MzMz"
    "eiBtLTkuNTAwNDQ1LTM0NS40MjkzMzNoLTI1LjY1Njg4OXYyNzkuMzI0NDQ1aDI1LjY1Njg4OWM3Ny4wODQ0NDQgMCAxMjUuMDQxNzc4LTQxLjA3"
    "Mzc3OCAxMjUuMDQxNzc4LTE0MS4wODQ0NDUgMC0xMDAuNDY1Nzc4LTQ3Ljk1NzMzMy0xMzguMjQtMTI1LjA0MTc3OC0xMzguMjR6TTM5Ny43MDI4"
    "MjcgODM4Ljk0MDQ0NGMtMjQuMDY0LTMuNTI3MTExLTQ3Ljk1NzMzMy03Ljk2NDQ0NC03MS42OC0xMy4zMTItNzUuNzE5MTExLTE3Ljc0OTMzMy0x"
    "NjAuNzExMTExLTQ0LjQ4NzExMS0yMzQuMzgyMjIzLTkyLjI3Mzc3N2EyNzAuNzkxMTExIDI3MC43OTExMTEgMCAwIDEtNTAuMTE5MTExLTQxLjEz"
    "MDY2N2MtMTUuNDE2ODg5LTE2LjcyNTMzMy0yOS42OTYtMzUuNjEyNDQ0LTM2Ljg2NC01Ny44NTZhOTQuODMzNzc4IDk0LjgzMzc3OCAwIDAgMSAz"
    "LjEyODg4OS02NS41OTI4ODljOC4xMzUxMTEtMTcuODA2MjIyIDIwLjQyMzExMS0zMC4wMzczMzMgMzEuNjg3MTExLTQwLjA0OTc3OCAyMy40OTUx"
    "MTEtMTguODg3MTExIDQ0LjAzMi0yNy44MTg2NjcgNTguMzY4LTM0LjQ3NDY2NmExNTcuMDEzMzMzIDE1Ny4wMTMzMzMgMCAwIDEgMjIuNDcxMTEx"
    "LTguODc0NjY3cy04LjE5MiA0LjQzNzMzMy0yMC40OCAxMy4zMTJjLTEzLjI1NTExMSAxMC4wMTI0NDQtMzEuNzQ0IDIzLjM4MTMzMy00OC4wNzEx"
    "MTEgNDQuNTQ0YTkyLjI3Mzc3OCA5Mi4yNzM3NzggMCAwIDAtMTguNDg4ODg5IDM2LjYzNjQ0NCA1MC4wNjIyMjIgNTAuMDYyMjIyIDAgMCAwIDUu"
    "MTIgNDAuMDQ5Nzc4YzE0LjMzNiAyNC40MDUzMzMgNDYuMDggNDQuNDg3MTExIDc5LjgxNTExMiA1Ny43OTkxMTEgNjguNjA4IDI3LjgxODY2NyAx"
    "NTAuNDcxMTExIDM3LjgzMTExMSAyMjEuMTI3MTExIDQyLjI2ODQ0NSAyMC40OCAxLjEzNzc3OCAzOS44NzkxMTEgMi4yNzU1NTYgNTguMzExMTEx"
    "IDIuMjc1NTU1VjY2MS4wNDg4ODlsMTMzLjA2MzExMSAxMjQuNTI5Nzc4LTEzMy4wMDYyMjIgMTI0LjU4NjY2NnYtNzEuMjI0ODg5eiBtNTYuNzE4"
    "MjIyLTQxNy43OTJjMCA3NS40OTE1NTYtNjYuMzg5MzMzIDExOS4zNTI4ODktMTQ1LjEyMzU1NiAxMTkuMzUyODg5LTY1LjMwODQ0NCAwLTEwOS4z"
    "OTczMzMtMjQuNDA1MzMzLTEzOC40MTA2NjYtNTcuMTczMzMzbDM4LjUxMzc3Ny01MS42NTUxMTFjMjQuNTc2IDIzLjg5MzMzMyA1NC42NzAyMjIg"
    "NDIuMjExNTU2IDkyLjEwMzExMiA0Mi4yMTE1NTUgNDEuODcwMjIyIDAgNzAuMzE0NjY3LTIwLjUzNjg4OSA3MC4zMTQ2NjYtNTcuMjMwMjIyIDAt"
    "NDAuNTA0ODg5LTI0LjAwNzExMS02NS40NzkxMTEtMTEzLjg5MTU1NS02NS40NzkxMTFWMjkyLjI5NTExMWM3NS45NDY2NjcgMCAxMDAuNDY1Nzc4"
    "LTI2LjExMiAxMDAuNDY1Nzc3LTYyLjc0ODQ0NCAwLTMyLjI1Ni0yMC4wODE3NzgtNTEuMTQzMTExLTU1LjIzOTExMS01MS42NTUxMTEtMjkuNTgy"
    "MjIyIDAuNTEyLTUzLjU4OTMzMyAxNC4zOTI4ODktNzguMTY1MzMzIDM2LjYzNjQ0NGwtNDEuODEzMzMzLTUwLjAwNTMzM2MzNS42NjkzMzMtMzEu"
    "MDYxMzMzIDc1LjMyMDg4OS01MC41MTczMzMgMTIzLjkwNC01MC41MTczMzQgNzkuODE1MTExIDAgMTMzLjk3MzMzMyAzOC44NTUxMTEgMTMzLjk3"
    "MzMzMyAxMDkuMzk3MzM0IDAgNDQuNDMwMjIyLTI1LjA4OCA3Ni42MjkzMzMtNjkuMjMzNzc4IDkzLjg2NjY2NnYyLjc4NzU1NmM0Ni44NzY0NDQg"
    "MTIuNzQzMTExIDgyLjYwMjY2NyA0Ny4yMTc3NzggODIuNjAyNjY3IDEwMS4wOTE1NTV6IiBmaWxsPSIjMTI5NmRiIiBwLWlkPSIyNzUwIj48L3Bh"
    "dGg+PC9zdmc+"
)

_WATERMARK_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAB4AAAAeCAYAAAA7MK6iAAAAAXNSR0IArs4c6QAAAARnQU1BAACxjwv8YQUAAAAJcEhZcwAAEnQAABJ0Ad5mH3gA"
    "AAgSSURBVEhLvVdrUJTnFf5YLhrugux+e4Nvl10gC4KXCF5ivARkrKMBNFHQxDhxzA/bmYzNTP3h2Nq0+VFHbSdmJoM/2mmZNskYR2dKR2EvsHIR"
    "2QWBvciqZIKTAIamI0mEvXzv2+cskNKyNmmm7Zk5893ePc85533OOe8K/4n4MzIktULxkzhB6MFjH9QN7U8QhL+cTU9v4Dk5qbTuvyKTWVnpw0rl"
    "6/fVakevRjOui4/neL1If52VNf1Ap/vYI4p/8oriDrz7/uJXKo/6NJqRe3l53Gs0cqfBENEkJsYEPiOKYZ/JJHsNBu7T67lHrW4bys3diG/fXbyZ"
    "mXl+UWwhQBcAOyVpps1kCl0vKopoliyJCfx2Xp7cW1QUbjcag10Gw8yAJPEhnS5yW5J+ge/fLt5ly4qRqlE/PO+GAbvRGHJYLJH2Z56Rr61bJ2uW"
    "Lo0J/EuLhfVs2CDbS0sjLWZz2Gk0zvQYDKF7ubm8z2B43+FwgApPkBFRzPOJ4oNBgDoRpb2gIGJfvVq2w2D7c8/JLVBdcnJM4LfLyljP1q2yfdMm"
    "2VZRIZOz5HRPfv70XaS+32z+PdYtlg8FIR7EcNAeEWhrYWHEunZt1JBj82bZWV0tO2prmZSZGQWKB8kUCgUX4uKiz2c3bWK9NTWyHeAOOGiDs7aS"
    "kog1Pz90E5mjyAcKCt6Igi0Un1J5/D72pQOLriFVtvLyKKh9yxa5bfduNvjaa+zqgQNMv3w5T3rqKZ6SksKXIu0Jc2R7c8MGNnT0KOvat4/Zq6pm"
    "wTdulFsA3oZ975OksEev/9q1Zk3RLCLEl5aWPaDRjN0yGmUbPLStWTMLSpHW1bHeI0fYqaoqZobXWqjJZOIGZEYURZ6ens4Tk5J4QkICrzKZ2J/3"
    "72eugweZDeB2gDvWr5dtTz8duYGA7oCsQ3l5TXOwgnBHpTrhw0uHJAWttDfwlNLb9sIL7BYiPVRezlIRqaW0lFdXV/O6ujr+g507eUVFBZeQpYyM"
    "DB4PYJjiOty/v3cv60F2HM8/Hw3ASoFQyiUpNKDVznjKyy1RYI9G4+rPz+dWkyncCvbaKNrt2+W+w4fZD5HChLQ0XrZqFa+vr+enTp3i58+f56dP"
    "n+YNBw5E36sQeTJIR/tO4LngQQuAnXv2MMoaBWJDQDfA9AACHDAYTguBrKyqfp3uS6QiRB+JwbS468UX2R+Q5pTUVK4BKylSAr1y9SofHBjgfqiz"
    "uZm/deIEKyos5Em034g6bo5s+1esYC44TgFEo161KrqNqGven5vrFPwqVeNtvT5IhW9dsSJif/ZZmVLkOnSI1RUXcwHkMZvNvLa2lp87d47fHx7m"
    "PBLhPBjkfHKSP/Z6WUtjI5N0uijoPHAq9v3KSy+xG6gECiRaYmZzyGUwhIe02hHBq1R+4pakx1RzNtSsA97d2LFDtjc0MD1SFo9OZQSRtiPixnff"
    "5ezRIy5PT/MQro/HxvgXHg8L9vezxpMn2XxpzetPN29mbthxoDKIZO3obCitINj9UPCoVJMuAFMaqG4JuAuk+mNNDVuCaBPgObGX9vLSxYss/Omn"
    "bHpigj8eH+dfj47yKb+fT3Z3s8DlyywP6xYCHwQZ3S+/zKi2qa5bid1UWhrNXwWfWj3RK0nTxDo7AaMEugH62127WBwahAKESUPJqNRqfumdd9hX"
    "iHDq7l3+1cgInwoE+KOhIf55Zyd70NzMylBmC4H3Wizc/corzL5tW7SmW2cJNguMPf4bins2YtCegG+Djb8DcAKxFOlLQtQKEOfnx46xaZeLfe5y"
    "8SmPh08NDvIv3G4+6XSy/qYmlgUHFwLvLijggwDuppqmToaI0aCC/VFgpdLZq9fPOOBJJ0qpE0R4Cww0oB7px0SW+TKhBuL94AP2JVI73tHBECl/"
    "2N7OphHx8fp6thCUNAEZ26rTsSbsby+2sAN7jMkVQrP6TBjOzn5zGKz2ms3B98zmSEVW1iIDpNG+jGs5ppDtwgU2cf06m2xtZfc++oidfPVVNv89"
    "li6F4w0aDWvGaB2mma3V+oRPsrM110VxbF9GBlPE+FEsTULa15eUsO3oaP9KqH+n6sRE9it0wB61+hKeBSElLu7K/Mf/h5oSEw/jGpVKaMxF/wMd"
    "g2ZAv5E26KKFtD9HS0vZG0hr5hNOH/O6TZLYucpKtk4UY/IEp1OepFAcx/0/yUpoGPrNwi3Ll7MmtDr3rl2yC03/Mnr3j9auZevRHg3LlnE9mF+i"
    "VPI9RUX8QnU1u4lx6EaP70T5/MxikXMxtxfaU8TFDZoEYQnuF8mPyasitMkzWm24Z/XqSDfqmuYqHQg6du6UXRj0nWiDVlxb0Ys7UEbUFl11dXIb"
    "1SvKkXrBLdTttcLC8JHs7HDGLONDyYJQNgsTQ15PTv6ND/XqR0N3UlNBt7HSaYSGBzlAhtGJCMQJbauslKO9GO9pCkWPPCtXylacYrrN5pmA2cyu"
    "5uSEKuLj98xBPFnuqdVn7mJuujGjHeg0Nhix4ghjp1mNkyYZd8CRqDM0a/FsJ+fKyiI2ROmAw12YvT4cjVGzU1M6Xc2c6W+XgFLZ4NFqR4cxmXBS"
    "lOncRAYpEjuyQKdIW3FxhGZ4C8DoENGenx8kwD4A+pG1gFrdfl+pLJ0z+d0lkJqaM6xSncX8fOinAzoy0A2F8VAntGNO8RzuARhFSNvk1Wi8Hvzt"
    "mTPz/eXjnBwR57Jjd7TaD9HgB+HIZ/iXMNGn040PzF5H+9Tqm8OieBH/s2oDT2DuP0QQ/g7JUB2pU3pFegAAAABJRU5ErkJggg=="
)


def get_app_icon_path() -> str:
    """返回内置多分辨率 Windows 图标 (.ico) 绝对路径（兼容源码与 Nuitka 打包目录）。"""
    import os
    import sys

    local_ico = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bare3d.ico")
    if os.path.isfile(local_ico):
        return local_ico
    exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    for cand in (
        os.path.join(exe_dir, "bare3d", "resources", "bare3d.ico"),
        os.path.join(exe_dir, "bare3d.ico"),
    ):
        if os.path.isfile(cand):
            return cand
    return local_ico


_WIN_HICON_REFS: list = []


def apply_windows_taskbar_icon(window) -> bool:
    """通过 Win32 WM_SETICON 直接为无边框 FluentWindow 的原生 HWND 设置大/小图标（修复 Windows 11 任务栏默认图标）。"""
    import os
    import sys

    if sys.platform != "win32":
        return False

    ico_path = get_app_icon_path()
    if not os.path.isfile(ico_path):
        return False

    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.LoadImageW.argtypes = [
            wintypes.HINSTANCE,
            wintypes.LPCWSTR,
            wintypes.UINT,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        user32.LoadImageW.restype = wintypes.HANDLE

        user32.SendMessageW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.SendMessageW.restype = ctypes.c_ssize_t

        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        LR_DEFAULTSIZE = 0x0040
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1

        hwnd = int(window.winId())
        hicon_big = user32.LoadImageW(None, ico_path, IMAGE_ICON, 48, 48, LR_LOADFROMFILE)
        if not hicon_big:
            hicon_big = user32.LoadImageW(None, ico_path, IMAGE_ICON, 0, 0, LR_LOADFROMFILE | LR_DEFAULTSIZE)
        hicon_small = user32.LoadImageW(None, ico_path, IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        if not hicon_small:
            hicon_small = hicon_big

        if hicon_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
            _WIN_HICON_REFS.append(hicon_big)
        if hicon_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
            _WIN_HICON_REFS.append(hicon_small)
        return bool(hicon_big or hicon_small)
    except Exception:
        return False


def get_app_icon() -> QIcon:
    """返回应用主图标（优先加载多分辨率 .ico 以优化 Windows 任务栏与高分屏显示，缺失时回退 SVG）。"""
    import os

    ico_path = get_app_icon_path()
    if os.path.isfile(ico_path):
        icon = QIcon(ico_path)
        if not icon.isNull():
            return icon
    pixmap = QPixmap()
    pixmap.loadFromData(base64.b64decode(_APP_ICON_SVG_B64))
    return QIcon(pixmap)


def get_watermark_bytes() -> bytes:
    """返回内置默认水印 PNG 二进制数据。"""
    return base64.b64decode(_WATERMARK_PNG_B64)


def get_watermark_pixmap() -> QPixmap:
    """返回内置默认水印 QPixmap。"""
    pixmap = QPixmap()
    pixmap.loadFromData(get_watermark_bytes())
    return pixmap
