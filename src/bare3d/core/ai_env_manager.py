"""Bare3D 运行时 AI 依赖挂载、显卡驱动检测与国内镜像源自动安装器。

支持双轨分发架构：
- full 离线全量版：启动时自动挂载程序同级目录 `ai_deps/` 中的 PyTorch 与 AI 依赖
- lite 基础轻量版：首次进入软件检测到缺失 AI 依赖时，按本机 NVIDIA 驱动版本自动通过国内镜像源安装到 `%LOCALAPPDATA%\\Bare3D\\ai_deps`
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QThread, Signal

from .subprocess_utils import hidden_subprocess_kwargs, terminate_process

REQUIRED_AI_PACKAGES = ("torch", "timm", "einops", "easydict")

# 国内优先镜像源配置（PyPI 通用包 + PyTorch CUDA 专用轮子源）
MIRROR_PROFILES: Dict[str, Dict[str, str]] = {
    "nju": {
        "label": "南京大学镜像（推荐 · 含 PyTorch CUDA 轮子）",
        "pypi": "https://mirrors.nju.edu.cn/pypi/web/simple",
        "pytorch_base": "https://mirrors.nju.edu.cn/pytorch/whl",
    },
    "aliyun": {
        "label": "阿里云镜像（PyPI 极速 + PyTorch 轮子）",
        "pypi": "https://mirrors.aliyun.com/pypi/simple/",
        "pytorch_base": "https://mirrors.nju.edu.cn/pytorch/whl",
    },
    "tsinghua": {
        "label": "清华大学镜像（PyPI 稳定 + PyTorch 轮子）",
        "pypi": "https://pypi.tuna.tsinghua.edu.cn/simple",
        "pytorch_base": "https://mirrors.nju.edu.cn/pytorch/whl",
    },
    "official": {
        "label": "PyTorch 官方源（海外网络直连）",
        "pypi": "https://pypi.org/simple",
        "pytorch_base": "https://download.pytorch.org/whl",
    },
}


_DLL_DIR_HANDLES: List[object] = []
_REGISTERED_DLL_DIRS: set = set()
TORCH_IMPORT_LOCK = threading.Lock()


@dataclass
class AIRuntimeStatus:
    """当前运行环境的 AI 深度推理依赖状态。"""

    torch_installed: bool = False
    torch_version: str = ""
    cuda_available: bool = False
    missing_packages: List[str] = field(default_factory=list)
    torch_import_error: str = ""
    gpu_name: str = ""
    driver_version: str = ""
    recommended_cuda_tag: str = "cpu"  # cu124 | cu121 | cu118 | cpu
    target_dir: str = ""
    build_mode: str = "dev"  # dev | lite | full

    @property
    def is_ready(self) -> bool:
        return len(self.missing_packages) == 0


def get_app_root_dir() -> str:
    """获取程序根目录（兼容 Nuitka standalone 与源码开发运行）。"""
    if getattr(sys, "frozen", False) or "__compiled__" in globals():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _get_ai_deps_base_dir() -> str:
    local_app_data = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(local_app_data, "Bare3D", "ai_deps")


def _get_active_slot_pointer_file() -> str:
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    return os.path.join(_get_ai_deps_base_dir(), f"active_{py_tag}.txt")


def get_user_ai_deps_dir() -> str:
    """返回 lite 模式下当前生效的 AI 依赖安装目录（支持版本化槽位以避免 Windows DLL 占用冲突）。"""
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    base_dir = _get_ai_deps_base_dir()
    pointer = _get_active_slot_pointer_file()
    if os.path.isfile(pointer):
        try:
            with open(pointer, "r", encoding="utf-8") as f:
                saved = f.read().strip()
            if saved and os.path.isdir(saved):
                return saved
        except OSError:
            pass
    return os.path.join(base_dir, py_tag)


def set_active_ai_deps_dir(path: str) -> None:
    """持久化当前生效的 AI 依赖槽位目录。"""
    base_dir = _get_ai_deps_base_dir()
    os.makedirs(base_dir, exist_ok=True)
    pointer = _get_active_slot_pointer_file()
    with open(pointer, "w", encoding="utf-8") as f:
        f.write(os.path.abspath(path))


def _cleanup_stale_slots(active_dir: str) -> None:
    """启动时静默清理历史失效的 pyXY / pyXY_r* 槽位目录，释放磁盘空间。"""
    base_dir = _get_ai_deps_base_dir()
    if not os.path.isdir(base_dir):
        return
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    active_norm = os.path.normcase(os.path.abspath(active_dir))
    try:
        for name in os.listdir(base_dir):
            if name != py_tag and not name.startswith(f"{py_tag}_r"):
                continue
            full = os.path.join(base_dir, name)
            if not os.path.isdir(full):
                continue
            if os.path.normcase(os.path.abspath(full)) == active_norm:
                continue
            shutil.rmtree(full, ignore_errors=True)
    except OSError:
        pass


def _is_target_dir_locked(target_dir: str) -> bool:
    """检测目标目录中的 torch DLL 是否已被当前进程锁定（Windows WinError 5 预防）。"""
    torch_dir = os.path.join(target_dir, "torch")
    if not os.path.isdir(torch_dir):
        return False
    probe_name = torch_dir + "._lock_probe"
    try:
        os.rename(torch_dir, probe_name)
        os.rename(probe_name, torch_dir)
        return False
    except OSError:
        return True


def attach_external_ai_site_packages() -> List[str]:
    """将外置 ai_deps 目录挂载到 sys.path 与 Windows DLL 搜索路径。"""
    app_root = get_app_root_dir()
    user_dir = get_user_ai_deps_dir()
    _cleanup_stale_slots(user_dir)
    candidates = [
        os.path.join(app_root, "ai_deps"),
        user_dir,
    ]
    attached: List[str] = []
    for path in candidates:
        if not path or not os.path.isdir(path):
            continue
        # 追加到 sys.path 末尾而非插入首位，防止外置依赖遮蔽 Nuitka 内置的 PySide6 / numpy / cv2
        if path not in sys.path:
            sys.path.append(path)
        attached.append(path)

        # Windows Python 3.8+ 需显式注册 torch/lib 与 nvidia/*/bin 等 DLL 目录，且必须持有返回句柄防止被 GC 立刻注销
        if os.name == "nt":
            dll_dirs: List[str] = [os.path.join(path, "torch", "lib")]
            nvidia_root = os.path.join(path, "nvidia")
            if os.path.isdir(nvidia_root):
                for sub_name in sorted(os.listdir(nvidia_root)):
                    bin_dir = os.path.join(nvidia_root, sub_name, "bin")
                    if os.path.isdir(bin_dir):
                        dll_dirs.append(bin_dir)
            cur_path = os.environ.get("PATH", "")
            for sub in dll_dirs:
                if not os.path.isdir(sub) or sub in _REGISTERED_DLL_DIRS:
                    continue
                _REGISTERED_DLL_DIRS.add(sub)
                if sub not in cur_path:
                    os.environ["PATH"] = cur_path + os.pathsep + sub if cur_path else sub
                    cur_path = os.environ["PATH"]
                if hasattr(os, "add_dll_directory"):
                    try:
                        handle = os.add_dll_directory(sub)
                        _DLL_DIR_HANDLES.append(handle)
                    except OSError:
                        pass
    return attached


def recommend_cuda_tag(driver_version: str) -> str:
    """根据 NVIDIA 驱动版本号推荐兼容性最佳的 PyTorch CUDA 轮子标签。"""
    if not driver_version:
        return "cpu"
    m = re.match(r"^\s*(\d+)", driver_version.strip())
    if not m:
        return "cpu"
    major = int(m.group(1))
    if major >= 560:
        return "cu126"
    if major >= 550:
        return "cu124"
    if major >= 530:
        return "cu121"
    if major >= 520:
        return "cu118"
    return "cpu"


def detect_nvidia_driver() -> Tuple[str, str]:
    """调用 nvidia-smi 获取首张 NVIDIA 显卡名称与驱动版本。"""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            **hidden_subprocess_kwargs(),
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            gpu_name = parts[0] if len(parts) >= 1 else ""
            drv_ver = parts[1] if len(parts) >= 2 else ""
            return gpu_name, drv_ver
    except Exception:
        pass
    return "", ""


def detect_build_mode() -> str:
    """读取打包脚本写入的 ai_mode.json，区分 dev / lite / full。"""
    import json

    marker = os.path.join(get_app_root_dir(), "ai_mode.json")
    if os.path.isfile(marker):
        try:
            with open(marker, "r", encoding="utf-8") as f:
                data = json.load(f)
            mode = str(data.get("mode", "")).lower()
            if mode in ("lite", "full"):
                return mode
        except Exception:
            pass
    return "dev"


def _is_external_torch_intact() -> bool:
    """检查外置 ai_deps 中的 torch 关键二进制文件是否完整，避免残缺目录引发原生崩溃。"""
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        return False
    torch_dir = os.path.dirname(spec.origin)
    if os.name == "nt":
        has_c_ext = any(name.startswith("_C") and name.endswith(".pyd") for name in os.listdir(torch_dir))
        has_c10 = os.path.isfile(os.path.join(torch_dir, "lib", "c10.dll"))
        return has_c_ext and has_c10
    return True


def check_ai_runtime_status() -> AIRuntimeStatus:
    """检测当前进程是否具备完整 AI 深度推理依赖。"""
    attach_external_ai_site_packages()
    missing = [pkg for pkg in REQUIRED_AI_PACKAGES if importlib.util.find_spec(pkg) is None]

    torch_installed = "torch" not in missing
    torch_version = ""
    cuda_available = False
    torch_import_error = ""
    if torch_installed:
        if not _is_external_torch_intact():
            torch_installed = False
            torch_import_error = "检测到 torch 目录文件残缺（可能上次安装被中断），需要重新安装"
            if "torch" not in missing:
                missing.insert(0, "torch")
        else:
            try:
                with TORCH_IMPORT_LOCK:
                    import torch

                    torch_version = getattr(torch, "__version__", "")
                    cuda_available = bool(torch.cuda.is_available())
            except Exception as exc:
                torch_installed = False
                torch_import_error = f"{type(exc).__name__}: {exc}"
                if "torch" not in missing:
                    missing.insert(0, "torch")

    gpu_name, driver_ver = detect_nvidia_driver()
    rec_tag = recommend_cuda_tag(driver_ver)
    return AIRuntimeStatus(
        torch_installed=torch_installed,
        torch_version=torch_version,
        cuda_available=cuda_available,
        missing_packages=missing,
        torch_import_error=torch_import_error,
        gpu_name=gpu_name,
        driver_version=driver_ver,
        recommended_cuda_tag=rec_tag,
        target_dir=get_user_ai_deps_dir(),
        build_mode=detect_build_mode(),
    )


def find_installer_command() -> Tuple[str, List[str]]:
    """查找可用于安装依赖的 uv 或 Python pip 命令。"""
    uv_exe = shutil.which("uv")
    if uv_exe:
        return "uv", [uv_exe, "pip", "install"]

    # 开发模式或非冻结环境直接用当前解释器
    if not getattr(sys, "frozen", False) and "__compiled__" not in globals():
        return "pip", [sys.executable, "-m", "pip", "install"]

    # 打包环境下查找同级内嵌 python 或系统 python
    app_root = get_app_root_dir()
    bundled_py = os.path.join(app_root, "python", "python.exe")
    if os.path.isfile(bundled_py):
        return "pip", [bundled_py, "-m", "pip", "install"]

    sys_py = shutil.which("python") or shutil.which("python3")
    if sys_py:
        return "pip", [sys_py, "-m", "pip", "install"]

    return "", []


class AIRuntimeInstallerWorker(QThread):
    """后台通过国内镜像源安装缺失的 PyTorch 与 AI 推理依赖到独立目录。"""

    log_line = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(
        self,
        cuda_tag: str,
        mirror_key: str = "nju",
        target_dir: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.cuda_tag = cuda_tag or "cpu"
        self.mirror_key = mirror_key if mirror_key in MIRROR_PROFILES else "nju"
        self.target_dir = target_dir or get_user_ai_deps_dir()
        self.actual_install_dir: str = self.target_dir
        self.needs_restart: bool = False
        self._cancelled = False
        self._proc: Optional[subprocess.Popen] = None

    def stop(self) -> None:
        self._cancelled = True
        proc = self._proc
        if proc is not None:
            threading.Thread(target=terminate_process, args=(proc,), daemon=True).start()

    def _run_pip(self, cmd: List[str]) -> int:
        self.log_line.emit(f"执行命令: {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **hidden_subprocess_kwargs(),
        )
        self._proc = proc
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    if self._cancelled:
                        break
                    s = line.strip()
                    if s:
                        self.log_line.emit(s)
            rc = proc.poll()
            if rc is None:
                rc = proc.wait()
            return rc
        finally:
            if self._proc is proc:
                self._proc = None

    def run(self) -> None:
        tool_kind, base_cmd = find_installer_command()
        if not base_cmd:
            self.finished_signal.emit(
                False,
                "未找到可用的 pip 或 uv 安装器。请先安装 Python 3.11/3.12（或改用离线全量安装包）。",
            )
            return

        # 若目标目录已存在 torch 且被当前进程锁定（Windows c10.dll 占用），自动切换至全新版本化槽位目录
        install_dir = self.target_dir
        torch_already_loaded = "torch" in sys.modules
        if torch_already_loaded or _is_target_dir_locked(install_dir):
            py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
            install_dir = os.path.join(_get_ai_deps_base_dir(), f"{py_tag}_r{int(time.time())}")
            self.needs_restart = True
            self.log_line.emit(f"检测到旧版 torch DLL 正被占用，已自动切换至隔离目录进行全新安装: {install_dir}")
        self.actual_install_dir = install_dir

        os.makedirs(install_dir, exist_ok=True)
        mirror = MIRROR_PROFILES[self.mirror_key]
        pypi_url = mirror["pypi"]
        torch_index = f"{mirror['pytorch_base']}/{self.cuda_tag}"

        try:
            # 第 1 步：严格仅从 PyTorch 专用轮子源安装 torch + torchvision（禁止 --extra-index-url 混入 PyPI CPU 版覆盖 CUDA 轮子）
            self.log_line.emit(f"目标安装目录: {install_dir}")
            self.log_line.emit(f"步骤 1/3：安装 PyTorch + Torchvision ({self.cuda_tag}) · 镜像源: {torch_index}")

            torch_cmd = [
                *base_cmd,
                "--target",
                install_dir,
                "--upgrade",
                "torch",
                "torchvision",
                "--index-url",
                torch_index,
            ]
            rc = self._run_pip(torch_cmd)
            if self._cancelled:
                self.finished_signal.emit(False, "用户已取消安装")
                return

            if rc != 0 and self.mirror_key != "official":
                fallback_index = f"https://download.pytorch.org/whl/{self.cuda_tag}"
                self.log_line.emit(f"镜像源拉取 PyTorch 失败，自动回退官方源: {fallback_index}")
                torch_cmd_fb = [
                    *base_cmd,
                    "--target",
                    install_dir,
                    "--upgrade",
                    "torch",
                    "torchvision",
                    "--index-url",
                    fallback_index,
                ]
                rc = self._run_pip(torch_cmd_fb)
                if self._cancelled:
                    self.finished_signal.emit(False, "用户已取消安装")
                    return

            if rc != 0:
                self.finished_signal.emit(False, f"PyTorch ({self.cuda_tag}) 安装失败，请检查网络连接或切换镜像源")
                return

            # 第 2 步：安装不含 torch 依赖的纯 Python / 轻量推理辅助包
            self.log_line.emit(f"步骤 2/3：安装推理辅助依赖 (huggingface-hub, pyyaml, safetensors, einops, easydict) · 镜像源: {pypi_url}")
            deps_cmd = [
                *base_cmd,
                "--target",
                install_dir,
                "--upgrade",
                "huggingface-hub",
                "pyyaml",
                "safetensors",
                "einops",
                "easydict",
                "-i",
                pypi_url,
            ]
            rc2 = self._run_pip(deps_cmd)
            if self._cancelled:
                self.finished_signal.emit(False, "用户已取消安装")
                return
            if rc2 != 0:
                self.finished_signal.emit(False, "AI 推理辅助依赖安装失败，请查看日志")
                return

            # 第 3 步：以 --no-deps 安装 timm，彻底防止 pip --target 从 PyPI 拉取 CPU 版 torch 覆盖第 1 步的 CUDA 轮子
            self.log_line.emit(f"步骤 3/3：安装 timm（保护已安装的 PyTorch {self.cuda_tag}）")
            timm_cmd = [
                *base_cmd,
                "--target",
                install_dir,
                "--no-deps",
                "--upgrade",
                "timm",
                "-i",
                pypi_url,
            ]
            rc3 = self._run_pip(timm_cmd)
            if self._cancelled:
                self.finished_signal.emit(False, "用户已取消安装")
                return
            if rc3 != 0:
                self.finished_signal.emit(False, "timm 安装失败，请查看日志")
                return

            set_active_ai_deps_dir(install_dir)
            if not self.needs_restart:
                attach_external_ai_site_packages()
                self.finished_signal.emit(True, f"AI 深度推理环境（{self.cuda_tag}）安装完成，现在即可使用深度图版 3D 功能")
            else:
                self.finished_signal.emit(
                    True,
                    f"AI 深度推理环境（{self.cuda_tag}）已安装至新隔离目录，请重启 Bare3D 使新环境生效",
                )
        except Exception as exc:
            self.finished_signal.emit(False, f"安装过程发生异常: {exc}")
