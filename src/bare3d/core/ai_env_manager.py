"""Bare3D 运行时 AI 依赖挂载、健康校验、显卡驱动检测与安全暂存安装器。

支持双轨分发架构：
- full 离线全量版：启动时自动挂载程序同级目录 `ai_deps/` 中的 PyTorch 与 AI 依赖
- lite 基础轻量版：启动先本地严格校验，健康时零安装零下载；缺失或损坏时按本机驱动匹配版本，
  通过安全暂存目录 + 真实导入验证 + 原子切换指针的方式增量补装或修复到 `%LOCALAPPDATA%\\Bare3D\\ai_deps`。
"""

from __future__ import annotations

import csv
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PySide6.QtCore import QThread, Signal

from .subprocess_utils import hidden_subprocess_kwargs, terminate_process

REQUIRED_AI_PACKAGES: Tuple[str, ...] = ("torch", "torchvision", "timm", "einops", "easydict")
AUX_AI_PACKAGES: Tuple[str, ...] = ("huggingface_hub", "yaml", "safetensors", "einops", "easydict")

# import 名 -> pip 包名映射
PACKAGE_PIP_NAMES: Dict[str, str] = {
    "torch": "torch",
    "torchvision": "torchvision",
    "timm": "timm",
    "huggingface_hub": "huggingface-hub",
    "yaml": "pyyaml",
    "safetensors": "safetensors",
    "einops": "einops",
    "easydict": "easydict",
}

# 由 Bare3D（Nuitka）内置的包：若打包环境中其子模块缺失，应归类为打包缺失而非重装 PyTorch
BUNDLED_APP_PACKAGES: Tuple[str, ...] = (
    "PIL",
    "numpy",
    "cv2",
    "PySide6",
    "qfluentwidgets",
    "shiboken6",
    "bare3d",
)

# 错误分类常量
ERROR_HEALTHY = "healthy"
ERROR_MISSING_DEPS = "missing_deps"
ERROR_CORRUPTED_TORCH = "corrupted_torch"
ERROR_PACKAGING_MISSING_MODULE = "packaging_missing_module"
ERROR_ABI_MISMATCH = "abi_mismatch"
ERROR_INSTALLER_UNAVAILABLE = "installer_unavailable"
ERROR_DLL_OR_PERMISSION = "dll_or_permission"
ERROR_IMPORT_ERROR = "import_error"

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
_REGISTERED_DLL_DIRS: set[str] = set()
TORCH_IMPORT_LOCK = threading.Lock()
_IN_PROCESS_INSTALL_LOCK = threading.Lock()

# 暂存目录安全清理阈值（超过 6 小时的遗留暂存目录才允许清理）
_STALE_STAGING_AGE_SECONDS = 6 * 3600

# 日志脱敏正则
_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^/\s:@]+):([^/\s@]+)@")
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:token|access_token|api_key|apikey|key|password|passwd|secret|sig|signature)=)([^&\s'\"]+)",
    re.IGNORECASE,
)
_AUTH_HEADER_RE = re.compile(
    r"((?:authorization|proxy-authorization)\s*[:=]\s*(?:basic|bearer)?\s*)([^\s'\",;]+)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"\b(Bearer\s+)([A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE)
_MISSING_MOD_RE = re.compile(r"No module named ['\"]([^'\"]+)['\"]")
_CP_ABI_RE = re.compile(r"\.cp(\d{2,3})(?:t?)-", re.IGNORECASE)
_SLOT_PY_RE = re.compile(r"^py(\d{2,3})(?:_r\d+(?:_[a-zA-Z0-9]+)?)?$")


@dataclass
class AIRuntimeStatus:
    """当前运行环境的 AI 深度推理依赖状态。"""

    torch_installed: bool = False
    torch_version: str = ""
    torchvision_installed: bool = False
    torchvision_version: str = ""
    cuda_available: bool = False
    missing_packages: List[str] = field(default_factory=list)
    broken_packages: List[str] = field(default_factory=list)
    cascading_packages: List[str] = field(default_factory=list)
    missing_builtin_modules: List[str] = field(default_factory=list)
    missing_aux_packages: List[str] = field(default_factory=list)
    torch_import_error: str = ""
    error_kind: str = ERROR_HEALTHY
    diagnostic_hint: str = ""
    torch_record_missing_count: int = 0
    installer_available: bool = True
    installer_error: str = ""
    needs_torch_install: bool = False
    gpu_name: str = ""
    driver_version: str = ""
    recommended_cuda_tag: str = "cpu"  # cu126 | cu124 | cu121 | cu118 | cpu
    target_dir: str = ""
    build_mode: str = "dev"  # dev | lite | full

    @property
    def is_ready(self) -> bool:
        return (
            len(self.missing_packages) == 0
            and len(self.broken_packages) == 0
            and self.error_kind == ERROR_HEALTHY
        )

    @property
    def can_auto_repair(self) -> bool:
        return self.error_kind in (ERROR_MISSING_DEPS, ERROR_CORRUPTED_TORCH, ERROR_ABI_MISMATCH)


@dataclass
class InstallPlan:
    """根据当前环境健康检查结果计算的最小增量安装计划。"""

    mode: str  # "none" | "blocked" | "incremental_aux" | "repair_torch" | "full_torch"
    install_torch: bool = False
    aux_packages: List[str] = field(default_factory=list)
    install_timm: bool = False
    reason: str = ""
    summary: str = ""


def _is_packaged() -> bool:
    return bool(getattr(sys, "frozen", False) or "__compiled__" in globals())


def get_python_tag(version_tuple: Optional[Tuple[int, int]] = None) -> str:
    if version_tuple is None:
        return f"py{sys.version_info.major}{sys.version_info.minor}"
    return f"py{version_tuple[0]}{version_tuple[1]}"


def get_app_root_dir() -> str:
    """获取程序根目录（兼容 Nuitka standalone 与源码开发运行）。"""
    if _is_packaged():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _get_bare3d_data_dir() -> str:
    local_app_data = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(local_app_data, "Bare3D")


def _get_ai_deps_base_dir() -> str:
    return os.path.join(_get_bare3d_data_dir(), "ai_deps")


def get_ai_install_logs_dir() -> str:
    return os.path.join(_get_bare3d_data_dir(), "logs")


def _get_active_slot_pointer_file() -> str:
    return os.path.join(_get_ai_deps_base_dir(), f"active_{get_python_tag()}.txt")


def _get_install_lock_file() -> str:
    return os.path.join(_get_ai_deps_base_dir(), f"install_{get_python_tag()}.lock")


def redact_log_line(line: str) -> str:
    """脱敏日志中的认证信息、代理密码与 URL Token，保留真实报错内容。"""
    if not line:
        return line
    s = _URL_CRED_RE.sub(r"\1***:***@", line)
    s = _QUERY_SECRET_RE.sub(r"\1***", s)
    s = _AUTH_HEADER_RE.sub(r"\1***", s)
    s = _BEARER_RE.sub(r"\1***", s)
    return s


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _is_staging_dir_name(name: str) -> bool:
    return "_staging_" in name


def get_user_ai_deps_dir() -> str:
    """返回 lite 模式下当前生效的 AI 依赖安装目录（忽略暂存目录）。"""
    py_tag = get_python_tag()
    base_dir = _get_ai_deps_base_dir()
    pointer = _get_active_slot_pointer_file()
    if os.path.isfile(pointer):
        try:
            with open(pointer, "r", encoding="utf-8") as f:
                saved = f.read().strip()
            if saved and not _is_staging_dir_name(os.path.basename(saved)) and os.path.isdir(saved):
                return os.path.abspath(saved)
        except OSError:
            pass
    return os.path.join(base_dir, py_tag)


def set_active_ai_deps_dir(path: str) -> None:
    """原子写入当前生效的 AI 依赖槽位指针文件（临时文件 + os.replace）。"""
    base_dir = _get_ai_deps_base_dir()
    os.makedirs(base_dir, exist_ok=True)
    pointer = _get_active_slot_pointer_file()
    tmp_path = f"{pointer}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
    target_abs = os.path.abspath(path)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(target_abs)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, pointer)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            process_query_limited = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(process_query_limited, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259  # STILL_ACTIVE
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _is_install_lock_held() -> bool:
    lock_file = _get_install_lock_file()
    if not os.path.isfile(lock_file):
        return False
    try:
        with open(lock_file, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw:
            return False
        data = json.loads(raw)
        pid = int(data.get("pid", 0))
        ts = float(data.get("timestamp", 0.0))
        if pid == os.getpid():
            return True
        if _is_pid_alive(pid):
            return True
        # 已退出的残留锁，若超过 30 秒则视为过期
        if time.time() - ts < 30.0:
            return True
        return False
    except Exception:
        try:
            age = time.time() - os.path.getmtime(lock_file)
            return age < 120.0
        except OSError:
            return False


class _InstallFileLock:
    """跨进程/跨线程安装锁，避免并发安装与清理破坏同一目录。"""

    def __init__(self) -> None:
        self.lock_file = _get_install_lock_file()
        self._acquired_in_proc = False
        self._acquired_file = False

    def acquire(self) -> bool:
        if not _IN_PROCESS_INSTALL_LOCK.acquire(blocking=False):
            return False
        self._acquired_in_proc = True
        try:
            os.makedirs(os.path.dirname(self.lock_file), exist_ok=True)
            if _is_install_lock_held():
                _IN_PROCESS_INSTALL_LOCK.release()
                self._acquired_in_proc = False
                return False
            payload = json.dumps({"pid": os.getpid(), "timestamp": time.time()})
            with open(self.lock_file, "w", encoding="utf-8") as f:
                f.write(payload)
            self._acquired_file = True
            return True
        except OSError:
            if self._acquired_in_proc:
                _IN_PROCESS_INSTALL_LOCK.release()
                self._acquired_in_proc = False
            return False

    def release(self) -> None:
        if self._acquired_file:
            try:
                if os.path.isfile(self.lock_file):
                    os.remove(self.lock_file)
            except OSError:
                pass
            self._acquired_file = False
        if self._acquired_in_proc:
            _IN_PROCESS_INSTALL_LOCK.release()
            self._acquired_in_proc = False


def cleanup_stale_slots(active_dir: str = "") -> List[str]:
    """显式清理历史失效槽位与过期暂存目录；严禁在 attach 时调用或误删活动/在用目录。"""
    base_dir = _get_ai_deps_base_dir()
    if not os.path.isdir(base_dir):
        return []
    if _is_install_lock_held():
        return []

    py_tag = get_python_tag()
    effective_active = active_dir or get_user_ai_deps_dir()
    # 仅在当前活动目录确实存在时才清理旧槽位，避免丢失唯一可用回退
    active_exists = bool(effective_active and os.path.isdir(effective_active))
    protected = {_norm_path(p) for p in sys.path if p}
    if effective_active:
        protected.add(_norm_path(effective_active))

    removed: List[str] = []
    now = time.time()
    try:
        for name in os.listdir(base_dir):
            full = os.path.join(base_dir, name)
            if not os.path.isdir(full):
                continue
            full_norm = _norm_path(full)
            if full_norm in protected:
                continue

            if name.startswith(f"{py_tag}_staging_"):
                try:
                    age = now - os.path.getmtime(full)
                except OSError:
                    continue
                if age < _STALE_STAGING_AGE_SECONDS:
                    continue
                shutil.rmtree(full, ignore_errors=True)
                if not os.path.exists(full):
                    removed.append(full)
                continue

            if not active_exists:
                continue
            if name != py_tag and not name.startswith(f"{py_tag}_r"):
                continue
            shutil.rmtree(full, ignore_errors=True)
            if not os.path.exists(full):
                removed.append(full)
    except OSError:
        pass
    return removed


def _is_target_dir_locked(target_dir: str) -> bool:
    """检测目标目录中的 torch DLL 是否已被当前进程或其他进程锁定。"""
    torch_dir = os.path.join(target_dir, "torch")
    if not os.path.isdir(torch_dir):
        return False
    probe_name = f"{torch_dir}._lock_probe_{os.getpid()}"
    try:
        os.rename(torch_dir, probe_name)
        os.rename(probe_name, torch_dir)
        return False
    except OSError:
        return True


def _register_windows_dll_dirs(path: str) -> None:
    if os.name != "nt":
        return
    dll_dirs: List[str] = [os.path.join(path, "torch", "lib")]
    nvidia_root = os.path.join(path, "nvidia")
    if os.path.isdir(nvidia_root):
        try:
            for sub_name in sorted(os.listdir(nvidia_root)):
                bin_dir = os.path.join(nvidia_root, sub_name, "bin")
                if os.path.isdir(bin_dir):
                    dll_dirs.append(bin_dir)
        except OSError:
            pass
    cur_path = os.environ.get("PATH", "")
    for sub in dll_dirs:
        if not os.path.isdir(sub):
            continue
        sub_norm = _norm_path(sub)
        if sub_norm in _REGISTERED_DLL_DIRS:
            continue
        _REGISTERED_DLL_DIRS.add(sub_norm)
        if sub not in cur_path:
            os.environ["PATH"] = cur_path + os.pathsep + sub if cur_path else sub
            cur_path = os.environ["PATH"]
        if hasattr(os, "add_dll_directory"):
            try:
                handle = os.add_dll_directory(sub)
                _DLL_DIR_HANDLES.append(handle)
            except OSError:
                pass


def attach_external_ai_site_packages(extra_paths: Optional[Sequence[str]] = None) -> List[str]:
    """将外置 ai_deps 目录挂载到 sys.path 末尾与 Windows DLL 搜索路径（不做任何删除操作）。"""
    app_root = get_app_root_dir()
    bundled_ai = os.path.join(app_root, "ai_deps")
    user_dir = get_user_ai_deps_dir()
    mode = detect_build_mode()

    candidates: List[str] = []
    if extra_paths:
        candidates.extend(extra_paths)
    if mode == "full":
        candidates.append(bundled_ai)
        if os.path.isdir(user_dir):
            candidates.append(user_dir)
    else:
        candidates.append(bundled_ai)
        candidates.append(user_dir)

    attached: List[str] = []
    seen_norm = {_norm_path(p) for p in sys.path if p}
    for path in candidates:
        if not path or not os.path.isdir(path):
            continue
        abs_path = os.path.abspath(path)
        norm = _norm_path(abs_path)
        # 追加到 sys.path 末尾而非插入首位，防止外置依赖遮蔽 Nuitka 内置的 PySide6 / numpy / cv2 / PIL
        if norm not in seen_norm:
            sys.path.append(abs_path)
            seen_norm.add(norm)
        if abs_path not in attached:
            attached.append(abs_path)
        _register_windows_dll_dirs(abs_path)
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


def _is_external_ai_path(path: Optional[str]) -> bool:
    if not path:
        return False
    norm = _norm_path(path)
    base_norm = _norm_path(_get_ai_deps_base_dir())
    bundled_norm = _norm_path(os.path.join(get_app_root_dir(), "ai_deps"))
    return norm.startswith(base_norm) or norm.startswith(bundled_norm)


def _find_package_root_in_dir(pkg_name: str, deps_dir: str) -> Optional[str]:
    pkg_dir = os.path.join(deps_dir, pkg_name)
    if os.path.isdir(pkg_dir):
        return pkg_dir
    pkg_py = os.path.join(deps_dir, f"{pkg_name}.py")
    if os.path.isfile(pkg_py):
        return pkg_py
    return None


def _get_active_external_deps_dir() -> str:
    mode = detect_build_mode()
    bundled_ai = os.path.join(get_app_root_dir(), "ai_deps")
    if mode == "full" and os.path.isdir(bundled_ai):
        return bundled_ai
    user_dir = get_user_ai_deps_dir()
    if os.path.isdir(user_dir):
        return user_dir
    if os.path.isdir(bundled_ai):
        return bundled_ai
    return user_dir


def detect_external_abi_mismatch(deps_dir: str, expected_version: Optional[Tuple[int, int]] = None) -> Tuple[bool, str]:
    """检测外置 ai_deps 目录中的原生扩展或槽位名是否与当前 Python ABI 不匹配。"""
    if not deps_dir or not os.path.isdir(deps_dir):
        return False, ""
    maj, minor = expected_version if expected_version is not None else (sys.version_info.major, sys.version_info.minor)
    expected_cp = f"cp{maj}{minor}"
    expected_py = f"{maj}{minor}"

    # 1. 检查槽位目录名中的 Python 版本标记（如 py312 vs py313）
    folder_name = os.path.basename(os.path.normpath(deps_dir))
    m_slot = _SLOT_PY_RE.match(folder_name)
    if m_slot and m_slot.group(1) != expected_py:
        return True, f"外置依赖目录 {folder_name} 对应 Python {m_slot.group(1)}，与当前运行环境 Python {maj}.{minor} 不匹配"

    # 2. 检查 torch / torchvision 中的原生扩展 ABI 后缀（*.cpXY-*.pyd）
    for pkg in ("torch", "torchvision"):
        pkg_dir = os.path.join(deps_dir, pkg)
        if not os.path.isdir(pkg_dir):
            continue
        try:
            for entry in os.listdir(pkg_dir):
                low = entry.lower()
                if not low.endswith(".pyd"):
                    continue
                m_abi = _CP_ABI_RE.search(entry)
                if m_abi:
                    found_cp = f"cp{m_abi.group(1)}"
                    if found_cp.lower() != expected_cp.lower():
                        return (
                            True,
                            f"{pkg} 原生扩展 {entry} 为 {found_cp} ABI，与当前 Bare3D 运行环境 ({expected_cp}) 不匹配",
                        )
        except OSError:
            pass
    return False, ""


def _find_best_dist_info(pkg_name: str, deps_dir: str) -> Optional[str]:
    norm_pkg = re.sub(r"[-_.]+", "_", PACKAGE_PIP_NAMES.get(pkg_name, pkg_name)).lower()
    if not os.path.isdir(deps_dir):
        return None
    candidates: List[Tuple[float, str]] = []
    try:
        for entry in os.listdir(deps_dir):
            if not entry.endswith(".dist-info"):
                continue
            full = os.path.join(deps_dir, entry)
            if not os.path.isdir(full):
                continue
            dist_prefix = entry[:-10].split("-", 1)[0]
            if re.sub(r"[-_.]+", "_", dist_prefix).lower() == norm_pkg:
                try:
                    mtime = os.path.getmtime(full)
                except OSError:
                    mtime = 0.0
                candidates.append((mtime, full))
    except OSError:
        return None
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _file_exists(path: str) -> bool:
    """兼容 Windows 长路径（MAX_PATH >= 260）的文件存在性检查。"""
    if os.path.isfile(path):
        return True
    if os.name == "nt":
        abs_p = os.path.abspath(path)
        if not abs_p.startswith("\\\\?\\") and len(abs_p) >= 248:
            if abs_p.startswith("\\\\"):
                lp = "\\\\?\\UNC\\" + abs_p[2:]
            else:
                lp = "\\\\?\\" + abs_p
            try:
                return os.path.isfile(lp)
            except OSError:
                return False
    return False


def check_package_record_integrity(
    pkg_name: str,
    deps_dir: str,
    max_samples: int = 8,
) -> Tuple[int, int, List[str]]:
    """校验 dist-info/RECORD 中记录的关键文件（.py/.pyd/.dll/.so）是否真实存在。"""
    dist_info = _find_best_dist_info(pkg_name, deps_dir)
    if not dist_info:
        return 0, 0, []
    record_path = os.path.join(dist_info, "RECORD")
    if not os.path.isfile(record_path):
        return 0, 0, []

    checked = 0
    missing = 0
    samples: List[str] = []
    try:
        with open(record_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                rel = row[0].strip().replace("\\", "/")
                if not rel or rel.startswith("../") or "/__pycache__/" in rel:
                    continue
                low = rel.lower()
                if not low.endswith((".py", ".pyd", ".dll", ".so")):
                    continue
                # 忽略测试文件或可选头文件
                if low.endswith(".pyi"):
                    continue
                checked += 1
                full = os.path.join(deps_dir, *rel.split("/"))
                if not _file_exists(full):
                    missing += 1
                    if len(samples) < max_samples:
                        samples.append(rel)
    except OSError:
        return checked, missing, samples
    return checked, missing, samples


def _check_torch_binary_files(torch_dir: str) -> Tuple[bool, str]:
    if not os.path.isdir(torch_dir):
        return False, "torch 目录不存在"
    if os.name == "nt":
        try:
            entries = os.listdir(torch_dir)
        except OSError as exc:
            return False, f"无法读取 torch 目录: {exc}"
        has_c_ext = any(name.startswith("_C") and name.endswith(".pyd") for name in entries)
        has_c10 = os.path.isfile(os.path.join(torch_dir, "lib", "c10.dll"))
        if not has_c_ext or not has_c10:
            missing_parts = []
            if not has_c_ext:
                missing_parts.append("_C*.pyd")
            if not has_c10:
                missing_parts.append("lib/c10.dll")
            return False, f"torch 关键二进制文件缺失: {', '.join(missing_parts)}"
    # 检查最常在残缺安装中缺失的 Python 子模块
    for rel in ("__init__.py", "amp/autocast_mode.py", "nn/__init__.py", "cuda/__init__.py"):
        if not os.path.isfile(os.path.join(torch_dir, *rel.split("/"))):
            return False, f"torch 关键源码文件缺失: torch/{rel}"
    return True, ""


def _is_external_torch_intact(deps_dir: Optional[str] = None) -> bool:
    """检查 torch 关键二进制与源码文件是否完整（兼容 hardware.py 等现有调用方）。"""
    if deps_dir:
        torch_dir = os.path.join(deps_dir, "torch")
        if os.path.isdir(torch_dir):
            ok, _ = _check_torch_binary_files(torch_dir)
            if not ok:
                return False
            _, missing_cnt, _ = check_package_record_integrity("torch", deps_dir, max_samples=3)
            return missing_cnt == 0
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        return False
    torch_dir = os.path.dirname(spec.origin)
    ok, _ = _check_torch_binary_files(torch_dir)
    if not ok:
        return False
    if _is_external_ai_path(torch_dir):
        parent_dir = os.path.dirname(torch_dir)
        _, missing_cnt, _ = check_package_record_integrity("torch", parent_dir, max_samples=3)
        return missing_cnt == 0
    return True


def _extract_missing_module_name(exc: BaseException) -> str:
    if isinstance(exc, ModuleNotFoundError) and getattr(exc, "name", None):
        return str(exc.name)
    m = _MISSING_MOD_RE.search(str(exc))
    if m:
        return m.group(1)
    return ""


def _is_builtin_or_bundled_module(mod_name: str, is_packaged_env: bool) -> bool:
    if not mod_name:
        return False
    top = mod_name.split(".", 1)[0]
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    if top in stdlib_names:
        return True
    if top in BUNDLED_APP_PACKAGES:
        # 打包环境下内置包子模块缺失（如 PIL.ImageDraw）属于打包缺陷，不是 PyTorch 安装问题
        if is_packaged_env or "." in mod_name:
            return True
    return False


def _is_dll_or_permission_exception(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    keywords = (
        "dll load failed",
        "winerror 126",
        "winerror 127",
        "winerror 193",
        "winerror 5",
        "winerror 32",
        "permission denied",
        "access is denied",
        "c10.dll",
        "shm.dll",
        "fbgemm.dll",
        "torch_cpu.dll",
        "torch_cuda.dll",
    )
    return isinstance(exc, PermissionError) or any(k in msg for k in keywords)


def _classify_import_exception(exc: BaseException, target_pkg: str, is_packaged_env: bool) -> Tuple[str, str]:
    """区分缺失内置/打包模块、torch 文件损坏、DLL/权限问题与普通导入错误。"""
    missing_mod = _extract_missing_module_name(exc)
    if missing_mod:
        if _is_builtin_or_bundled_module(missing_mod, is_packaged_env):
            return ERROR_PACKAGING_MISSING_MODULE, missing_mod
        top = missing_mod.split(".", 1)[0]
        if top in ("torch", "torchvision"):
            return ERROR_CORRUPTED_TORCH, missing_mod
    if _is_dll_or_permission_exception(exc):
        return ERROR_DLL_OR_PERMISSION, missing_mod
    if target_pkg in ("torch", "torchvision") and "cannot import name" in str(exc).lower():
        return ERROR_CORRUPTED_TORCH, missing_mod
    return ERROR_IMPORT_ERROR, missing_mod


def _purge_new_modules_on_failure(before_keys: set[str], pkg_name: str) -> None:
    prefix = f"{pkg_name}."
    for key in list(sys.modules.keys()):
        if key not in before_keys and (key == pkg_name or key.startswith(prefix)):
            sys.modules.pop(key, None)


def _safe_import_package(pkg_name: str) -> Tuple[Optional[object], Optional[BaseException]]:
    before = set(sys.modules.keys())
    try:
        mod = __import__(pkg_name)
        return mod, None
    except Exception as exc:
        _purge_new_modules_on_failure(before, pkg_name)
        return None, exc


def _is_windows_store_stub(path: str) -> bool:
    if os.name != "nt" or not path:
        return False
    low = path.replace("/", "\\").lower()
    return "\\microsoft\\windowsapps\\" in low


def _probe_python_candidate(py_cmd: List[str], expected_version: Tuple[int, int]) -> Tuple[bool, str, str]:
    """验证候选 Python 解释器版本 ABI 与 pip 可用性。

    返回: (ok, version_str, reason)
    """
    code = (
        "import importlib.util, json, sys; "
        "print(json.dumps({'major': sys.version_info.major, 'minor': sys.version_info.minor, "
        "'pip': importlib.util.find_spec('pip') is not None}))"
    )
    try:
        res = subprocess.run(
            [*py_cmd, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            **hidden_subprocess_kwargs(),
        )
    except Exception as exc:
        return False, "", f"无法执行 {py_cmd[0]}: {exc}"
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip().splitlines()
        return False, "", err[-1] if err else f"退出码 {res.returncode}"
    for line in reversed(res.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                info = json.loads(line)
                maj = int(info.get("major", -1))
                min_ = int(info.get("minor", -1))
                has_pip = bool(info.get("pip", False))
                ver_str = f"{maj}.{min_}"
                if (maj, min_) != expected_version:
                    return False, ver_str, f"Python 版本不匹配（检测到 {ver_str}，需要 {expected_version[0]}.{expected_version[1]}）"
                if not has_pip:
                    return False, ver_str, f"Python {ver_str} 未安装 pip 模块"
                return True, ver_str, ""
            except Exception:
                continue
    return False, "", "解释器探测输出无法解析"


def _iter_python_candidates(expected_version: Tuple[int, int]) -> List[List[str]]:
    maj, min_ = expected_version
    candidates: List[List[str]] = []
    seen: set[str] = set()

    def _add(cmd: List[str]) -> None:
        key = " ".join(cmd).lower()
        if key not in seen:
            seen.add(key)
            candidates.append(cmd)

    if not _is_packaged():
        _add([sys.executable])
    else:
        app_root = get_app_root_dir()
        bundled_py = os.path.join(app_root, "python", "python.exe")
        if os.path.isfile(bundled_py):
            _add([bundled_py])
        # Windows py launcher 最精确匹配版本
        if os.name == "nt":
            py_launcher = shutil.which("py")
            if py_launcher and not _is_windows_store_stub(py_launcher):
                _add([py_launcher, f"-{maj}.{min_}"])
        for name in ("python", "python3"):
            found = shutil.which(name)
            if found and not _is_windows_store_stub(found):
                _add([found])
        if os.name == "nt":
            local_app_data = os.environ.get("LOCALAPPDATA", "")
            common_paths = [
                os.path.join(local_app_data, "Programs", "Python", f"Python{maj}{min_}", "python.exe"),
                rf"C:\Program Files\Python{maj}{min_}\python.exe",
                rf"C:\Python{maj}{min_}\python.exe",
            ]
            for path in common_paths:
                if path and os.path.isfile(path):
                    _add([path])
    return candidates


def find_installer_command_with_reason(
    expected_python_version: Optional[Tuple[int, int]] = None,
) -> Tuple[str, List[str], str, Optional[List[str]]]:
    """查找与当前 Bare3D Python ABI 匹配的 uv / pip 安装命令。

    返回: (tool_kind, install_base_cmd, error_reason, verify_python_cmd)
    """
    exp_ver = expected_python_version or (sys.version_info.major, sys.version_info.minor)
    maj, min_ = exp_ver
    mismatch_reasons: List[str] = []
    matching_py_cmd: Optional[List[str]] = None
    matching_py_exe: Optional[str] = None

    for cand in _iter_python_candidates(exp_ver):
        ok, ver_str, reason = _probe_python_candidate(cand, exp_ver)
        if ok:
            matching_py_cmd = cand
            # 若是 py -3.13 启动器，获取真实可执行文件路径供 uv --python 使用
            if os.path.basename(cand[0]).lower() == "py.exe" or cand[0].lower() == "py":
                try:
                    res = subprocess.run(
                        [*cand, "-c", "import sys; print(sys.executable)"],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=4,
                        **hidden_subprocess_kwargs(),
                    )
                    if res.returncode == 0 and res.stdout.strip():
                        matching_py_exe = res.stdout.strip().splitlines()[-1]
                except Exception:
                    matching_py_exe = cand[0]
            else:
                matching_py_exe = cand[0]
            break
        if reason:
            mismatch_reasons.append(f"{' '.join(cand)}: {reason}")

    uv_exe = shutil.which("uv")
    if uv_exe and not _is_windows_store_stub(uv_exe):
        if matching_py_exe:
            return "uv", [uv_exe, "pip", "install", "--python", matching_py_exe], "", matching_py_cmd
        return (
            "uv",
            [uv_exe, "pip", "install", "--python-version", f"{maj}.{min_}"],
            "",
            None,
        )

    if matching_py_cmd is not None:
        return "pip", [*matching_py_cmd, "-m", "pip", "install"], "", matching_py_cmd

    if mismatch_reasons:
        detail = "；".join(mismatch_reasons[:3])
        return (
            "",
            [],
            f"未找到与当前 Bare3D (Python {maj}.{min_}) 匹配的 pip/uv 安装器（{detail}）。"
            f"请安装 Python {maj}.{min_}（勾选 pip）或改用 full 离线全量版。",
            None,
        )
    return (
        "",
        [],
        f"未找到可用的 Python {maj}.{min_} pip 或 uv 安装器。请先安装 Python {maj}.{min_}（勾选 Add to PATH 与 pip），或改用 full 离线全量版。",
        None,
    )


def find_installer_command() -> Tuple[str, List[str]]:
    """兼容旧接口：返回 (tool_kind, base_cmd)。"""
    tool_kind, base_cmd, _, _ = find_installer_command_with_reason()
    return tool_kind, base_cmd


def check_ai_runtime_status(
    probe_installer: bool = True,
    verify_record: Optional[bool] = None,
) -> AIRuntimeStatus:
    """检测当前进程是否具备完整可用的 AI 深度推理依赖。

    - 健康时零安装、零下载、零外部安装器子进程开销。
    - 准确区分：健康、纯缺失小包、torch/torchvision 残缺损坏、打包内置模块缺失、ABI 错配、DLL/权限错误、安装器不可用。
    - CPU 版无 CUDA 可正常就绪。
    """
    attach_external_ai_site_packages()
    is_packaged_env = _is_packaged()
    build_mode = detect_build_mode()
    target_dir = _get_active_external_deps_dir() if build_mode == "full" else get_user_ai_deps_dir()
    gpu_name, driver_ver = detect_nvidia_driver()
    rec_tag = recommend_cuda_tag(driver_ver)

    def _finalize_installer_info(st: AIRuntimeStatus) -> AIRuntimeStatus:
        if probe_installer and not st.is_ready and st.error_kind in (
            ERROR_MISSING_DEPS,
            ERROR_CORRUPTED_TORCH,
            ERROR_ABI_MISMATCH,
        ):
            _, base_cmd, err_reason, _ = find_installer_command_with_reason()
            st.installer_available = bool(base_cmd)
            st.installer_error = err_reason
            if not st.installer_available and st.error_kind == ERROR_MISSING_DEPS:
                st.error_kind = ERROR_INSTALLER_UNAVAILABLE
                st.diagnostic_hint = err_reason
        return st

    # 1. 优先检查外置 ai_deps 的 Python ABI 是否匹配（避免错配时陷入重装循环）
    check_deps_dir = _get_active_external_deps_dir()
    if os.path.isdir(check_deps_dir):
        abi_bad, abi_detail = detect_external_abi_mismatch(check_deps_dir)
        if abi_bad:
            return _finalize_installer_info(
                AIRuntimeStatus(
                    missing_packages=list(REQUIRED_AI_PACKAGES),
                    torch_import_error=abi_detail,
                    error_kind=ERROR_ABI_MISMATCH,
                    diagnostic_hint=f"{abi_detail}。请使用与 Bare3D 同版本的 Python 重新安装隔离环境，或使用离线全量版。",
                    needs_torch_install=True,
                    gpu_name=gpu_name,
                    driver_version=driver_ver,
                    recommended_cuda_tag=rec_tag,
                    target_dir=target_dir,
                    build_mode=build_mode,
                )
            )

    missing: List[str] = []
    broken: List[str] = []
    cascading: List[str] = []
    missing_builtin: List[str] = []
    missing_aux: List[str] = []

    torch_installed = False
    torch_version = ""
    torchvision_installed = False
    torchvision_version = ""
    cuda_available = False
    torch_import_error = ""
    error_kind = ERROR_HEALTHY
    diagnostic_hint = ""
    torch_record_missing = 0
    needs_torch_install = False

    # 2. 检查包是否存在
    specs: Dict[str, object] = {}
    for pkg in REQUIRED_AI_PACKAGES:
        spec = importlib.util.find_spec(pkg)
        specs[pkg] = spec
        if spec is None:
            missing.append(pkg)

    # 3. 校验 torch（文件完整性 + RECORD + 实际导入 + 最小 CPU 张量与 amp 检查）
    torch_spec = specs.get("torch")
    if torch_spec is not None:
        torch_origin = getattr(torch_spec, "origin", "") or ""
        torch_dir = os.path.dirname(torch_origin) if torch_origin else ""
        torch_is_external = _is_external_ai_path(torch_dir)
        do_record = verify_record if verify_record is not None else torch_is_external

        bin_ok, bin_err = _check_torch_binary_files(torch_dir) if torch_dir else (True, "")
        rec_missing = 0
        rec_samples: List[str] = []
        if do_record and torch_dir:
            _, rec_missing, rec_samples = check_package_record_integrity("torch", os.path.dirname(torch_dir))
            torch_record_missing = rec_missing

        if not bin_ok or rec_missing > 0:
            broken.append("torch")
            needs_torch_install = True
            error_kind = ERROR_CORRUPTED_TORCH
            if rec_missing > 0:
                sample_str = "、".join(rec_samples[:3])
                torch_import_error = f"torch 安装清单缺失 {rec_missing} 个文件（示例：{sample_str}）"
            else:
                torch_import_error = bin_err
            diagnostic_hint = (
                "检测到 PyTorch 目录文件残缺（可能因上次安装中断或磁盘异常）。"
                "修复将在独立暂存目录安装并验证通过后才切换，不会破坏当前目录。"
            )
        else:
            with TORCH_IMPORT_LOCK:
                torch_mod, exc = _safe_import_package("torch")
            if exc is not None or torch_mod is None:
                kind, missing_mod = _classify_import_exception(exc or ImportError("torch 导入失败"), "torch", is_packaged_env)
                torch_import_error = f"{type(exc).__name__}: {exc}"
                if kind == ERROR_PACKAGING_MISSING_MODULE:
                    error_kind = ERROR_PACKAGING_MISSING_MODULE
                    if missing_mod and missing_mod not in missing_builtin:
                        missing_builtin.append(missing_mod)
                    needs_torch_install = False
                    diagnostic_hint = (
                        f"缺少程序内置模块 {missing_mod or '未知模块'}，这属于 Bare3D 打包缺失问题，"
                        "重新下载/安装 PyTorch 无法解决。请更新或重新构建包含完整内置模块的 Bare3D 安装包。"
                    )
                elif kind == ERROR_DLL_OR_PERMISSION:
                    error_kind = ERROR_DLL_OR_PERMISSION
                    broken.append("torch")
                    needs_torch_install = False
                    diagnostic_hint = (
                        "PyTorch 动态链接库 (DLL) 加载失败或权限受限。请检查是否安装 VC++ 运行库、"
                        "杀毒软件是否拦截，或关闭占用后重试。"
                    )
                else:
                    error_kind = ERROR_CORRUPTED_TORCH
                    broken.append("torch")
                    needs_torch_install = True
                    diagnostic_hint = f"PyTorch 导入异常：{torch_import_error}。可尝试在隔离暂存目录重新修复安装。"
            else:
                # 实际可用性冒烟检查：torch.amp.autocast + torch.nn + 最小 CPU 运算（不强制要求 CUDA）
                try:
                    torch_version = str(getattr(torch_mod, "__version__", ""))
                    cuda_available = bool(torch_mod.cuda.is_available())
                    _ = torch_mod.amp.autocast
                    _ = torch_mod.nn.Module
                    _ = float(torch_mod.zeros(1).add_(1).item())
                    torch_installed = True
                except Exception as exc:
                    kind, missing_mod = _classify_import_exception(exc, "torch", is_packaged_env)
                    torch_import_error = f"{type(exc).__name__}: {exc}"
                    if kind == ERROR_PACKAGING_MISSING_MODULE:
                        error_kind = ERROR_PACKAGING_MISSING_MODULE
                        if missing_mod and missing_mod not in missing_builtin:
                            missing_builtin.append(missing_mod)
                        needs_torch_install = False
                        diagnostic_hint = (
                            f"PyTorch 运行时缺少程序内置模块 {missing_mod or '未知模块'}，重新安装 PyTorch 无法解决。"
                        )
                    else:
                        broken.append("torch")
                        needs_torch_install = True
                        error_kind = ERROR_CORRUPTED_TORCH
                        diagnostic_hint = f"PyTorch 核心功能校验失败：{torch_import_error}。"
    else:
        needs_torch_install = True

    # 4. 校验 torchvision（只有 torch 正常时才区分独立损坏与连带失败）
    tv_spec = specs.get("torchvision")
    if tv_spec is not None:
        if not torch_installed:
            if error_kind != ERROR_PACKAGING_MISSING_MODULE:
                cascading.append("torchvision")
        else:
            tv_origin = getattr(tv_spec, "origin", "") or ""
            tv_dir = os.path.dirname(tv_origin) if tv_origin else ""
            do_record_tv = verify_record if verify_record is not None else _is_external_ai_path(tv_dir)
            tv_rec_missing = 0
            if do_record_tv and tv_dir:
                _, tv_rec_missing, _ = check_package_record_integrity("torchvision", os.path.dirname(tv_dir))
            if tv_rec_missing > 0:
                broken.append("torchvision")
                needs_torch_install = True
                if error_kind == ERROR_HEALTHY:
                    error_kind = ERROR_CORRUPTED_TORCH
                    torch_import_error = f"torchvision 安装清单缺失 {tv_rec_missing} 个文件"
                    diagnostic_hint = "检测到 torchvision 文件残缺，需要匹配当前 PyTorch 后端修复安装。"
            else:
                tv_mod, exc = _safe_import_package("torchvision")
                if exc is not None or tv_mod is None:
                    kind, missing_mod = _classify_import_exception(
                        exc or ImportError("torchvision 导入失败"), "torchvision", is_packaged_env
                    )
                    if kind == ERROR_PACKAGING_MISSING_MODULE:
                        error_kind = ERROR_PACKAGING_MISSING_MODULE
                        if missing_mod and missing_mod not in missing_builtin:
                            missing_builtin.append(missing_mod)
                        diagnostic_hint = (
                            f"torchvision 依赖的程序内置模块 {missing_mod or '未知模块'} 缺失，属于 Bare3D 打包缺失问题，无需重装 PyTorch。"
                        )
                    elif kind == ERROR_DLL_OR_PERMISSION:
                        broken.append("torchvision")
                        if error_kind == ERROR_HEALTHY:
                            error_kind = ERROR_DLL_OR_PERMISSION
                            torch_import_error = f"{type(exc).__name__}: {exc}"
                            diagnostic_hint = "torchvision DLL 加载失败，请检查与当前 PyTorch 版本及运行库兼容性。"
                    else:
                        broken.append("torchvision")
                        needs_torch_install = True
                        if error_kind == ERROR_HEALTHY:
                            error_kind = ERROR_CORRUPTED_TORCH
                            torch_import_error = f"{type(exc).__name__}: {exc}"
                            diagnostic_hint = f"torchvision 导入失败：{torch_import_error}。"
                else:
                    torchvision_installed = True
                    torchvision_version = str(getattr(tv_mod, "__version__", ""))
    else:
        needs_torch_install = True

    # 5. 校验 timm / einops / easydict 实际可用性
    for pkg in ("timm", "einops", "easydict"):
        if specs.get(pkg) is None:
            continue
        if pkg == "timm" and (not torch_installed or not torchvision_installed):
            if error_kind != ERROR_PACKAGING_MISSING_MODULE:
                cascading.append(pkg)
            continue
        mod, exc = _safe_import_package(pkg)
        if exc is not None or mod is None:
            kind, missing_mod = _classify_import_exception(exc or ImportError(f"{pkg} 导入失败"), pkg, is_packaged_env)
            if kind == ERROR_PACKAGING_MISSING_MODULE:
                error_kind = ERROR_PACKAGING_MISSING_MODULE
                if missing_mod and missing_mod not in missing_builtin:
                    missing_builtin.append(missing_mod)
                needs_torch_install = False
                if not torch_import_error:
                    torch_import_error = f"{type(exc).__name__}: {exc}"
                diagnostic_hint = (
                    f"导入 {pkg} 时缺少程序内置模块 {missing_mod or '未知模块'}，属于 Bare3D 打包缺失问题，无需重装 PyTorch。"
                )
            else:
                broken.append(pkg)
                if not torch_import_error:
                    torch_import_error = f"{pkg}: {type(exc).__name__}: {exc}"
                if error_kind == ERROR_HEALTHY:
                    error_kind = ERROR_MISSING_DEPS
                    diagnostic_hint = f"依赖 {pkg} 导入异常（{type(exc).__name__}: {exc}），将仅增量修复该依赖，不重装 PyTorch。"

    # 6. 检查纯 Python 辅助依赖是否缺失（用于增量补装）
    for aux in ("huggingface_hub", "yaml", "safetensors"):
        if importlib.util.find_spec(aux) is None:
            missing_aux.append(aux)

    # 7. 汇总最终状态分类
    if error_kind == ERROR_PACKAGING_MISSING_MODULE:
        # 打包内置模块缺失：绝不引导用户重装 PyTorch
        needs_torch_install = False
    elif error_kind == ERROR_HEALTHY:
        if missing:
            error_kind = ERROR_MISSING_DEPS
            if not needs_torch_install and torch_installed and torchvision_installed:
                diagnostic_hint = (
                    f"PyTorch {torch_version} 与 torchvision {torchvision_version} 均正常，"
                    f"仅需增量补装：{'、'.join(missing)}（不会重新下载或覆盖 PyTorch）。"
                )
            else:
                diagnostic_hint = "检测到首次运行或缺少核心 PyTorch 组件，将在独立暂存目录安装并验证。"

    status = AIRuntimeStatus(
        torch_installed=torch_installed,
        torch_version=torch_version,
        torchvision_installed=torchvision_installed,
        torchvision_version=torchvision_version,
        cuda_available=cuda_available,
        missing_packages=missing,
        broken_packages=broken,
        cascading_packages=cascading,
        missing_builtin_modules=missing_builtin,
        missing_aux_packages=missing_aux,
        torch_import_error=torch_import_error,
        error_kind=error_kind,
        diagnostic_hint=diagnostic_hint,
        torch_record_missing_count=torch_record_missing,
        needs_torch_install=needs_torch_install,
        gpu_name=gpu_name,
        driver_version=driver_ver,
        recommended_cuda_tag=rec_tag,
        target_dir=target_dir,
        build_mode=build_mode,
    )
    return _finalize_installer_info(status)


def build_install_plan(status: Optional[AIRuntimeStatus]) -> InstallPlan:
    """根据检查状态生成最小变更安装计划，确保缺小包时不重装正常 torch。"""
    if status is None:
        return InstallPlan(
            mode="full_torch",
            install_torch=True,
            aux_packages=[PACKAGE_PIP_NAMES[p] for p in AUX_AI_PACKAGES],
            install_timm=True,
            reason="未提供检测状态，执行完整暂存安装",
            summary="安装 PyTorch + Torchvision + AI 推理辅助依赖",
        )
    if status.is_ready:
        return InstallPlan(mode="none", reason="环境健康", summary="AI 依赖已全部就绪，无需安装或下载")
    if status.error_kind in (ERROR_PACKAGING_MISSING_MODULE, ERROR_INSTALLER_UNAVAILABLE, ERROR_DLL_OR_PERMISSION):
        return InstallPlan(
            mode="blocked",
            reason=status.error_kind,
            summary=status.diagnostic_hint or "当前问题无法通过自动安装依赖修复",
        )

    all_needed = set(status.missing_packages) | set(status.broken_packages)
    if status.error_kind == ERROR_ABI_MISMATCH or status.needs_torch_install or (
        not status.torch_installed or not status.torchvision_installed
    ):
        mode = "repair_torch" if status.error_kind == ERROR_CORRUPTED_TORCH else "full_torch"
        return InstallPlan(
            mode=mode,
            install_torch=True,
            aux_packages=[PACKAGE_PIP_NAMES[p] for p in AUX_AI_PACKAGES],
            install_timm=True,
            reason=status.error_kind,
            summary="在独立暂存目录安装/修复 PyTorch、Torchvision 与 AI 推理依赖（验证通过后才切换）",
        )

    # 增量补装：torch + torchvision 均健康，仅安装缺失或损坏的小包
    aux_to_install: List[str] = []
    for pkg in ("huggingface_hub", "yaml", "safetensors", "einops", "easydict"):
        if pkg in all_needed or pkg in status.missing_aux_packages:
            aux_to_install.append(PACKAGE_PIP_NAMES[pkg])
    need_timm = "timm" in all_needed
    parts = list(aux_to_install) + (["timm (--no-deps)"] if need_timm else [])
    if not parts:
        # 兜底防止空计划
        return InstallPlan(mode="none", reason="无待补装包", summary="无需安装或下载")
    return InstallPlan(
        mode="incremental_aux",
        install_torch=False,
        aux_packages=aux_to_install,
        install_timm=need_timm,
        reason="incremental_missing_small_packages",
        summary=f"仅增量补装：{'、'.join(parts)}（保留已安装的 PyTorch {status.torch_version}）",
    )


def classify_install_error(output: str, returncode: int, cancelled: bool = False) -> Tuple[str, str]:
    """根据子进程输出与退出码精确分类失败原因，保留真实报错而非笼统归为网络故障。"""
    if cancelled:
        return "cancelled", "用户已取消安装，原有可用环境未被改动"
    low = (output or "").lower()
    tail_lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()][-4:]
    tail_summary = " | ".join(redact_log_line(ln) for ln in tail_lines)
    if len(tail_summary) > 260:
        tail_summary = tail_summary[-260:]

    if any(
        k in low
        for k in (
            "no space left on device",
            "winerror 112",
            "there is not enough space on the disk",
            "disk full",
        )
    ):
        return (
            "disk_full",
            "磁盘空间不足（安装 CUDA 版 PyTorch 通常需要 5-7 GB 可用空间）。请清理磁盘后重试。",
        )

    if any(
        k in low
        for k in (
            "permissionerror",
            "permission denied",
            "access is denied",
            "winerror 5",
            "winerror 32",
            "being used by another process",
        )
    ):
        return (
            "permission_or_lock",
            f"目录权限不足或文件正被其他进程占用（退出码 {returncode}）。请关闭占用程序或检查 %LOCALAPPDATA%\\Bare3D 写入权限。",
        )

    if any(
        k in low
        for k in (
            "hash mismatch",
            "badzipfile",
            "invalidwheel",
            "incompleteread",
            "corrupted",
            "file is not a zip file",
            "record file",
        )
    ):
        return (
            "package_corrupt",
            f"下载的 wheel 安装包或本地缓存已损坏（退出码 {returncode}）。建议重试安装（若持续出现请检查磁盘或缓存）。",
        )

    if any(
        k in low
        for k in (
            "no matching distribution found",
            "could not find a version that satisfies",
            "requires a different python",
            "is not a supported wheel on this platform",
            "abi",
            "resolutionimpossible",
        )
    ):
        return (
            "version_or_abi",
            f"依赖版本或 Python ABI 不匹配（退出码 {returncode}）：{tail_summary}",
        )

    if any(
        k in low
        for k in (
            "connectionerror",
            "readtimeout",
            "connecttimeout",
            "sslerror",
            "proxyerror",
            "nameresolutionerror",
            "getaddrinfo failed",
            "failed to establish a new connection",
            "temporary failure in name resolution",
            "winerror 10054",
            "winerror 10060",
            "winerror 10061",
            "http error 403",
            "http error 404",
            "http error 500",
            "http error 502",
            "http error 503",
            "max retries exceeded",
        )
    ):
        return (
            "network",
            f"网络连接、代理或镜像源异常（退出码 {returncode}）：{tail_summary}",
        )

    return (
        "unknown",
        f"安装命令失败（退出码 {returncode}）：{tail_summary or '未捕获到详细错误输出，请查看安装日志'}",
    )


def _atomic_copy_package_into_dir(src_root: str, dst_root: str) -> Tuple[bool, str]:
    """将暂存目录中新增/替换的包安全合并至活动目录，失败时自动回滚被替换的旧项。"""
    os.makedirs(dst_root, exist_ok=True)
    backups: List[Tuple[str, str]] = []
    created: List[str] = []
    try:
        for name in sorted(os.listdir(src_root)):
            if name in ("__pycache__", "bin", "Scripts"):
                continue
            src_item = os.path.join(src_root, name)
            dst_item = os.path.join(dst_root, name)
            if os.path.exists(dst_item):
                bak_item = f"{dst_item}.bak.{os.getpid()}.{int(time.time())}"
                os.replace(dst_item, bak_item)
                backups.append((dst_item, bak_item))
            else:
                created.append(dst_item)
            shutil.move(src_item, dst_item)
        # 全部成功后清理备份
        for _, bak in backups:
            if os.path.isdir(bak):
                shutil.rmtree(bak, ignore_errors=True)
            elif os.path.isfile(bak):
                try:
                    os.remove(bak)
                except OSError:
                    pass
        return True, ""
    except OSError as exc:
        # 回滚新建与已备份旧项
        for path in reversed(created):
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        for dst_item, bak_item in reversed(backups):
            try:
                if os.path.exists(dst_item):
                    if os.path.isdir(dst_item):
                        shutil.rmtree(dst_item, ignore_errors=True)
                    else:
                        os.remove(dst_item)
                if os.path.exists(bak_item):
                    os.replace(bak_item, dst_item)
            except OSError:
                pass
        return False, str(exc)


def verify_staging_environment(
    verify_paths: Sequence[str],
    expected_cuda_tag: str,
    verify_python_cmd: Optional[List[str]] = None,
    check_record: bool = True,
) -> Tuple[bool, Dict[str, object], str]:
    """在激活暂存目录之前执行真实完整性与导入验证（优先独立子进程，不锁定当前进程 DLL）。"""
    primary_dir = verify_paths[0] if verify_paths else ""
    if check_record and primary_dir and os.path.isdir(os.path.join(primary_dir, "torch")):
        ok_bin, bin_err = _check_torch_binary_files(os.path.join(primary_dir, "torch"))
        if not ok_bin:
            return False, {}, f"安装后完整性校验失败：{bin_err}"
        _, rec_miss, rec_samples = check_package_record_integrity("torch", primary_dir, max_samples=5)
        if rec_miss > 0:
            return False, {}, f"安装后 torch RECORD 校验缺失 {rec_miss} 个文件（示例：{', '.join(rec_samples)}）"
        _, tv_miss, tv_samples = check_package_record_integrity("torchvision", primary_dir, max_samples=5)
        if tv_miss > 0:
            return False, {}, f"安装后 torchvision RECORD 校验缺失 {tv_miss} 个文件（示例：{', '.join(tv_samples)}）"

    # 若有匹配的独立 Python 解释器，在干净子进程中验证（不污染当前 sys.modules，不锁定 c10.dll）
    if verify_python_cmd:
        paths_json = json.dumps([os.path.abspath(p) for p in verify_paths if p])
        expect_cuda = expected_cuda_tag.lower().startswith("cu")
        verify_script = (
            "import json, os, sys\n"
            f"paths = {paths_json}\n"
            "for p in reversed(paths):\n"
            "    if os.path.isdir(p) and p not in sys.path:\n"
            "        sys.path.insert(0, p)\n"
            "    tlib = os.path.join(p, 'torch', 'lib')\n"
            "    if os.name == 'nt' and os.path.isdir(tlib) and hasattr(os, 'add_dll_directory'):\n"
            "        os.add_dll_directory(tlib)\n"
            "    nv_root = os.path.join(p, 'nvidia')\n"
            "    if os.name == 'nt' and os.path.isdir(nv_root) and hasattr(os, 'add_dll_directory'):\n"
            "        for sub in sorted(os.listdir(nv_root)):\n"
            "            nv_bin = os.path.join(nv_root, sub, 'bin')\n"
            "            if os.path.isdir(nv_bin):\n"
            "                os.add_dll_directory(nv_bin)\n"
            "res = {'ok': False, 'torch': '', 'torchvision': '', 'timm': '', 'cuda_build': None, 'cuda_available': False, 'cuda_op_ok': False, 'error': ''}\n"
            "try:\n"
            "    import torch, torchvision, timm, einops, easydict\n"
            "    import torchvision.transforms\n"
            "    _ = torch.amp.autocast\n"
            "    val = float(torch.zeros(4).add_(1).sum().item())\n"
            "    if val != 4.0:\n"
            "        raise RuntimeError(f'CPU tensor op unexpected result: {val}')\n"
            "    res['torch'] = str(getattr(torch, '__version__', ''))\n"
            "    res['torchvision'] = str(getattr(torchvision, '__version__', ''))\n"
            "    res['timm'] = str(getattr(timm, '__version__', ''))\n"
            "    res['cuda_build'] = getattr(torch.version, 'cuda', None)\n"
            "    res['cuda_available'] = bool(torch.cuda.is_available())\n"
            "    if res['cuda_available']:\n"
            "        a = torch.ones((4, 4), device='cuda')\n"
            "        b = (a @ a).sum().item()\n"
            "        res['cuda_op_ok'] = (b == 64.0)\n"
            "        if not res['cuda_op_ok']:\n"
            "            raise RuntimeError(f'CUDA matmul unexpected result: {b}')\n"
            "    res['ok'] = True\n"
            "except Exception as exc:\n"
            "    res['error'] = f'{type(exc).__name__}: {exc}'\n"
            "print(json.dumps(res, ensure_ascii=True))\n"
        )
        try:
            proc_res = subprocess.run(
                [*verify_python_cmd, "-I", "-c", verify_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                **hidden_subprocess_kwargs(),
            )
            payload: Dict[str, object] = {}
            for line in reversed(proc_res.stdout.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    payload = json.loads(line)
                    break
            if not payload:
                err_txt = (proc_res.stderr or proc_res.stdout or "").strip()
                return False, {}, f"安装后导入验证子进程异常（退出码 {proc_res.returncode}）：{err_txt[-300:]}"
            if not payload.get("ok"):
                return False, payload, f"安装后导入验证失败：{payload.get('error', '未知错误')}"
            if expect_cuda and not payload.get("cuda_build"):
                return (
                    False,
                    payload,
                    f"检测到安装结果误变为 CPU 版 PyTorch（{payload.get('torch')}），已阻止激活以保护原有环境。",
                )
            return True, payload, ""
        except Exception as exc:
            return False, {}, f"执行安装后导入验证失败：{exc}"

    return True, {"ok": True, "skipped_subprocess": True}, ""


class AIRuntimeInstallerWorker(QThread):
    """后台安全暂存安装/增量补装 PyTorch 与 AI 推理依赖（验证通过后才原子切换）。"""

    log_line = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(
        self,
        cuda_tag: str,
        mirror_key: str = "nju",
        target_dir: str = "",
        status: Optional[AIRuntimeStatus] = None,
        wheelhouse_dir: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.cuda_tag = cuda_tag or "cpu"
        self.mirror_key = mirror_key if mirror_key in MIRROR_PROFILES else "nju"
        self.target_dir = target_dir or get_user_ai_deps_dir()
        self.status = status
        self.wheelhouse_dir = (wheelhouse_dir or os.environ.get("BARE3D_AI_WHEELHOUSE", "")).strip()
        self.actual_install_dir: str = self.target_dir
        self.needs_restart: bool = False
        self.log_file_path: str = ""
        self.error_kind: str = ""
        self.install_plan: InstallPlan = build_install_plan(status)
        self._cancelled = False
        self._proc: Optional[subprocess.Popen] = None
        self._log_handle = None

    def _open_log_file(self) -> None:
        try:
            logs_dir = get_ai_install_logs_dir()
            os.makedirs(logs_dir, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_file_path = os.path.join(logs_dir, f"ai_install_{stamp}.log")
            self._log_handle = open(self.log_file_path, "a", encoding="utf-8", buffering=1)
            self._write_log_file(
                f"=== Bare3D AI Runtime Install Log ({stamp}) | py={sys.version.split()[0]} | cuda_tag={self.cuda_tag} | mirror={self.mirror_key} ==="
            )
        except OSError:
            self._log_handle = None

    def _write_log_file(self, line: str) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.write(f"[{datetime.now().strftime('%H:%M:%S')}] {line}\n")
                self._log_handle.flush()
            except OSError:
                pass

    def _close_log_file(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None
        if self.log_file_path and os.path.isfile(self.log_file_path):
            try:
                latest_path = os.path.join(get_ai_install_logs_dir(), "ai_install_latest.log")
                shutil.copy2(self.log_file_path, latest_path)
            except OSError:
                pass

    def _emit(self, text: str) -> None:
        safe = redact_log_line(text)
        self._write_log_file(safe)
        self.log_line.emit(safe)

    def stop(self) -> None:
        self._cancelled = True
        proc = self._proc
        if proc is not None:
            threading.Thread(target=terminate_process, args=(proc,), daemon=True).start()

    def _run_pip(self, cmd: List[str]) -> Tuple[int, str]:
        self._emit(f"执行命令: {' '.join(cmd)}")
        collected: List[str] = []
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
                        safe = redact_log_line(s)
                        collected.append(safe)
                        if len(collected) > 200:
                            del collected[:-200]
                        self._write_log_file(safe)
                        self.log_line.emit(safe)
            rc = proc.poll()
            if rc is None:
                rc = proc.wait()
            return rc, "\n".join(collected)
        finally:
            if self._proc is proc:
                self._proc = None

    def _build_index_args(self, index_url: str) -> List[str]:
        args: List[str] = ["--index-url", index_url]
        if self.wheelhouse_dir and os.path.isdir(self.wheelhouse_dir):
            args.extend(["--find-links", self.wheelhouse_dir])
        return args

    def _should_try_official_fallback(self, err_kind: str) -> bool:
        return self.mirror_key != "official" and err_kind in ("network", "package_corrupt", "version_or_abi")

    def _run_step_with_fallback(
        self,
        base_cmd: List[str],
        install_dir: str,
        packages: List[str],
        primary_index: str,
        fallback_index: str,
        no_deps: bool = False,
        step_label: str = "",
    ) -> Tuple[bool, str, str]:
        cmd = [*base_cmd, "--target", install_dir]
        if no_deps:
            cmd.append("--no-deps")
        cmd.extend(packages)
        cmd.extend(self._build_index_args(primary_index))

        rc, out = self._run_pip(cmd)
        if self._cancelled:
            return False, "cancelled", "用户已取消安装，原有可用环境未被改动"
        if rc == 0:
            return True, "", out

        err_kind, err_msg = classify_install_error(out, rc, cancelled=self._cancelled)
        if fallback_index and self._should_try_official_fallback(err_kind):
            self._emit(f"{step_label}主镜像失败（{err_kind}），自动回退官方源重试: {fallback_index}")
            cmd_fb = [*base_cmd, "--target", install_dir]
            if no_deps:
                cmd_fb.append("--no-deps")
            cmd_fb.extend(packages)
            cmd_fb.extend(self._build_index_args(fallback_index))
            rc2, out2 = self._run_pip(cmd_fb)
            if self._cancelled:
                return False, "cancelled", "用户已取消安装，原有可用环境未被改动"
            if rc2 == 0:
                return True, "", out2
            err_kind2, err_msg2 = classify_install_error(out2, rc2, cancelled=self._cancelled)
            return False, err_kind2, err_msg2

        return False, err_kind, err_msg

    def run(self) -> None:
        self._open_log_file()
        lock = _InstallFileLock()
        staging_dir = ""
        try:
            plan = self.install_plan
            if plan.mode == "none":
                self._emit("检测到当前 AI 环境已健康就绪，跳过安装与下载。")
                self.finished_signal.emit(True, "AI 深度推理环境已就绪，无需重复安装")
                return
            if plan.mode == "blocked":
                self.error_kind = plan.reason or "blocked"
                self._emit(f"已阻止无效重装：{plan.summary}")
                self.finished_signal.emit(False, plan.summary)
                return

            tool_kind, base_cmd, installer_err, verify_py_cmd = find_installer_command_with_reason()
            if not base_cmd:
                self.error_kind = ERROR_INSTALLER_UNAVAILABLE
                self._emit(installer_err)
                self.finished_signal.emit(False, installer_err)
                return

            if not lock.acquire():
                self.error_kind = "concurrent_install"
                msg = "已有另一个 AI 环境安装任务正在运行，请等待其完成后重试。"
                self._emit(msg)
                self.finished_signal.emit(False, msg)
                return

            py_tag = get_python_tag()
            base_dir = _get_ai_deps_base_dir()
            os.makedirs(base_dir, exist_ok=True)
            staging_dir = os.path.join(base_dir, f"{py_tag}_staging_{int(time.time())}_{uuid.uuid4().hex[:6]}")
            os.makedirs(staging_dir, exist_ok=True)

            mirror = MIRROR_PROFILES[self.mirror_key]
            pypi_url = mirror["pypi"]
            official_pypi = MIRROR_PROFILES["official"]["pypi"]
            torch_index = f"{mirror['pytorch_base']}/{self.cuda_tag}"
            official_torch_index = f"{MIRROR_PROFILES['official']['pytorch_base']}/{self.cuda_tag}"

            self._emit(f"安装器类型: {tool_kind} | 安装计划: {plan.summary}")
            self._emit(f"安全暂存目录: {staging_dir}")
            if self.log_file_path:
                self._emit(f"持久化日志文件: {self.log_file_path}")

            if plan.mode == "incremental_aux":
                # 仅增量补装缺失小包，绝不重装或触碰正常 torch
                if plan.aux_packages:
                    self._emit(f"步骤 1/2：增量补装推理辅助依赖 ({', '.join(plan.aux_packages)})")
                    ok, ek, emsg = self._run_step_with_fallback(
                        base_cmd,
                        staging_dir,
                        plan.aux_packages,
                        pypi_url,
                        official_pypi,
                        no_deps=False,
                        step_label="辅助依赖安装",
                    )
                    if not ok:
                        self.error_kind = ek
                        self.finished_signal.emit(False, emsg)
                        return

                if plan.install_timm:
                    self._emit("步骤 2/2：增量补装 timm（--no-deps，保护现有 PyTorch）")
                    ok, ek, emsg = self._run_step_with_fallback(
                        base_cmd,
                        staging_dir,
                        ["timm"],
                        pypi_url,
                        official_pypi,
                        no_deps=True,
                        step_label="timm 安装",
                    )
                    if not ok:
                        self.error_kind = ek
                        self.finished_signal.emit(False, emsg)
                        return

                # 合并前先验证（staging + active）
                self._emit("正在校验补装后的完整 AI 环境导入...")
                v_ok, v_info, v_err = verify_staging_environment(
                    [staging_dir, self.target_dir],
                    expected_cuda_tag="cu" if (self.status and self.status.cuda_available) else "cpu",
                    verify_python_cmd=verify_py_cmd,
                    check_record=False,
                )
                if not v_ok:
                    self.error_kind = "verify_failed"
                    self.finished_signal.emit(False, v_err)
                    return

                # 原子合并到目标目录（失败自动回滚）
                merged, merge_err = _atomic_copy_package_into_dir(staging_dir, self.target_dir)
                if not merged:
                    self.error_kind = "permission_or_lock"
                    self.finished_signal.emit(
                        False, f"合并补装依赖到活动目录失败（已自动回滚，旧环境未受损）：{merge_err}"
                    )
                    return
                self.actual_install_dir = self.target_dir
                loaded_ai = any(k in sys.modules for k in ("torch", "torchvision", "timm", "einops", "easydict"))
                attach_external_ai_site_packages([self.target_dir])
                recheck = check_ai_runtime_status(probe_installer=False, verify_record=False) if not loaded_ai else None
                if loaded_ai or (recheck is not None and not recheck.is_ready):
                    self.needs_restart = True
                    msg = "已增量补装缺失依赖并验证通过（未重装 PyTorch），请重启 Bare3D 使变更生效。"
                else:
                    msg = "已增量补装缺失依赖并验证通过（保留原有 PyTorch）。"
                self._emit(msg)
                self.finished_signal.emit(True, msg)
                return

            # 全量或修复安装：完全在 staging_dir 中完成，旧活动目录零破坏
            self._emit(f"步骤 1/3：安装 PyTorch + Torchvision ({self.cuda_tag}) · 索引: {torch_index}")
            ok1, ek1, emsg1 = self._run_step_with_fallback(
                base_cmd,
                staging_dir,
                ["torch", "torchvision"],
                torch_index,
                official_torch_index,
                no_deps=False,
                step_label="PyTorch 安装",
            )
            if not ok1:
                self.error_kind = ek1
                self.finished_signal.emit(False, emsg1)
                return

            self._emit(
                f"步骤 2/3：安装推理辅助依赖 ({', '.join(plan.aux_packages)}) · 镜像: {pypi_url}"
            )
            ok2, ek2, emsg2 = self._run_step_with_fallback(
                base_cmd,
                staging_dir,
                plan.aux_packages,
                pypi_url,
                official_pypi,
                no_deps=False,
                step_label="辅助依赖安装",
            )
            if not ok2:
                self.error_kind = ek2
                self.finished_signal.emit(False, emsg2)
                return

            self._emit(f"步骤 3/3：安装 timm（--no-deps，保护 PyTorch {self.cuda_tag}）")
            ok3, ek3, emsg3 = self._run_step_with_fallback(
                base_cmd,
                staging_dir,
                ["timm"],
                pypi_url,
                official_pypi,
                no_deps=True,
                step_label="timm 安装",
            )
            if not ok3:
                self.error_kind = ek3
                self.finished_signal.emit(False, emsg3)
                return

            if self._cancelled:
                self.error_kind = "cancelled"
                self.finished_signal.emit(False, "用户已取消安装，原有可用环境未被改动")
                return

            # 激活前真实完整性 + 导入验证
            self._emit("正在执行安装后完整性与导入验证（未通过前不会切换活动目录）...")
            v_ok, v_info, v_err = verify_staging_environment(
                [staging_dir],
                expected_cuda_tag=self.cuda_tag,
                verify_python_cmd=verify_py_cmd,
                check_record=True,
            )
            if not v_ok:
                self.error_kind = "verify_failed"
                self._emit(v_err)
                self.finished_signal.emit(False, v_err)
                return

            self._emit(
                f"验证通过：torch={v_info.get('torch', '?')}, torchvision={v_info.get('torchvision', '?')}, "
                f"timm={v_info.get('timm', '?')}, cuda={v_info.get('cuda_available', False)}"
            )

            # 原子切换：将已验证的 staging_dir 重命名为正式槽位，再原子更新指针文件
            final_slot = os.path.join(base_dir, f"{py_tag}_r{int(time.time())}_{uuid.uuid4().hex[:4]}")
            old_locked = ("torch" in sys.modules) or _is_target_dir_locked(self.target_dir)
            os.replace(staging_dir, final_slot)
            staging_dir = ""  # 已成功移交，finally 中不得删除

            set_active_ai_deps_dir(final_slot)
            self.actual_install_dir = final_slot

            if old_locked:
                self.needs_restart = True
                msg = (
                    f"AI 深度推理环境（{self.cuda_tag}）已在隔离槽位安装并验证通过，"
                    "因旧环境曾被加载或占用，请重启 Bare3D 使新环境生效。"
                )
            else:
                attach_external_ai_site_packages([final_slot])
                # 仅在确实未加载过旧 torch 时尝试当前进程确认；若当前进程仍不可用则提示重启
                recheck = check_ai_runtime_status(probe_installer=False, verify_record=False)
                if recheck.is_ready:
                    msg = f"AI 深度推理环境（{self.cuda_tag}）安装并验证通过，现在即可使用深度图版 3D 功能。"
                else:
                    self.needs_restart = True
                    msg = (
                        f"AI 深度推理环境（{self.cuda_tag}）已安装并验证通过，请重启 Bare3D 使新环境生效。"
                    )
            self._emit(msg)
            self.finished_signal.emit(True, msg)
        except Exception as exc:
            ek, emsg = classify_install_error(f"{type(exc).__name__}: {exc}", -1, cancelled=self._cancelled)
            self.error_kind = ek
            self._emit(f"安装过程发生异常：{emsg}")
            self.finished_signal.emit(False, emsg)
        finally:
            if staging_dir and os.path.isdir(staging_dir):
                self._emit(f"清理未激活的暂存目录（保留原有环境）: {staging_dir}")
                shutil.rmtree(staging_dir, ignore_errors=True)
            lock.release()
            self._close_log_file()
