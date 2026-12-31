"""Bare3D 运行时 AI 依赖挂载、健康校验、驱动检测与安全暂存安装器。

双轨分发：
- full 离线全量版：启动挂载程序同级目录 `ai_deps/`；若损坏则改在 `%LOCALAPPDATA%\\Bare3D\\ai_deps` 隔离修复，绝不污染安装目录。
- lite 基础轻量版：启动先本地严格校验，健康时零安装零下载；缺失或损坏时在独立暂存目录安装并通过 `-I -S` 严格来源导入校验后原子切换。
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QThread, Signal

from .subprocess_utils import hidden_subprocess_kwargs, terminate_process

if os.name == "nt":
    import msvcrt
else:
    import fcntl

REQUIRED_AI_PACKAGES: Tuple[str, ...] = ("torch", "torchvision", "timm", "einops", "easydict")
AUX_AI_PACKAGES: Tuple[str, ...] = ("huggingface_hub", "yaml", "safetensors", "einops", "easydict")
AUX_REQUIRED_ONLY: Tuple[str, ...] = ("huggingface_hub", "yaml", "safetensors")
ALL_VERIFIED_PACKAGES: Tuple[str, ...] = (
    "torch",
    "torchvision",
    "timm",
    "einops",
    "easydict",
    "huggingface_hub",
    "yaml",
    "safetensors",
)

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

BUNDLED_APP_PACKAGES: Tuple[str, ...] = (
    "PIL",
    "numpy",
    "cv2",
    "PySide6",
    "fluentkit",
    "shiboken6",
    "bare3d",
)

ERROR_HEALTHY = "healthy"
ERROR_MISSING_DEPS = "missing_deps"
ERROR_CORRUPTED_TORCH = "corrupted_torch"
ERROR_PACKAGING_MISSING_MODULE = "packaging_missing_module"
ERROR_ABI_MISMATCH = "abi_mismatch"
ERROR_INSTALLER_UNAVAILABLE = "installer_unavailable"
ERROR_DLL_OR_PERMISSION = "dll_or_permission"
ERROR_IMPORT_ERROR = "import_error"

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
_ATTACHED_EXTERNAL_SLOTS: List[str] = []
TORCH_IMPORT_LOCK = threading.Lock()
_IN_PROCESS_INSTALL_LOCK = threading.Lock()
_STALE_STAGING_AGE_SECONDS = 6 * 3600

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
_CU_TAG_RE = re.compile(r"\+(cu\d+)", re.IGNORECASE)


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
    torch_cuda_tag: str = ""  # 例如 "cu126" 或 "cpu"（由已装 torch 版本解析）
    gpu_name: str = ""
    driver_version: str = ""
    recommended_cuda_tag: str = "cpu"
    target_dir: str = ""
    build_mode: str = "dev"  # dev | lite | full

    @property
    def is_ready(self) -> bool:
        return (
            len(self.missing_packages) == 0
            and len(self.broken_packages) == 0
            and len(self.missing_aux_packages) == 0
            and self.error_kind == ERROR_HEALTHY
        )

    @property
    def can_auto_repair(self) -> bool:
        return self.error_kind in (ERROR_MISSING_DEPS, ERROR_CORRUPTED_TORCH, ERROR_ABI_MISMATCH)


@dataclass
class InstallPlan:
    """最小变更安装计划。"""

    mode: str  # "none" | "blocked" | "incremental_aux" | "repair_torch" | "full_torch"
    install_torch: bool = False
    install_torchvision: bool = False
    torchvision_cuda_tag: str = ""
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
    if _is_packaged():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _get_bare3d_data_dir() -> str:
    local_app_data = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(local_app_data, "Bare3D")


def _get_ai_deps_base_dir() -> str:
    return os.path.join(_get_bare3d_data_dir(), "ai_deps")


def _get_bundled_ai_deps_dir() -> str:
    return os.path.join(get_app_root_dir(), "ai_deps")


def get_ai_install_logs_dir() -> str:
    return os.path.join(_get_bare3d_data_dir(), "logs")


def _get_active_slot_pointer_file() -> str:
    return os.path.join(_get_ai_deps_base_dir(), f"active_{get_python_tag()}.txt")


def _get_install_lock_file() -> str:
    return os.path.join(_get_ai_deps_base_dir(), f"install_{get_python_tag()}.lock")


def redact_log_line(line: str) -> str:
    if not line:
        return line
    s = _URL_CRED_RE.sub(r"\1***:***@", line)
    s = _QUERY_SECRET_RE.sub(r"\1***", s)
    s = _AUTH_HEADER_RE.sub(r"\1***", s)
    s = _BEARER_RE.sub(r"\1***", s)
    return s


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _is_under_dir(path: str, root: str) -> bool:
    if not path or not root:
        return False
    p_norm = _norm_path(path)
    r_norm = _norm_path(root)
    return p_norm == r_norm or p_norm.startswith(r_norm + os.sep)


def _is_staging_dir_name(name: str) -> bool:
    return "_staging_" in name or re.match(r"^py\d{2,3}_s_[0-9a-f]+$", name) is not None


def _win_long_path(path: str) -> str:
    if os.name == "nt":
        abs_p = os.path.abspath(path)
        if not abs_p.startswith("\\\\?\\") and len(abs_p) >= 248:
            return ("\\\\?\\UNC\\" + abs_p[2:]) if abs_p.startswith("\\\\") else ("\\\\?\\" + abs_p)
    return path


def _rmtree_safe(path: str) -> None:
    if not path:
        return
    try:
        shutil.rmtree(_win_long_path(path), ignore_errors=True)
    except OSError:
        pass


def _file_exists(path: str) -> bool:
    """兼容 Windows 长路径（MAX_PATH >= 260）的文件存在性检查。"""
    if os.path.isfile(path):
        return True
    if os.name == "nt":
        lp = _win_long_path(path)
        if lp != path:
            try:
                return os.path.isfile(lp)
            except OSError:
                return False
    return False


def _parse_torch_cuda_tag(torch_version: str) -> str:
    if not torch_version:
        return "cpu"
    m = _CU_TAG_RE.search(torch_version)
    if m:
        return m.group(1).lower()
    return "cpu"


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


class _InstallFileLock:
    """真正跨进程互斥的文件锁（Windows msvcrt.locking / POSIX fcntl.flock），进程退出时由 OS 自动释放。"""

    def __init__(self, lock_file: Optional[str] = None) -> None:
        self.lock_file = lock_file or _get_install_lock_file()
        self._acquired_in_proc = False
        self._fd: Optional[int] = None

    def acquire(self) -> bool:
        if not _IN_PROCESS_INSTALL_LOCK.acquire(blocking=False):
            return False
        self._acquired_in_proc = True
        fd: Optional[int] = None
        try:
            os.makedirs(os.path.dirname(self.lock_file), exist_ok=True)
            flags = os.O_RDWR | os.O_CREAT
            fd = os.open(self.lock_file, flags)
            # 确保至少 1 字节可用于 Windows byte-range lock
            try:
                size = os.fstat(fd).st_size
                if size < 1:
                    os.write(fd, b"0")
            except OSError:
                pass
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == "nt":
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fd = fd
            # 写入诊断信息（非锁判定依据，锁由 OS 句柄持有）
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                payload = json.dumps({"pid": os.getpid(), "ts": int(time.time())}).encode("utf-8")
                os.write(fd, b"0" + payload)
            except OSError:
                pass
            return True
        except OSError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if self._acquired_in_proc:
                _IN_PROCESS_INSTALL_LOCK.release()
                self._acquired_in_proc = False
            return False

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.lseek(self._fd, 0, os.SEEK_SET)
                if os.name == "nt":
                    msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._acquired_in_proc:
            _IN_PROCESS_INSTALL_LOCK.release()
            self._acquired_in_proc = False


def cleanup_stale_slots(active_dir: str = "") -> List[str]:
    """保守安全清理：持跨进程锁后重新确认活动指针，仅清理超过 6 小时且不在用/非活动的废弃暂存目录。

    不自动删除未知的旧槽位目录（pyXY / pyXY_r*），避免误删其他运行中实例依赖的目录导致部分删除。
    """
    base_dir = _get_ai_deps_base_dir()
    if not os.path.isdir(base_dir):
        return []
    lock = _InstallFileLock()
    if not lock.acquire():
        return []
    removed: List[str] = []
    try:
        # 持锁后重新读取活动指针，防止竞态
        current_active = get_user_ai_deps_dir()
        protected = {_norm_path(p) for p in sys.path if p}
        for p in (active_dir, current_active):
            if p:
                protected.add(_norm_path(p))

        py_tag = get_python_tag()
        now = time.time()
        for name in os.listdir(base_dir):
            if not (name.startswith(f"{py_tag}_staging_") or name.startswith(f"{py_tag}_s_")):
                continue
            full = os.path.join(base_dir, name)
            if not os.path.isdir(full):
                continue
            if _norm_path(full) in protected:
                continue
            try:
                age = now - os.path.getmtime(full)
            except OSError:
                continue
            if age < _STALE_STAGING_AGE_SECONDS:
                continue
            _rmtree_safe(full)
            if not os.path.exists(full):
                removed.append(full)
    except OSError:
        pass
    finally:
        lock.release()
    return removed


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
                _DLL_DIR_HANDLES.append(os.add_dll_directory(sub))
            except OSError:
                pass


def attach_external_ai_site_packages(extra_paths: Optional[Sequence[str]] = None) -> List[str]:
    """将外置 ai_deps 目录挂载到 sys.path 末尾与 Windows DLL 搜索路径（不做任何删除操作）。"""
    bundled_ai = _get_bundled_ai_deps_dir()
    user_dir = get_user_ai_deps_dir()
    mode = detect_build_mode()

    candidates: List[str] = []
    if extra_paths:
        candidates.extend(extra_paths)
    if mode == "full":
        # 若用户已通过修复器安装了较新的隔离目录（active_pyXY.txt 存在且有效），则优先挂载该目录
        if os.path.isfile(_get_active_slot_pointer_file()) and os.path.isdir(user_dir):
            candidates.append(user_dir)
        candidates.append(bundled_ai)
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
        # 追加到 sys.path 末尾，防止外置依赖遮蔽 Nuitka 内置 PySide6 / numpy / cv2 / PIL
        if norm not in seen_norm:
            sys.path.append(abs_path)
            seen_norm.add(norm)
        if norm not in {_norm_path(p) for p in _ATTACHED_EXTERNAL_SLOTS}:
            _ATTACHED_EXTERNAL_SLOTS.append(abs_path)
        if abs_path not in attached:
            attached.append(abs_path)
        _register_windows_dll_dirs(abs_path)
    return attached


def recommend_cuda_tag(driver_version: str) -> str:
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
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            return (parts[0] if len(parts) >= 1 else ""), (parts[1] if len(parts) >= 2 else "")
    except Exception:
        pass
    return "", ""


def detect_build_mode() -> str:
    marker = os.path.join(get_app_root_dir(), "ai_mode.json")
    if os.path.isfile(marker):
        try:
            with open(marker, "r", encoding="utf-8") as f:
                mode = str(json.load(f).get("mode", "")).lower()
            if mode in ("lite", "full"):
                return mode
        except Exception:
            pass
    return "dev"


def _is_external_ai_path(path: Optional[str]) -> bool:
    if not path:
        return False
    return _is_under_dir(path, _get_ai_deps_base_dir()) or _is_under_dir(path, _get_bundled_ai_deps_dir())


def _get_active_external_deps_dir() -> str:
    mode = detect_build_mode()
    bundled_ai = _get_bundled_ai_deps_dir()
    user_dir = get_user_ai_deps_dir()
    if mode == "full":
        if os.path.isfile(_get_active_slot_pointer_file()) and os.path.isdir(user_dir):
            return user_dir
        if os.path.isdir(bundled_ai):
            return bundled_ai
    if os.path.isdir(user_dir):
        return user_dir
    if os.path.isdir(bundled_ai):
        return bundled_ai
    return user_dir


def detect_external_abi_mismatch(deps_dir: str, expected_version: Optional[Tuple[int, int]] = None) -> Tuple[bool, str]:
    if not deps_dir or not os.path.isdir(deps_dir):
        return False, ""
    maj, minor = expected_version if expected_version is not None else (sys.version_info.major, sys.version_info.minor)
    expected_cp = f"cp{maj}{minor}"
    expected_py = f"{maj}{minor}"

    folder_name = os.path.basename(os.path.normpath(deps_dir))
    m_slot = _SLOT_PY_RE.match(folder_name)
    if m_slot and m_slot.group(1) != expected_py:
        return True, f"外置依赖目录 {folder_name} 对应 Python {m_slot.group(1)}，与当前运行环境 Python {maj}.{minor} 不匹配"

    for pkg in ("torch", "torchvision"):
        pkg_dir = os.path.join(deps_dir, pkg)
        if not os.path.isdir(pkg_dir):
            continue
        try:
            for entry in os.listdir(pkg_dir):
                if not entry.lower().endswith(".pyd"):
                    continue
                m_abi = _CP_ABI_RE.search(entry)
                if m_abi and f"cp{m_abi.group(1)}".lower() != expected_cp.lower():
                    return (
                        True,
                        f"{pkg} 原生扩展 {entry} 为 cp{m_abi.group(1)} ABI，与当前 Bare3D ({expected_cp}) 不匹配",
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


def check_package_record_integrity(pkg_name: str, deps_dir: str, max_samples: int = 8) -> Tuple[int, int, List[str]]:
    """校验 dist-info/RECORD 中关键文件（.py/.pyd/.dll/.so）是否真实存在（支持 Windows 长路径）。"""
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
            for row in csv.reader(f):
                if not row:
                    continue
                rel = row[0].strip().replace("\\", "/")
                if not rel or rel.startswith("../") or "/__pycache__/" in rel:
                    continue
                low = rel.lower()
                if not low.endswith((".py", ".pyd", ".dll", ".so")) or low.endswith(".pyi"):
                    continue
                checked += 1
                if not _file_exists(os.path.join(deps_dir, *rel.split("/"))):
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
            missing_parts = ([] if has_c_ext else ["_C*.pyd"]) + ([] if has_c10 else ["lib/c10.dll"])
            return False, f"torch 关键二进制文件缺失: {', '.join(missing_parts)}"
    for rel in ("__init__.py", "amp/autocast_mode.py", "nn/__init__.py", "cuda/__init__.py"):
        if not os.path.isfile(os.path.join(torch_dir, *rel.split("/"))):
            return False, f"torch 关键源码文件缺失: torch/{rel}"
    return True, ""


def _is_external_torch_intact(deps_dir: Optional[str] = None) -> bool:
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
        _, missing_cnt, _ = check_package_record_integrity("torch", os.path.dirname(torch_dir), max_samples=3)
        return missing_cnt == 0
    return True


def _extract_missing_module_name(exc: BaseException) -> str:
    if isinstance(exc, ModuleNotFoundError) and getattr(exc, "name", None):
        return str(exc.name)
    m = _MISSING_MOD_RE.search(str(exc))
    return m.group(1) if m else ""


def _is_builtin_or_bundled_module(mod_name: str, is_packaged_env: bool) -> bool:
    if not mod_name:
        return False
    top = mod_name.split(".", 1)[0]
    if top in getattr(sys, "stdlib_module_names", frozenset()):
        return True
    if top in BUNDLED_APP_PACKAGES and (is_packaged_env or "." in mod_name):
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
    missing_mod = _extract_missing_module_name(exc)
    if missing_mod:
        if _is_builtin_or_bundled_module(missing_mod, is_packaged_env):
            return ERROR_PACKAGING_MISSING_MODULE, missing_mod
        if missing_mod.split(".", 1)[0] in ("torch", "torchvision"):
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
        return __import__(pkg_name), None
    except Exception as exc:
        _purge_new_modules_on_failure(before, pkg_name)
        return None, exc


def _is_windows_store_stub(path: str) -> bool:
    if os.name != "nt" or not path:
        return False
    return "\\microsoft\\windowsapps\\" in path.replace("/", "\\").lower()


def _probe_python_candidate(py_cmd: List[str], expected_version: Tuple[int, int]) -> Tuple[bool, str, str]:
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
                maj, min_ = int(info.get("major", -1)), int(info.get("minor", -1))
                ver_str = f"{maj}.{min_}"
                if (maj, min_) != expected_version:
                    return False, ver_str, f"Python 版本不匹配（检测到 {ver_str}，需要 {expected_version[0]}.{expected_version[1]}）"
                if not info.get("pip", False):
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
        bundled_py = os.path.join(get_app_root_dir(), "python", "python.exe")
        if os.path.isfile(bundled_py):
            _add([bundled_py])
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
            for path in (
                os.path.join(local_app_data, "Programs", "Python", f"Python{maj}{min_}", "python.exe"),
                rf"C:\Program Files\Python{maj}{min_}\python.exe",
                rf"C:\Python{maj}{min_}\python.exe",
            ):
                if path and os.path.isfile(path):
                    _add([path])
    return candidates


def find_installer_command_with_reason(
    expected_python_version: Optional[Tuple[int, int]] = None,
) -> Tuple[str, List[str], str, Optional[List[str]]]:
    """查找与当前 Bare3D ABI 匹配的 uv/pip 及必须可用的独立验证 Python 解释器。"""
    exp_ver = expected_python_version or (sys.version_info.major, sys.version_info.minor)
    maj, min_ = exp_ver
    mismatch_reasons: List[str] = []
    matching_py_cmd: Optional[List[str]] = None
    matching_py_exe: Optional[str] = None

    for cand in _iter_python_candidates(exp_ver):
        ok, _, reason = _probe_python_candidate(cand, exp_ver)
        if ok:
            matching_py_cmd = cand
            if os.path.basename(cand[0]).lower() in ("py.exe", "py"):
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
                    matching_py_exe = res.stdout.strip().splitlines()[-1] if res.returncode == 0 and res.stdout.strip() else cand[0]
                except Exception:
                    matching_py_exe = cand[0]
            else:
                matching_py_exe = cand[0]
            break
        if reason:
            mismatch_reasons.append(f"{' '.join(cand)}: {reason}")

    # 无论使用 uv 还是 pip，都必须具备同版本 Python 解释器以执行 `-I -S` 独立验证
    if matching_py_cmd is None:
        detail = f"（{'；'.join(mismatch_reasons[:3])}）" if mismatch_reasons else ""
        return (
            "",
            [],
            f"未找到与当前 Bare3D (Python {maj}.{min_}) 匹配的验证/安装解释器{detail}。"
            f"为避免未经独立验证就激活依赖，请安装 Python {maj}.{min_}（勾选 Add to PATH 与 pip）或改用 full 离线全量版。",
            None,
        )

    uv_exe = shutil.which("uv")
    if uv_exe and not _is_windows_store_stub(uv_exe) and matching_py_exe:
        return "uv", [uv_exe, "pip", "install", "--python", matching_py_exe], "", matching_py_cmd

    return "pip", [*matching_py_cmd, "-m", "pip", "install"], "", matching_py_cmd


def find_installer_command() -> Tuple[str, List[str]]:
    tool_kind, base_cmd, _, _ = find_installer_command_with_reason()
    return tool_kind, base_cmd


_VERIFIED_READY_STATUS: Optional[AIRuntimeStatus] = None


def get_cached_ai_runtime_status() -> Optional[AIRuntimeStatus]:
    """返回本次会话最近一次校验为健康的状态缓存（用于避免重复阻塞导入 torch）。"""
    return _VERIFIED_READY_STATUS


def invalidate_ai_runtime_cache() -> None:
    """环境变更（如安装/修复 AI 运行时）后清除健康缓存。"""
    global _VERIFIED_READY_STATUS
    _VERIFIED_READY_STATUS = None


def check_ai_runtime_status(
    probe_installer: bool = True,
    verify_record: Optional[bool] = None,
) -> AIRuntimeStatus:
    """本地严格校验 AI 深度推理依赖（健康时零安装零下载、零外部子进程探测）。"""
    attach_external_ai_site_packages()
    is_packaged_env = _is_packaged()
    build_mode = detect_build_mode()
    # 写入目标永远是用户可写目录，绝不指向 full 包安装目录
    writable_target_dir = get_user_ai_deps_dir()
    gpu_name, driver_ver = detect_nvidia_driver()
    rec_tag = recommend_cuda_tag(driver_ver)

    def _finalize(st: AIRuntimeStatus) -> AIRuntimeStatus:
        global _VERIFIED_READY_STATUS
        _VERIFIED_READY_STATUS = st if st.is_ready else None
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

    check_deps_dir = _get_active_external_deps_dir()
    if os.path.isdir(check_deps_dir):
        abi_bad, abi_detail = detect_external_abi_mismatch(check_deps_dir)
        if abi_bad:
            return _finalize(
                AIRuntimeStatus(
                    missing_packages=list(REQUIRED_AI_PACKAGES),
                    torch_import_error=abi_detail,
                    error_kind=ERROR_ABI_MISMATCH,
                    diagnostic_hint=f"{abi_detail}。请使用与 Bare3D 同版本的 Python 重新安装隔离环境，或使用离线全量版。",
                    needs_torch_install=True,
                    gpu_name=gpu_name,
                    driver_version=driver_ver,
                    recommended_cuda_tag=rec_tag,
                    target_dir=writable_target_dir,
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
    torch_cuda_tag = ""
    torchvision_installed = False
    torchvision_version = ""
    cuda_available = False
    torch_import_error = ""
    error_kind = ERROR_HEALTHY
    diagnostic_hint = ""
    torch_record_missing = 0
    needs_torch_install = False

    specs: Dict[str, object] = {}
    for pkg in REQUIRED_AI_PACKAGES:
        spec = importlib.util.find_spec(pkg)
        specs[pkg] = spec
        if spec is None:
            missing.append(pkg)

    # 1. 校验 torch（先文件/RECORD 完整性，残缺时绝不强行 import）
    torch_spec = specs.get("torch")
    if torch_spec is not None:
        torch_origin = getattr(torch_spec, "origin", "") or ""
        torch_dir = os.path.dirname(torch_origin) if torch_origin else ""
        do_record = verify_record if verify_record is not None else _is_external_ai_path(torch_dir)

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
            torch_import_error = (
                f"torch 安装清单缺失 {rec_missing} 个文件（示例：{'、'.join(rec_samples[:3])}）"
                if rec_missing > 0
                else bin_err
            )
            diagnostic_hint = (
                "检测到 PyTorch 目录文件残缺（跳过导入以避免原生崩溃或污染状态）。"
                "修复将在独立暂存目录安装并验证通过后才切换。"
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
                    diagnostic_hint = (
                        f"缺少程序内置模块 {missing_mod or '未知模块'}，属于 Bare3D 打包缺失问题，重新安装 PyTorch 无法解决。"
                    )
                elif kind == ERROR_DLL_OR_PERMISSION:
                    error_kind = ERROR_DLL_OR_PERMISSION
                    broken.append("torch")
                    diagnostic_hint = "PyTorch DLL 加载失败或权限受限，请检查 VC++ 运行库、杀软拦截或目录权限。"
                else:
                    error_kind = ERROR_CORRUPTED_TORCH
                    broken.append("torch")
                    needs_torch_install = True
                    diagnostic_hint = f"PyTorch 导入异常：{torch_import_error}。可尝试在隔离暂存目录修复。"
            else:
                try:
                    torch_version = str(getattr(torch_mod, "__version__", ""))
                    torch_cuda_tag = _parse_torch_cuda_tag(torch_version)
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
                        diagnostic_hint = f"PyTorch 运行时缺少程序内置模块 {missing_mod or '未知模块'}，无需重装 PyTorch。"
                    else:
                        broken.append("torch")
                        needs_torch_install = True
                        error_kind = ERROR_CORRUPTED_TORCH
                        diagnostic_hint = f"PyTorch 核心功能校验失败：{torch_import_error}。"
    else:
        needs_torch_install = True

    # 2. 校验 torchvision（若 torch 健康而仅缺/坏 torchvision，优先尝试配套复用现有 torch）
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
                if error_kind == ERROR_HEALTHY:
                    error_kind = ERROR_MISSING_DEPS
                    torch_import_error = f"torchvision 安装清单缺失 {tv_rec_missing} 个文件"
                    diagnostic_hint = (
                        f"PyTorch {torch_version} 正常，仅 torchvision 残缺；将优先从 {torch_cuda_tag} 源增量补装匹配 torchvision（不重装 PyTorch）。"
                    )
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
                        diagnostic_hint = f"torchvision 依赖的程序内置模块 {missing_mod or '未知模块'} 缺失，无需重装 PyTorch。"
                    elif kind == ERROR_DLL_OR_PERMISSION:
                        broken.append("torchvision")
                        if error_kind == ERROR_HEALTHY:
                            error_kind = ERROR_DLL_OR_PERMISSION
                            torch_import_error = f"{type(exc).__name__}: {exc}"
                            diagnostic_hint = "torchvision DLL 加载失败，请检查与当前 PyTorch 版本兼容性。"
                    else:
                        broken.append("torchvision")
                        if error_kind == ERROR_HEALTHY:
                            error_kind = ERROR_MISSING_DEPS
                            torch_import_error = f"{type(exc).__name__}: {exc}"
                            diagnostic_hint = f"PyTorch {torch_version} 正常，仅 torchvision 导入异常，将尝试增量修复 torchvision。"
                else:
                    torchvision_installed = True
                    torchvision_version = str(getattr(tv_mod, "__version__", ""))

    # 3. 校验 timm / einops / easydict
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
                if not torch_import_error:
                    torch_import_error = f"{type(exc).__name__}: {exc}"
                diagnostic_hint = f"导入 {pkg} 时缺少程序内置模块 {missing_mod or '未知模块'}，无需重装 PyTorch。"
            else:
                broken.append(pkg)
                if not torch_import_error:
                    torch_import_error = f"{pkg}: {type(exc).__name__}: {exc}"
                if error_kind == ERROR_HEALTHY:
                    error_kind = ERROR_MISSING_DEPS
                    diagnostic_hint = f"依赖 {pkg} 导入异常，将仅增量修复该依赖，不重装 PyTorch。"

    # 4. 校验必需的纯 Python 辅助依赖（huggingface_hub / yaml / safetensors）
    for aux in AUX_REQUIRED_ONLY:
        if importlib.util.find_spec(aux) is None:
            missing_aux.append(aux)

    if error_kind == ERROR_PACKAGING_MISSING_MODULE:
        needs_torch_install = False
    elif error_kind == ERROR_HEALTHY and (missing or missing_aux):
        error_kind = ERROR_MISSING_DEPS
        all_miss = list(dict.fromkeys([*missing, *missing_aux]))
        if not needs_torch_install and torch_installed:
            if not torchvision_installed:
                diagnostic_hint = (
                    f"PyTorch {torch_version} 正常，仅需补装：{'、'.join(all_miss)}（优先复用现有 PyTorch 并匹配 {torch_cuda_tag} torchvision）。"
                )
            else:
                diagnostic_hint = (
                    f"PyTorch {torch_version} 与 torchvision {torchvision_version} 均正常，"
                    f"仅需增量补装：{'、'.join(all_miss)}（不会重新下载或覆盖 PyTorch）。"
                )
        else:
            diagnostic_hint = "检测到首次运行或缺少核心 PyTorch 组件，将在独立暂存目录安装并验证。"

    return _finalize(
        AIRuntimeStatus(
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
            torch_cuda_tag=torch_cuda_tag,
            gpu_name=gpu_name,
            driver_version=driver_ver,
            recommended_cuda_tag=rec_tag,
            target_dir=writable_target_dir,
            build_mode=build_mode,
        )
    )


def build_install_plan(status: Optional[AIRuntimeStatus]) -> InstallPlan:
    if status is None:
        return InstallPlan(
            mode="full_torch",
            install_torch=True,
            install_torchvision=True,
            aux_packages=[PACKAGE_PIP_NAMES[p] for p in AUX_AI_PACKAGES],
            install_timm=True,
            reason="未提供检测状态，执行完整暂存安装",
            summary="在独立暂存目录安装 PyTorch + Torchvision + AI 推理辅助依赖",
        )
    if status.is_ready:
        return InstallPlan(mode="none", reason="环境健康", summary="AI 依赖已全部就绪，无需安装或下载")
    if status.error_kind in (ERROR_PACKAGING_MISSING_MODULE, ERROR_INSTALLER_UNAVAILABLE, ERROR_DLL_OR_PERMISSION):
        return InstallPlan(
            mode="blocked",
            reason=status.error_kind,
            summary=status.diagnostic_hint or "当前问题无法通过自动安装依赖修复",
        )

    all_needed = set(status.missing_packages) | set(status.broken_packages) | set(status.missing_aux_packages)
    if status.error_kind == ERROR_ABI_MISMATCH or status.needs_torch_install or not status.torch_installed:
        mode = "repair_torch" if status.error_kind == ERROR_CORRUPTED_TORCH else "full_torch"
        return InstallPlan(
            mode=mode,
            install_torch=True,
            install_torchvision=True,
            aux_packages=[PACKAGE_PIP_NAMES[p] for p in AUX_AI_PACKAGES],
            install_timm=True,
            reason=status.error_kind,
            summary="在独立暂存目录安装/修复 PyTorch、Torchvision 与 AI 推理依赖（验证通过后才切换）",
        )

    # full 模式下 bundled ai_deps 损坏时绝不原地写入安装目录，转为用户目录完整暂存安装
    if status.build_mode == "full" and not _is_under_dir(status.target_dir, _get_ai_deps_base_dir()):
        return InstallPlan(
            mode="full_torch",
            install_torch=True,
            install_torchvision=True,
            aux_packages=[PACKAGE_PIP_NAMES[p] for p in AUX_AI_PACKAGES],
            install_timm=True,
            reason="full_mode_isolated_override",
            summary="在用户隔离目录安装完整 AI 推理环境（不改动程序安装目录）",
        )

    need_tv = (not status.torchvision_installed) or ("torchvision" in all_needed)
    tv_cuda_tag = status.torch_cuda_tag or _parse_torch_cuda_tag(status.torch_version) or "cpu"
    aux_to_install = [
        PACKAGE_PIP_NAMES[p]
        for p in ("huggingface_hub", "yaml", "safetensors", "einops", "easydict")
        if p in all_needed
    ]
    need_timm = "timm" in all_needed

    parts: List[str] = []
    if need_tv:
        parts.append(f"torchvision ({tv_cuda_tag}, --no-deps)")
    parts.extend(aux_to_install)
    if need_timm:
        parts.append("timm (--no-deps)")
    if not parts:
        return InstallPlan(mode="none", reason="无待补装包", summary="无需安装或下载")
    return InstallPlan(
        mode="incremental_aux",
        install_torch=False,
        install_torchvision=need_tv,
        torchvision_cuda_tag=tv_cuda_tag,
        aux_packages=aux_to_install,
        install_timm=need_timm,
        reason="incremental_missing_small_packages",
        summary=f"仅增量补装：{'、'.join(parts)}（保留已安装的 PyTorch {status.torch_version}）",
    )


def classify_install_error(output: str, returncode: int, cancelled: bool = False) -> Tuple[str, str]:
    if cancelled:
        return "cancelled", "用户已取消安装，原有可用环境未被改动"
    low = (output or "").lower()
    tail_lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()][-4:]
    tail_summary = " | ".join(redact_log_line(ln) for ln in tail_lines)
    if len(tail_summary) > 260:
        tail_summary = tail_summary[-260:]

    if any(k in low for k in ("no space left on device", "winerror 112", "not enough space on the disk", "disk full")):
        return "disk_full", "磁盘空间不足（CUDA 版 PyTorch 通常需 5-7 GB 可用空间）。请清理磁盘后重试。"
    if any(k in low for k in ("permissionerror", "permission denied", "access is denied", "winerror 5", "winerror 32", "being used by another process")):
        return "permission_or_lock", f"目录权限不足或文件正被占用（退出码 {returncode}）。请关闭占用程序或检查写入权限。"
    if any(k in low for k in ("hash mismatch", "badzipfile", "invalidwheel", "incompleteread", "corrupted", "file is not a zip file", "record file")):
        return "package_corrupt", f"下载的 wheel 安装包或本地缓存已损坏（退出码 {returncode}）。建议重试安装。"
    if any(k in low for k in ("no matching distribution found", "could not find a version that satisfies", "requires a different python", "is not a supported wheel on this platform", "abi", "resolutionimpossible")):
        return "version_or_abi", f"依赖版本或 Python ABI 不匹配（退出码 {returncode}）：{tail_summary}"
    if any(k in low for k in ("connectionerror", "readtimeout", "connecttimeout", "sslerror", "proxyerror", "nameresolutionerror", "getaddrinfo failed", "failed to establish a new connection", "temporary failure in name resolution", "winerror 10054", "winerror 10060", "winerror 10061", "http error 403", "http error 404", "http error 500", "http error 502", "http error 503", "max retries exceeded")):
        return "network", f"网络连接、代理或镜像源异常（退出码 {returncode}）：{tail_summary}"
    return "unknown", f"安装命令失败（退出码 {returncode}）：{tail_summary or '未捕获到详细错误输出，请查看安装日志'}"


def _atomic_copy_package_into_dir(src_root: str, dst_root: str) -> Tuple[bool, str]:
    """安全将暂存目录中新增/替换的包移入活动目录，失败时自动回滚旧项。"""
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
                    shutil.rmtree(dst_item, ignore_errors=True) if os.path.isdir(dst_item) else os.remove(dst_item)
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
    required_staging_packages: Optional[Sequence[str]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
    proc_setter: Optional[Callable[[Optional[subprocess.Popen]], None]] = None,
) -> Tuple[bool, Dict[str, object], str]:
    """使用 `python -I -S` 严格隔离验证待激活目录：禁止借用外部 site-packages、禁止跳过验证、支持取消。"""
    if is_cancelled and is_cancelled():
        return False, {}, "用户已取消安装，已跳过验证与激活"
    if not verify_paths or not any(p and os.path.isdir(p) for p in verify_paths):
        return False, {}, "待验证目录不存在或为空，已拒绝激活"
    if not verify_python_cmd:
        return False, {}, "未找到同版本 Python 验证解释器，已拒绝跳过验证并激活暂存目录"

    primary_dir = verify_paths[0]
    if check_record and os.path.isdir(os.path.join(primary_dir, "torch")):
        ok_bin, bin_err = _check_torch_binary_files(os.path.join(primary_dir, "torch"))
        if not ok_bin:
            return False, {}, f"安装后完整性校验失败：{bin_err}"
        _, rec_miss, rec_samples = check_package_record_integrity("torch", primary_dir, max_samples=5)
        if rec_miss > 0:
            return False, {}, f"安装后 torch RECORD 校验缺失 {rec_miss} 个文件（示例：{', '.join(rec_samples)}）"
        _, tv_miss, tv_samples = check_package_record_integrity("torchvision", primary_dir, max_samples=5)
        if tv_miss > 0:
            return False, {}, f"安装后 torchvision RECORD 校验缺失 {tv_miss} 个文件（示例：{', '.join(tv_samples)}）"

    abs_paths = [os.path.abspath(p) for p in verify_paths if p and os.path.isdir(p)]
    req_staging = list(required_staging_packages or [])
    verify_script = (
        "import json, os, sys\n"
        f"allowed = {json.dumps(abs_paths)}\n"
        f"must_from_primary = {json.dumps(req_staging)}\n"
        f"mods = {json.dumps(list(ALL_VERIFIED_PACKAGES))}\n"
        "for p in reversed(allowed):\n"
        "    if p not in sys.path:\n"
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
        "def _under(fp, root):\n"
        "    fn = os.path.normcase(os.path.abspath(fp))\n"
        "    rn = os.path.normcase(os.path.abspath(root))\n"
        "    return fn == rn or fn.startswith(rn + os.sep)\n"
        "res = {'ok': False, 'torch': '', 'torchvision': '', 'timm': '', 'cuda_build': None, 'cuda_available': False, 'cuda_op_ok': False, 'origins': {}, 'error': ''}\n"
        "try:\n"
        "    for name in mods:\n"
        "        mod = __import__(name)\n"
        "        fp = getattr(mod, '__file__', '') or ''\n"
        "        if not fp or not any(_under(fp, r) for r in allowed):\n"
        "            raise RuntimeError(f'Package {name} imported from disallowed origin: {fp}')\n"
        "        res['origins'][name] = fp\n"
        "    for name in must_from_primary:\n"
        "        fp = res['origins'].get(name, '')\n"
        "        if not fp or not _under(fp, allowed[0]):\n"
        "            raise RuntimeError(f'Incremental package {name} was not loaded from staging dir: {fp}')\n"
        "    import torch, torchvision, torchvision.transforms, timm\n"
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
    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(
            [*verify_python_cmd, "-I", "-S", "-c", verify_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **hidden_subprocess_kwargs(),
        )
        if proc_setter:
            proc_setter(proc)
        deadline = time.monotonic() + 60.0
        while proc.poll() is None:
            if is_cancelled and is_cancelled():
                terminate_process(proc)
                return False, {}, "用户已取消安装，验证已中止"
            if time.monotonic() >= deadline:
                terminate_process(proc)
                return False, {}, "安装后独立导入验证超时（60s）"
            time.sleep(0.1)
        stdout, stderr = proc.communicate(timeout=5)
        if is_cancelled and is_cancelled():
            return False, {}, "用户已取消安装，已跳过激活"
        payload: Dict[str, object] = {}
        for line in reversed((stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                payload = json.loads(line)
                break
        if proc.returncode != 0 or not payload:
            err_txt = redact_log_line((stderr or stdout or "").strip()[-300:])
            return False, payload, f"安装后导入验证子进程异常（退出码 {proc.returncode}）：{err_txt}"
        if not payload.get("ok"):
            return False, payload, f"安装后导入验证失败：{redact_log_line(str(payload.get('error', '未知错误')))}"
        if expected_cuda_tag.lower().startswith("cu") and not payload.get("cuda_build"):
            return False, payload, f"检测到安装结果误变为 CPU 版 PyTorch（{payload.get('torch')}），已阻止激活。"
        return True, payload, ""
    except Exception as exc:
        if proc is not None:
            terminate_process(proc)
        return False, {}, f"执行安装后导入验证失败：{redact_log_line(str(exc))}"
    finally:
        if proc_setter:
            proc_setter(None)


class AIRuntimeInstallerWorker(QThread):
    """后台安全暂存安装/增量补装 PyTorch 与 AI 推理依赖。"""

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
        # 绝不把 full 包安装目录作为写入目标
        raw_target = target_dir or get_user_ai_deps_dir()
        self.target_dir = (
            get_user_ai_deps_dir()
            if _is_under_dir(raw_target, _get_bundled_ai_deps_dir())
            else os.path.abspath(raw_target)
        )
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
        self._final_result: Optional[Tuple[bool, str]] = None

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
                shutil.copy2(self.log_file_path, os.path.join(get_ai_install_logs_dir(), "ai_install_latest.log"))
            except OSError:
                pass

    def _emit(self, text: str) -> None:
        safe = redact_log_line(text)
        self._write_log_file(safe)
        self.log_line.emit(safe)

    def _finish(self, ok: bool, message: str, error_kind: str = "") -> None:
        if error_kind:
            self.error_kind = error_kind
        safe = redact_log_line(message)
        self._write_log_file(f"[{'OK' if ok else 'FAIL'}:{self.error_kind or 'none'}] {safe}")
        self.log_line.emit(safe)
        # 延迟到 run() 的 finally 完成暂存清理、释放锁与关闭日志后再 emit finished_signal
        self._final_result = (ok, safe)

    def _abort_if_cancelled(self) -> bool:
        if self._cancelled:
            self._finish(False, "用户已取消安装，原有可用环境未被改动", "cancelled")
            return True
        return False

    def _set_proc(self, proc: Optional[subprocess.Popen]) -> None:
        self._proc = proc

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
                        terminate_process(proc)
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
        if os.environ.get("PIP_NO_INDEX", "").strip() in ("1", "true", "yes"):
            return ["--find-links", self.wheelhouse_dir] if (self.wheelhouse_dir and os.path.isdir(self.wheelhouse_dir)) else []
        args: List[str] = ["--index-url", index_url]
        if self.wheelhouse_dir and os.path.isdir(self.wheelhouse_dir):
            args.extend(["--find-links", self.wheelhouse_dir])
        return args

    def _should_try_official_fallback(self, err_kind: str) -> bool:
        if os.environ.get("PIP_NO_INDEX", "").strip() in ("1", "true", "yes"):
            return False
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
        if self._cancelled:
            return False, "cancelled", "用户已取消安装，原有可用环境未被改动"
        cmd = [*base_cmd, "--target", install_dir, *(["--no-deps"] if no_deps else []), *packages, *self._build_index_args(primary_index)]
        rc, out = self._run_pip(cmd)
        if self._cancelled:
            return False, "cancelled", "用户已取消安装，原有可用环境未被改动"
        if rc == 0:
            return True, "", out
        err_kind, err_msg = classify_install_error(out, rc, cancelled=self._cancelled)
        if fallback_index and self._should_try_official_fallback(err_kind):
            self._emit(f"{step_label}主镜像失败（{err_kind}），自动回退官方源重试: {fallback_index}")
            cmd_fb = [*base_cmd, "--target", install_dir, *(["--no-deps"] if no_deps else []), *packages, *self._build_index_args(fallback_index)]
            rc2, out2 = self._run_pip(cmd_fb)
            if self._cancelled:
                return False, "cancelled", "用户已取消安装，原有可用环境未被改动"
            if rc2 == 0:
                return True, "", out2
            return False, *classify_install_error(out2, rc2, cancelled=self._cancelled)
        return False, err_kind, err_msg

    def run(self) -> None:
        self._open_log_file()
        self._final_result = None
        lock = _InstallFileLock()
        staging_dir = ""
        try:
            if self._abort_if_cancelled():
                return
            plan = self.install_plan
            if plan.mode == "none":
                self._finish(True, "AI 深度推理环境已就绪，无需重复安装")
                return
            if plan.mode == "blocked":
                self._finish(False, plan.summary, plan.reason or "blocked")
                return

            tool_kind, base_cmd, installer_err, verify_py_cmd = find_installer_command_with_reason()
            if self._abort_if_cancelled():
                return
            if not base_cmd or not verify_py_cmd:
                self._finish(False, installer_err, ERROR_INSTALLER_UNAVAILABLE)
                return

            if not lock.acquire():
                self._finish(False, "已有另一个 AI 环境安装任务正在运行，请等待其完成后重试。", "concurrent_install")
                return

            py_tag = get_python_tag()
            base_dir = _get_ai_deps_base_dir()
            os.makedirs(base_dir, exist_ok=True)
            # 使用短暂存目录名，降低 Windows MAX_PATH (260) 冲突概率
            staging_dir = os.path.join(base_dir, f"{py_tag}_s_{uuid.uuid4().hex[:8]}")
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
                pip_to_import = {v: k for k, v in PACKAGE_PIP_NAMES.items()}
                expected_in_staging: List[str] = []

                if plan.install_torchvision:
                    tv_tag = plan.torchvision_cuda_tag or "cpu"
                    tv_idx = f"{mirror['pytorch_base']}/{tv_tag}"
                    tv_fb = f"{MIRROR_PROFILES['official']['pytorch_base']}/{tv_tag}"
                    self._emit(f"增量补装 torchvision（--no-deps · 索引 {tv_idx}，保留现有 PyTorch）")
                    ok, ek, emsg = self._run_step_with_fallback(
                        base_cmd, staging_dir, ["torchvision"], tv_idx, tv_fb, no_deps=True, step_label="torchvision 补装"
                    )
                    if not ok:
                        self._finish(False, emsg, ek)
                        return
                    expected_in_staging.append("torchvision")

                if plan.aux_packages:
                    self._emit(f"增量补装辅助依赖: {', '.join(plan.aux_packages)}")
                    ok, ek, emsg = self._run_step_with_fallback(
                        base_cmd, staging_dir, plan.aux_packages, pypi_url, official_pypi, no_deps=False, step_label="辅助依赖补装"
                    )
                    if not ok:
                        self._finish(False, emsg, ek)
                        return
                    for p in plan.aux_packages:
                        if p in pip_to_import:
                            expected_in_staging.append(pip_to_import[p])

                if plan.install_timm:
                    self._emit("增量补装 timm（--no-deps，保护现有 PyTorch）")
                    ok, ek, emsg = self._run_step_with_fallback(
                        base_cmd, staging_dir, ["timm"], pypi_url, official_pypi, no_deps=True, step_label="timm 补装"
                    )
                    if not ok:
                        self._finish(False, emsg, ek)
                        return
                    expected_in_staging.append("timm")

                if self._abort_if_cancelled():
                    return

                self._emit("正在使用 python -I -S 严格校验补装后的完整环境与包来源...")
                expect_cuda_tag = (
                    (self.status.torch_cuda_tag or ("cu" if self.status.cuda_available else "cpu"))
                    if self.status
                    else "cpu"
                )
                v_ok, v_info, v_err = verify_staging_environment(
                    [staging_dir, self.target_dir],
                    expected_cuda_tag=expect_cuda_tag,
                    verify_python_cmd=verify_py_cmd,
                    check_record=False,
                    required_staging_packages=expected_in_staging,
                    is_cancelled=lambda: self._cancelled,
                    proc_setter=self._set_proc,
                )
                if self._abort_if_cancelled():
                    return
                if not v_ok:
                    self._finish(False, v_err, "verify_failed")
                    return

                self._emit(
                    f"验证通过：torch={v_info.get('torch', '?')}, torchvision={v_info.get('torchvision', '?')}, "
                    f"timm={v_info.get('timm', '?')}, cuda={v_info.get('cuda_available', False)}"
                )
                if self._abort_if_cancelled():
                    return

                merged, merge_err = _atomic_copy_package_into_dir(staging_dir, self.target_dir)
                if not merged:
                    self._finish(False, f"合并补装依赖到活动目录失败（已自动回滚，旧环境未受损）：{merge_err}", "permission_or_lock")
                    return
                self.actual_install_dir = self.target_dir
                loaded_ai = any(k in sys.modules for k in ALL_VERIFIED_PACKAGES)
                other_slot_attached = any(
                    _norm_path(p) != _norm_path(self.target_dir) for p in _ATTACHED_EXTERNAL_SLOTS
                )
                if loaded_ai or other_slot_attached:
                    self.needs_restart = True
                    self._finish(True, "已增量补装缺失依赖并验证通过（未重装 PyTorch），请重启 Bare3D 使变更生效。")
                else:
                    attach_external_ai_site_packages([self.target_dir])
                    recheck = check_ai_runtime_status(probe_installer=False, verify_record=False)
                    if recheck.is_ready:
                        self._finish(True, "已增量补装缺失依赖并验证通过（保留原有 PyTorch）。")
                    else:
                        self.needs_restart = True
                        self._finish(True, "已增量补装缺失依赖并验证通过（未重装 PyTorch），请重启 Bare3D 使变更生效。")
                return

            # 全量或修复安装：完全在独立 staging_dir 执行，旧活动目录零破坏
            self._emit(f"步骤 1/3：安装 PyTorch + Torchvision ({self.cuda_tag}) · 索引: {torch_index}")
            ok1, ek1, emsg1 = self._run_step_with_fallback(
                base_cmd, staging_dir, ["torch", "torchvision"], torch_index, official_torch_index, no_deps=False, step_label="PyTorch 安装"
            )
            if not ok1:
                self._finish(False, emsg1, ek1)
                return

            self._emit(f"步骤 2/3：安装推理辅助依赖 ({', '.join(plan.aux_packages)}) · 镜像: {pypi_url}")
            ok2, ek2, emsg2 = self._run_step_with_fallback(
                base_cmd, staging_dir, plan.aux_packages, pypi_url, official_pypi, no_deps=False, step_label="辅助依赖安装"
            )
            if not ok2:
                self._finish(False, emsg2, ek2)
                return

            self._emit(f"步骤 3/3：安装 timm（--no-deps，保护 PyTorch {self.cuda_tag}）")
            ok3, ek3, emsg3 = self._run_step_with_fallback(
                base_cmd, staging_dir, ["timm"], pypi_url, official_pypi, no_deps=True, step_label="timm 安装"
            )
            if not ok3:
                self._finish(False, emsg3, ek3)
                return

            if self._abort_if_cancelled():
                return

            self._emit("正在使用 python -I -S 严格校验暂存目录完整性、包来源与导入...")
            v_ok, v_info, v_err = verify_staging_environment(
                [staging_dir],
                expected_cuda_tag=self.cuda_tag,
                verify_python_cmd=verify_py_cmd,
                check_record=True,
                is_cancelled=lambda: self._cancelled,
                proc_setter=self._set_proc,
            )
            if self._abort_if_cancelled():
                return
            if not v_ok:
                self._finish(False, v_err, "verify_failed")
                return

            self._emit(
                f"验证通过：torch={v_info.get('torch', '?')}, torchvision={v_info.get('torchvision', '?')}, "
                f"timm={v_info.get('timm', '?')}, cuda={v_info.get('cuda_available', False)}"
            )
            if self._abort_if_cancelled():
                return

            # 原子切换：重命名 staging_dir -> 正式槽位，再原子更新 active_pyXY.txt
            final_slot = os.path.join(base_dir, f"{py_tag}_r{int(time.time())}_{uuid.uuid4().hex[:4]}")
            ai_loaded = any(k in sys.modules for k in ALL_VERIFIED_PACKAGES)
            old_slot_attached = any(
                _norm_path(p) != _norm_path(final_slot) for p in _ATTACHED_EXTERNAL_SLOTS
            )
            os.replace(staging_dir, final_slot)
            staging_dir = ""
            set_active_ai_deps_dir(final_slot)
            self.actual_install_dir = final_slot

            if ai_loaded or old_slot_attached:
                self.needs_restart = True
                self._finish(
                    True,
                    f"AI 深度推理环境（{self.cuda_tag}）已在隔离槽位安装并验证通过，请重启 Bare3D 使新环境生效。",
                )
            else:
                attach_external_ai_site_packages([final_slot])
                recheck = check_ai_runtime_status(probe_installer=False, verify_record=False)
                if recheck.is_ready:
                    self._finish(True, f"AI 深度推理环境（{self.cuda_tag}）安装并验证通过，现在即可使用深度图版 3D 功能。")
                else:
                    self.needs_restart = True
                    self._finish(
                        True,
                        f"AI 深度推理环境（{self.cuda_tag}）已安装并验证通过，请重启 Bare3D 使新环境生效。",
                    )
        except Exception as exc:
            ek, emsg = classify_install_error(f"{type(exc).__name__}: {exc}", -1, cancelled=self._cancelled)
            self._finish(False, emsg, ek)
        finally:
            if staging_dir and os.path.isdir(staging_dir):
                self._emit(f"清理未激活的暂存目录（保留原有环境）: {staging_dir}")
                _rmtree_safe(staging_dir)
            lock.release()
            self._close_log_file()
            final_ok, final_msg = (
                self._final_result
                if self._final_result is not None
                else (False, "安装过程意外中止，原有可用环境未被改动")
            )
            self.finished_signal.emit(final_ok, final_msg)
