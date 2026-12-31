"""应用配置模型与本地 JSON 持久化管理。"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


def _is_packaged() -> bool:
    return bool(getattr(sys, "frozen", False) or "__compiled__" in globals())


def _get_app_root() -> Path:
    if _is_packaged():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def _get_user_data_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return Path(local_app_data) / "Bare3D"


def get_bundled_models_dir() -> str:
    """返回随程序安装的预置模型目录（打包环境下可能只读）。"""
    return str(_get_app_root() / "models")


def get_user_models_dir() -> str:
    """返回当前用户可写的默认模型目录（开发模式仍使用项目根目录 models/）。"""
    if not _is_packaged():
        return get_bundled_models_dir()
    user_models = _get_user_data_dir() / "models"
    user_models.mkdir(parents=True, exist_ok=True)
    return str(user_models)


def is_directory_writable(path: str) -> bool:
    """检测目录是否实际可创建并写入文件（避免 Program Files 只读导致下载失败）。"""
    if not path:
        return False
    probe = None
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, f".bare3d_write_test_{os.getpid()}")
        with open(probe, "wb") as f:
            f.write(b"1")
        return True
    except OSError:
        return False
    finally:
        if probe and os.path.exists(probe):
            try:
                os.remove(probe)
            except OSError:
                pass


def resolve_writable_models_dir(configured_dir: str = "") -> str:
    """返回实际可写的模型写入/下载目录；若配置目录只读则自动回退到用户目录。"""
    cand = (configured_dir or "").strip()
    if cand and is_directory_writable(cand):
        return cand
    return get_user_models_dir()


def get_model_search_dirs(primary_models_dir: str = "") -> list[str]:
    """返回按优先级排列的去重模型扫描目录（用户目录/配置目录优先，随包预置目录只读兜底）。"""
    candidates = [
        (primary_models_dir or "").strip(),
        get_user_models_dir() if _is_packaged() else "",
        get_bundled_models_dir(),
    ]
    seen: set[str] = set()
    result: list[str] = []
    for raw in candidates:
        if not raw:
            continue
        norm = os.path.normcase(os.path.abspath(raw))
        if norm in seen:
            continue
        seen.add(norm)
        result.append(raw)
    return result


def _default_models_dir() -> str:
    # 打包环境默认始终使用用户可写目录，安装目录中的预置权重通过只读搜索路径复用
    return get_user_models_dir()


def _detect_system_ffmpeg() -> str:
    # 1. 优先查找随包内置的 ffmpeg/bin/ffmpeg.exe
    app_root = _get_app_root()
    for cand in (
        app_root / "ffmpeg" / "bin" / "ffmpeg.exe",
        app_root / "ffmpeg" / "ffmpeg.exe",
    ):
        if cand.is_file():
            return str(cand)
    # 2. 回退系统 PATH
    found = shutil.which("ffmpeg")
    return found if found else ""


@dataclass
class AppConfig:
    """Bare3D 全局配置。"""

    ffmpeg_path: str = ""
    parallax_hw_accel: str = "cpu"  # cpu | nvidia | amd | qsv
    ffmpeg_hw_accel: str = "cpu"  # cpu | cuda | d3d11va | dxva2 | qsv | opencl | vulkan
    depth_hw_accel: str = "cpu"  # cpu | cuda
    stereo_hw_accel: str = "cpu"  # cpu | cuda | opencl
    stereo_parallel: bool = True
    stereo_workers: int = max(1, multiprocessing.cpu_count() - 1)
    models_dir: str = ""
    theme_mode: str = "auto"  # auto | light | dark
    theme_color: str = "#0078D4"
    # 深度图版常用参数持久化
    depth_quality_preset: str = "balanced"  # fast | balanced | high_quality
    depth_device_preset: int = 0
    depth_shift_slider: int = 50
    depth_convergence: float = 0.50
    depth_sbs_mode: str = "full"  # full | half
    depth_output_dir: str = ""
    # 在线更新配置（GitHub Releases API + 可选镜像加速前缀）
    update_repo: str = "liberalchang/Bare3D"
    update_mirror_prefix: str = ""
    auto_check_update: bool = True

    def ensure_defaults(self) -> None:
        if not self.ffmpeg_path or not os.path.exists(self.ffmpeg_path):
            detected = _detect_system_ffmpeg()
            if detected:
                self.ffmpeg_path = detected
        if not self.models_dir:
            self.models_dir = _default_models_dir()
        max_cpu = max(1, multiprocessing.cpu_count())
        self.stereo_workers = max(1, min(self.stereo_workers, max_cpu))

    @property
    def ffprobe_path(self) -> str:
        if not self.ffmpeg_path:
            found = shutil.which("ffprobe")
            return found if found else ""
        p = Path(self.ffmpeg_path)
        candidate = p.with_name("ffprobe.exe" if p.suffix.lower() == ".exe" else "ffprobe")
        if candidate.exists():
            return str(candidate)
        found = shutil.which("ffprobe")
        return found if found else str(candidate)


class ConfigManager:
    """负责加载与保存用户配置（开发模式存项目根目录，打包模式存 %LOCALAPPDATA%\\Bare3D\\config.json）。"""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        if config_path is None:
            if _is_packaged():
                user_dir = _get_user_data_dir()
                user_dir.mkdir(parents=True, exist_ok=True)
                config_path = user_dir / "config.json"
            else:
                config_path = _get_app_root() / ".bare3d_config.json"
        self.config_path = config_path
        self.config = self.load()

    def load(self) -> AppConfig:
        cfg = AppConfig()
        if self.config_path.exists():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                valid_fields = {f for f in asdict(cfg).keys()}
                for key, value in data.items():
                    if key in valid_fields:
                        setattr(cfg, key, value)
            except Exception:
                pass
        cfg.ensure_defaults()
        return cfg

    def save(self) -> None:
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(
                json.dumps(asdict(self.config), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
