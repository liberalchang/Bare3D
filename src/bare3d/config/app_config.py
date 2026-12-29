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


def _default_models_dir() -> str:
    app_models = _get_app_root() / "models"
    if not _is_packaged():
        return str(app_models)
    # 打包环境：若安装目录 models/ 已有权重则优先复用；否则使用用户可写的 %LOCALAPPDATA%\Bare3D\models
    if app_models.is_dir():
        has_weights = any(
            p.suffix.lower() in (".pt", ".pth") for p in app_models.iterdir() if p.is_file()
        )
        if has_weights:
            return str(app_models)
    user_models = _get_user_data_dir() / "models"
    user_models.mkdir(parents=True, exist_ok=True)
    return str(user_models)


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
