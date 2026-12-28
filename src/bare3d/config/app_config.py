"""应用配置模型与本地 JSON 持久化管理。"""

from __future__ import annotations

import json
import multiprocessing
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


def _default_models_dir() -> str:
    # 优先使用项目根目录下的 models 文件夹
    project_root = Path(__file__).resolve().parents[3]
    models_dir = project_root / "models"
    return str(models_dir)


def _detect_system_ffmpeg() -> str:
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

    def ensure_defaults(self) -> None:
        if not self.ffmpeg_path:
            self.ffmpeg_path = _detect_system_ffmpeg()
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
    """负责加载与保存用户配置到项目根目录的 `.bare3d_config.json`。"""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        if config_path is None:
            project_root = Path(__file__).resolve().parents[3]
            config_path = project_root / ".bare3d_config.json"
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
            self.config_path.write_text(
                json.dumps(asdict(self.config), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
