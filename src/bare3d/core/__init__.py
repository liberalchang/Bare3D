"""Bare3D 核心视频处理与硬件检测引擎。"""

from .crop_calculator import CropMethod, CropParams, VideoInfo, calculate_crop_params, closest_ratio_label
from .depth_pipeline import DepthPipelineConfig, DepthPipelineWorker
from .depth_worker import DepthMapWorker, describe_model, detect_model_family, resolve_model_file, scan_local_models
from .ffmpeg_service import FFmpegService, VideoCropWorker, VideoMergeWorker
from .hardware import (
    GpuDiagnosticsWorker,
    HardwareCheckWorker,
    HardwareReport,
    OptimalHardwareProfile,
    collect_gpu_diagnostics,
)
from .parallax_worker import ParallaxConfig, ParallaxWorker
from .stereo_worker import (
    STEREO_ENGINE_GPU_GRID,
    STEREO_ENGINE_NEURAL_MLBW,
    STEREO_ENGINE_OPENCV_CPU,
    StereoViewGenerator,
    StereoViewWorker,
    scan_stereo_models,
)
from .temporal_depth import TemporalDepthStabilizer

__all__ = [
    "CropMethod",
    "CropParams",
    "VideoInfo",
    "calculate_crop_params",
    "closest_ratio_label",
    "DepthPipelineConfig",
    "DepthPipelineWorker",
    "DepthMapWorker",
    "describe_model",
    "detect_model_family",
    "resolve_model_file",
    "scan_local_models",
    "FFmpegService",
    "VideoCropWorker",
    "VideoMergeWorker",
    "GpuDiagnosticsWorker",
    "HardwareCheckWorker",
    "HardwareReport",
    "OptimalHardwareProfile",
    "collect_gpu_diagnostics",
    "ParallaxConfig",
    "ParallaxWorker",
    "STEREO_ENGINE_GPU_GRID",
    "STEREO_ENGINE_NEURAL_MLBW",
    "STEREO_ENGINE_OPENCV_CPU",
    "StereoViewGenerator",
    "StereoViewWorker",
    "scan_stereo_models",
    "TemporalDepthStabilizer",
]
