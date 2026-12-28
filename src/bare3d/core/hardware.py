"""统一硬件加速探测与 GPU/FFmpeg 诊断信息收集。"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List

from PySide6.QtCore import QThread, Signal

from .subprocess_utils import hidden_subprocess_kwargs


@dataclass
class HardwareReport:
    """系统硬件加速能力探测结果。"""

    ffmpeg_valid: bool = False
    ffmpeg_encoders: List[str] = field(default_factory=lambda: ["cpu"])
    ffmpeg_hwaccels: List[str] = field(default_factory=lambda: ["cpu"])
    torch_cuda_available: bool = False
    cuda_device_name: str = ""
    opencv_cuda_available: bool = False
    opencv_cuda_count: int = 0


def collect_gpu_diagnostics(ffmpeg_path: str) -> Dict[str, str]:
    """收集 FFmpeg 版本与 NVIDIA/AMD/Intel 编码器及硬件加速详细诊断文本。"""
    if not ffmpeg_path or not os.path.exists(ffmpeg_path):
        return {
            "ffmpeg": "未配置有效的 FFmpeg 可执行文件路径。",
            "nvidia": "请先配置 FFmpeg 路径。",
            "amd": "请先配置 FFmpeg 路径。",
            "intel": "请先配置 FFmpeg 路径。",
        }

    kwargs = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        **hidden_subprocess_kwargs(),
    }

    def _run(args: List[str]) -> subprocess.CompletedProcess:
        return subprocess.run([ffmpeg_path, *args], **kwargs)

    version_res = _run(["-version"])
    hwaccels_res = _run(["-hide_banner", "-hwaccels"])
    nvenc_res = _run(["-hide_banner", "-h", "encoder=h264_nvenc"])
    amf_res = _run(["-hide_banner", "-h", "encoder=h264_amf"])
    qsv_res = _run(["-hide_banner", "-h", "encoder=h264_qsv"])

    nvidia_lines = []
    if nvenc_res.returncode == 0 and nvenc_res.stdout.strip():
        nvidia_lines.append("=== h264_nvenc 编码器信息 ===\n" + nvenc_res.stdout.strip())
    else:
        nvidia_lines.append("未检测到 NVIDIA h264_nvenc 编码器支持。")
    nvidia_lines.append(
        "\n=== FFmpeg 支持的硬件加速方法 ===\n"
        + (hwaccels_res.stdout.strip() if hwaccels_res.returncode == 0 else "无法获取")
    )

    try:
        import torch

        if torch.cuda.is_available():
            nvidia_lines.append(
                f"\n=== PyTorch CUDA ===\nCUDA 版本: {torch.version.cuda}\n设备: {torch.cuda.get_device_name(0)}"
            )
        else:
            nvidia_lines.append("\n=== PyTorch CUDA ===\nPyTorch 已安装，但当前不可用 CUDA。")
    except ImportError:
        nvidia_lines.append("\n=== PyTorch CUDA ===\n未安装 PyTorch（深度图版需要安装 torch）。")

    return {
        "ffmpeg": version_res.stdout.strip() or version_res.stderr.strip() or "无法读取版本信息",
        "nvidia": "\n".join(nvidia_lines),
        "amd": amf_res.stdout.strip() if amf_res.returncode == 0 and amf_res.stdout.strip() else "未检测到 AMD h264_amf 编码器支持。",
        "intel": qsv_res.stdout.strip() if qsv_res.returncode == 0 and qsv_res.stdout.strip() else "未检测到 Intel h264_qsv 编码器支持。",
    }


class HardwareCheckWorker(QThread):
    """后台探测 FFmpeg 编码器/硬件解码、PyTorch CUDA 与 OpenCV CUDA 支持。"""

    report_ready = Signal(object)  # HardwareReport
    log_message = Signal(str)

    def __init__(self, ffmpeg_path: str = "", parent=None) -> None:
        super().__init__(parent)
        self.ffmpeg_path = ffmpeg_path

    def run(self) -> None:
        report = HardwareReport()
        self.log_message.emit("开始探测系统硬件加速支持...")

        if self.ffmpeg_path and os.path.exists(self.ffmpeg_path):
            report.ffmpeg_valid = True
            self.log_message.emit(f"检测到 FFmpeg: {self.ffmpeg_path}")
            kwargs = {
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                **hidden_subprocess_kwargs(),
            }

            # 1. 探测视差编码器 (nvenc / amf / qsv)
            try:
                enc_res = subprocess.run([self.ffmpeg_path, "-hide_banner", "-encoders"], **kwargs)
                enc_out = enc_res.stdout + enc_res.stderr
                if "h264_nvenc" in enc_out:
                    report.ffmpeg_encoders.append("nvidia")
                    self.log_message.emit("FFmpeg 支持编码器: h264_nvenc (NVIDIA)")
                if "h264_amf" in enc_out:
                    report.ffmpeg_encoders.append("amd")
                    self.log_message.emit("FFmpeg 支持编码器: h264_amf (AMD)")
                if "h264_qsv" in enc_out:
                    report.ffmpeg_encoders.append("qsv")
                    self.log_message.emit("FFmpeg 支持编码器: h264_qsv (Intel QSV)")
            except Exception as exc:
                self.log_message.emit(f"检测 FFmpeg 编码器失败: {exc}")

            # 2. 探测通用硬件加速解码
            try:
                hw_res = subprocess.run([self.ffmpeg_path, "-hide_banner", "-hwaccels"], **kwargs)
                hw_out = (hw_res.stdout + hw_res.stderr).lower()
                for accel in ("cuda", "d3d11va", "dxva2", "qsv", "opencl", "vulkan"):
                    if accel in hw_out:
                        report.ffmpeg_hwaccels.append(accel)
                        self.log_message.emit(f"FFmpeg 支持硬件加速: {accel}")
            except Exception as exc:
                self.log_message.emit(f"检测 FFmpeg 硬件加速失败: {exc}")
        else:
            self.log_message.emit("未配置有效的 FFmpeg 路径，请先在设置中指定 ffmpeg.exe")

        # 3. 探测 PyTorch CUDA
        try:
            import torch

            if torch.cuda.is_available():
                report.torch_cuda_available = True
                report.cuda_device_name = f"CUDA {torch.version.cuda} · {torch.cuda.get_device_name(0)}"
                self.log_message.emit(f"检测到 PyTorch CUDA: {report.cuda_device_name}")
            else:
                self.log_message.emit("PyTorch CUDA 不可用，深度图推理将使用 CPU")
        except ImportError:
            self.log_message.emit("未安装 PyTorch，深度图推理暂不可用")
        except Exception as exc:
            self.log_message.emit(f"检测 PyTorch CUDA 出错: {exc}")

        # 4. 探测 OpenCV CUDA
        try:
            import cv2

            if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                report.opencv_cuda_available = True
                report.opencv_cuda_count = cv2.cuda.getCudaEnabledDeviceCount()
                self.log_message.emit(f"检测到 OpenCV CUDA 可用，设备数: {report.opencv_cuda_count}")
        except ImportError:
            pass
        except Exception:
            pass

        self.report_ready.emit(report)
