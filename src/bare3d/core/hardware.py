"""统一硬件加速探测、主机最优配置推荐与异步 GPU/FFmpeg 诊断收集。"""

from __future__ import annotations

import json
import multiprocessing
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from PySide6.QtCore import QThread, Signal

from .subprocess_utils import hidden_subprocess_kwargs


@dataclass
class OptimalHardwareProfile:
    """根据当前主机硬件自动计算的最优加速配置。"""

    parallax_hw_accel: str = "cpu"  # cpu | nvidia | amd | qsv
    ffmpeg_hw_accel: str = "cpu"  # cpu | cuda | d3d11va | dxva2 | qsv | opencl | vulkan
    depth_hw_accel: str = "cpu"  # cpu | cuda
    stereo_hw_accel: str = "cpu"  # cpu | cuda | opencl
    stereo_parallel: bool = True
    stereo_workers: int = 4
    summary: str = ""


@dataclass
class HardwareReport:
    """系统硬件加速能力探测结果。"""

    ffmpeg_valid: bool = False
    ffmpeg_encoders: List[str] = field(default_factory=lambda: ["cpu"])
    ffmpeg_hwaccels: List[str] = field(default_factory=lambda: ["cpu"])
    host_gpus: List[str] = field(default_factory=list)
    cpu_count: int = field(default_factory=lambda: max(1, multiprocessing.cpu_count()))
    torch_installed: bool = False
    torch_cuda_available: bool = False
    cuda_device_name: str = ""
    opencv_cuda_available: bool = False
    opencv_cuda_count: int = 0
    optimal: OptimalHardwareProfile = field(default_factory=OptimalHardwareProfile)


def _safe_run(cmd: List[str], timeout: float = 8.0) -> Optional[subprocess.CompletedProcess]:
    """带严格超时和隐藏窗口的安全子进程调用，防止界面卡死。"""
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **hidden_subprocess_kwargs(),
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return None


def _detect_host_gpus() -> List[str]:
    """检测本机实际安装的 GPU 名称列表（快速非阻塞）。"""
    gpus: List[str] = []

    # 1. 优先用 nvidia-smi 精确识别 NVIDIA 显卡
    nv_res = _safe_run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        timeout=5.0,
    )
    if nv_res and nv_res.returncode == 0:
        for line in nv_res.stdout.splitlines():
            name = line.strip()
            if name and name not in gpus:
                gpus.append(name)

    # 2. Windows 下通过 PowerShell CIM 补充检测 Intel / AMD 显卡
    if platform.system() == "Windows":
        ps_res = _safe_run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join \"`n\"",
            ],
            timeout=6.0,
        )
        if ps_res and ps_res.returncode == 0:
            for line in ps_res.stdout.splitlines():
                name = line.strip()
                if name and name not in gpus:
                    gpus.append(name)

    return gpus


def _probe_python_ml_runtime_in_process() -> Dict[str, object]:
    """在当前进程内直接探测 PyTorch CUDA 与 OpenCV CUDA（兼容 Nuitka 打包与外置 ai_deps）。"""
    from .ai_env_manager import TORCH_IMPORT_LOCK, _is_external_torch_intact, attach_external_ai_site_packages

    attach_external_ai_site_packages()
    res: Dict[str, object] = {
        "torch_installed": False,
        "torch_cuda": False,
        "cuda_name": "",
        "cv2_cuda": False,
        "cv2_cuda_count": 0,
    }
    try:
        if _is_external_torch_intact():
            with TORCH_IMPORT_LOCK:
                import torch

                res["torch_installed"] = True
                if torch.cuda.is_available():
                    res["torch_cuda"] = True
                    res["cuda_name"] = f"CUDA {torch.version.cuda} · {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    try:
        import cv2

        if hasattr(cv2, "cuda"):
            cnt = int(cv2.cuda.getCudaEnabledDeviceCount())
            res["cv2_cuda"] = cnt > 0
            res["cv2_cuda_count"] = cnt
    except Exception:
        pass
    return res


def _probe_python_ml_runtime() -> Dict[str, object]:
    """探测 PyTorch CUDA 与 OpenCV CUDA。

    - 打包环境（Nuitka / PyInstaller）：`sys.executable` 为 Bare3D.exe，不支持 `-c`，必须进程内探测（挂载 ai_deps 后）。
    - 源码开发环境：优先独立子进程探测；若未发现 torch 则补充进程内探测（覆盖外置 ai_deps）。
    """
    is_packaged = bool(getattr(sys, "frozen", False) or "__compiled__" in globals())
    if is_packaged:
        return _probe_python_ml_runtime_in_process()

    probe_code = (
        "import json\n"
        "res = {'torch_installed': False, 'torch_cuda': False, 'cuda_name': '', 'cv2_cuda': False, 'cv2_cuda_count': 0}\n"
        "try:\n"
        "    import torch\n"
        "    res['torch_installed'] = True\n"
        "    if torch.cuda.is_available():\n"
        "        res['torch_cuda'] = True\n"
        "        res['cuda_name'] = f'CUDA {torch.version.cuda} · {torch.cuda.get_device_name(0)}'\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    import cv2\n"
        "    if hasattr(cv2, 'cuda'):\n"
        "        cnt = int(cv2.cuda.getCudaEnabledDeviceCount())\n"
        "        res['cv2_cuda'] = cnt > 0\n"
        "        res['cv2_cuda_count'] = cnt\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps(res, ensure_ascii=True))\n"
    )
    res = _safe_run([sys.executable, "-c", probe_code], timeout=15.0)
    if res and res.returncode == 0:
        for line in reversed(res.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    if parsed.get("torch_installed"):
                        return parsed
                except json.JSONDecodeError:
                    pass
    return _probe_python_ml_runtime_in_process()


def compute_optimal_profile(report: HardwareReport) -> OptimalHardwareProfile:
    """结合本机真实 GPU、FFmpeg 编码器/解码器与 ML 运行时推荐最优硬件配置。"""
    gpu_blob = " ".join(report.host_gpus).lower()
    has_nvidia = "nvidia" in gpu_blob or report.torch_cuda_available
    has_amd = "amd" in gpu_blob or "radeon" in gpu_blob
    has_intel = "intel" in gpu_blob

    # 1. 视差版编码加速
    if has_nvidia and "nvidia" in report.ffmpeg_encoders:
        parallax_hw = "nvidia"
    elif has_amd and "amd" in report.ffmpeg_encoders:
        parallax_hw = "amd"
    elif has_intel and "qsv" in report.ffmpeg_encoders:
        parallax_hw = "qsv"
    else:
        parallax_hw = "cpu"

    # 2. FFmpeg 通用硬件解码/滤镜加速
    if has_nvidia and "cuda" in report.ffmpeg_hwaccels:
        ffmpeg_hw = "cuda"
    elif "d3d11va" in report.ffmpeg_hwaccels and (has_nvidia or has_amd or has_intel):
        ffmpeg_hw = "d3d11va"
    elif has_intel and "qsv" in report.ffmpeg_hwaccels:
        ffmpeg_hw = "qsv"
    elif "dxva2" in report.ffmpeg_hwaccels and (has_nvidia or has_amd or has_intel):
        ffmpeg_hw = "dxva2"
    else:
        ffmpeg_hw = "cpu"

    # 3. 深度图 AI 推理设备
    depth_hw = "cuda" if report.torch_cuda_available else "cpu"

    # 4. 立体视图生成加速与线程数（已迁至 PyTorch GPU grid_sample，优先识别 PyTorch CUDA）
    if report.torch_cuda_available or report.opencv_cuda_available:
        stereo_hw = "cuda"
        stereo_parallel = False
    else:
        stereo_hw = "cpu"
        stereo_parallel = True

    optimal_workers = max(1, min(12, report.cpu_count - 1 if report.cpu_count > 2 else report.cpu_count))

    summary = (
        f"视差编码: {parallax_hw.upper()} · FFmpeg: {ffmpeg_hw.upper()} · "
        f"深度模型: {depth_hw.upper()} · 立体视图: {stereo_hw.upper()}"
        + (f" ({optimal_workers} 线程)" if stereo_parallel else "")
    )

    return OptimalHardwareProfile(
        parallax_hw_accel=parallax_hw,
        ffmpeg_hw_accel=ffmpeg_hw,
        depth_hw_accel=depth_hw,
        stereo_hw_accel=stereo_hw,
        stereo_parallel=stereo_parallel,
        stereo_workers=optimal_workers,
        summary=summary,
    )


def collect_gpu_diagnostics(ffmpeg_path: str) -> Dict[str, str]:
    """收集 FFmpeg 版本与 NVIDIA/AMD/Intel 编码器及硬件加速详细诊断文本（全超时保护）。"""
    if not ffmpeg_path or not os.path.exists(ffmpeg_path):
        return {
            "ffmpeg": "未配置有效的 FFmpeg 可执行文件路径。",
            "nvidia": "请先配置 FFmpeg 路径。",
            "amd": "请先配置 FFmpeg 路径。",
            "intel": "请先配置 FFmpeg 路径。",
        }

    version_res = _safe_run([ffmpeg_path, "-version"], timeout=8.0)
    hwaccels_res = _safe_run([ffmpeg_path, "-hide_banner", "-hwaccels"], timeout=8.0)
    nvenc_res = _safe_run([ffmpeg_path, "-hide_banner", "-h", "encoder=h264_nvenc"], timeout=8.0)
    amf_res = _safe_run([ffmpeg_path, "-hide_banner", "-h", "encoder=h264_amf"], timeout=8.0)
    qsv_res = _safe_run([ffmpeg_path, "-hide_banner", "-h", "encoder=h264_qsv"], timeout=8.0)
    ml_info = _probe_python_ml_runtime()
    gpus = _detect_host_gpus()

    nvidia_lines = []
    if gpus:
        nvidia_lines.append("=== 本机检测到的 GPU ===\n" + "\n".join(f"- {g}" for g in gpus))
    if nvenc_res and nvenc_res.returncode == 0 and nvenc_res.stdout.strip():
        nvidia_lines.append("\n=== h264_nvenc 编码器信息 ===\n" + nvenc_res.stdout.strip())
    else:
        nvidia_lines.append("\n未检测到 NVIDIA h264_nvenc 编码器支持。")
    nvidia_lines.append(
        "\n=== FFmpeg 支持的硬件加速方法 ===\n"
        + (hwaccels_res.stdout.strip() if hwaccels_res and hwaccels_res.returncode == 0 else "无法获取")
    )
    if ml_info.get("torch_cuda"):
        nvidia_lines.append(f"\n=== PyTorch CUDA ===\n可用：{ml_info.get('cuda_name')}")
    elif ml_info.get("torch_installed"):
        nvidia_lines.append("\n=== PyTorch CUDA ===\nPyTorch 已安装，但当前不可用 CUDA。")
    else:
        nvidia_lines.append("\n=== PyTorch CUDA ===\n未安装 PyTorch（深度图版需要安装 torch）。")

    return {
        "ffmpeg": (version_res.stdout.strip() or version_res.stderr.strip()) if version_res else "读取超时或失败",
        "nvidia": "\n".join(nvidia_lines),
        "amd": amf_res.stdout.strip()
        if amf_res and amf_res.returncode == 0 and amf_res.stdout.strip()
        else "未检测到 AMD h264_amf 编码器支持。",
        "intel": qsv_res.stdout.strip()
        if qsv_res and qsv_res.returncode == 0 and qsv_res.stdout.strip()
        else "未检测到 Intel h264_qsv 编码器支持。",
    }


class HardwareCheckWorker(QThread):
    """后台非阻塞探测本机 GPU、FFmpeg 编码器/硬件解码、PyTorch CUDA 与 OpenCV CUDA。"""

    report_ready = Signal(object)  # HardwareReport
    log_message = Signal(str)

    def __init__(self, ffmpeg_path: str = "", auto_apply: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.ffmpeg_path = ffmpeg_path
        self.auto_apply = auto_apply

    def run(self) -> None:
        report = HardwareReport()
        self.log_message.emit("开始探测当前主机硬件环境（非阻塞模式）...")

        # 1. 检测本机真实 GPU
        report.host_gpus = _detect_host_gpus()
        if report.host_gpus:
            self.log_message.emit(f"检测到本机 GPU: {', '.join(report.host_gpus)}")
        else:
            self.log_message.emit("未检测到独立 GPU，将评估 CPU/核显加速能力")

        # 2. 探测 FFmpeg 编码器与硬件加速方法
        if self.ffmpeg_path and os.path.exists(self.ffmpeg_path):
            report.ffmpeg_valid = True
            self.log_message.emit(f"检测到 FFmpeg: {self.ffmpeg_path}")

            enc_res = _safe_run([self.ffmpeg_path, "-hide_banner", "-encoders"], timeout=8.0)
            if enc_res and enc_res.returncode == 0:
                enc_out = enc_res.stdout + enc_res.stderr
                if "h264_nvenc" in enc_out:
                    report.ffmpeg_encoders.append("nvidia")
                if "h264_amf" in enc_out:
                    report.ffmpeg_encoders.append("amd")
                if "h264_qsv" in enc_out:
                    report.ffmpeg_encoders.append("qsv")
                self.log_message.emit(f"FFmpeg 可用编码器: {', '.join(report.ffmpeg_encoders)}")
            else:
                self.log_message.emit("检测 FFmpeg 编码器超时或失败，默认使用 CPU")

            hw_res = _safe_run([self.ffmpeg_path, "-hide_banner", "-hwaccels"], timeout=8.0)
            if hw_res and hw_res.returncode == 0:
                hw_out = (hw_res.stdout + hw_res.stderr).lower()
                for accel in ("cuda", "d3d11va", "dxva2", "qsv", "opencl", "vulkan"):
                    if accel in hw_out:
                        report.ffmpeg_hwaccels.append(accel)
                self.log_message.emit(f"FFmpeg 可用硬件加速: {', '.join(report.ffmpeg_hwaccels)}")
            else:
                self.log_message.emit("检测 FFmpeg 硬件加速超时或失败，默认使用 CPU")
        else:
            self.log_message.emit("未配置有效的 FFmpeg 路径，请先指定 ffmpeg.exe")

        # 3. 独立子进程探测 PyTorch / OpenCV CUDA（彻底避免主进程卡死）
        ml_info = _probe_python_ml_runtime()
        report.torch_installed = bool(ml_info.get("torch_installed"))
        report.torch_cuda_available = bool(ml_info.get("torch_cuda"))
        report.cuda_device_name = str(ml_info.get("cuda_name") or "")
        report.opencv_cuda_available = bool(ml_info.get("cv2_cuda"))
        report.opencv_cuda_count = int(ml_info.get("cv2_cuda_count") or 0)

        if report.torch_cuda_available:
            self.log_message.emit(f"PyTorch CUDA 就绪: {report.cuda_device_name}")
        elif report.torch_installed:
            self.log_message.emit("PyTorch 已安装但 CUDA 不可用，深度图推理将使用 CPU")
        else:
            self.log_message.emit("未安装 PyTorch，深度图推理暂不可用")

        if report.opencv_cuda_available:
            self.log_message.emit(f"OpenCV CUDA 可用，设备数: {report.opencv_cuda_count}")

        # 4. 计算当前主机最优推荐配置
        report.optimal = compute_optimal_profile(report)
        self.log_message.emit(f"主机最优硬件配置建议: {report.optimal.summary}")

        self.report_ready.emit(report)


class GpuDiagnosticsWorker(QThread):
    """后台采集 GPU 与 FFmpeg 详细诊断文本，避免阻塞主界面。"""

    diagnostics_ready = Signal(dict)

    def __init__(self, ffmpeg_path: str, parent=None) -> None:
        super().__init__(parent)
        self.ffmpeg_path = ffmpeg_path

    def run(self) -> None:
        data = collect_gpu_diagnostics(self.ffmpeg_path)
        self.diagnostics_ready.emit(data)
