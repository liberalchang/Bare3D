"""深度图版 AI 深度估计引擎（支持本地 models/ 目录扫描与 MiDaS / Torch 推理）。"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
from PySide6.QtCore import QThread, Signal

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int], None]
CancelCheck = Callable[[], bool]

NO_MODEL_PLACEHOLDER = "未找到模型（请将 .pt/.pth 放入 models 目录）"


def scan_local_models(models_dir: str) -> List[str]:
    """扫描本地模型目录中的 .pt / .pth 模型文件，返回模型名称列表。"""
    os.makedirs(models_dir, exist_ok=True)
    found: List[str] = []

    default_pt = os.path.join(models_dir, "dpt_swin2_large_384.pt")
    if os.path.exists(default_pt):
        found.append("dpt_swin2_large_384")

    for name in sorted(os.listdir(models_dir)):
        if name.lower().endswith((".pt", ".pth")):
            stem = os.path.splitext(name)[0]
            if stem not in found:
                found.append(stem)

    if os.path.exists(os.path.join(models_dir, "depth_anything_v2.pt")) and "Depth-Anything-V2" not in found:
        found.append("Depth-Anything-V2")

    return found


class DepthEstimator:
    """无 UI 依赖的深度学习深度图生成器。"""

    def __init__(self, models_dir: str, model_type: str, hardware_accel: str = "cpu") -> None:
        self.models_dir = models_dir
        self.model_type = model_type
        self.hardware_accel = hardware_accel.lower()
        self.model = None
        self.transform = None
        self.uses_midas_transform = False

    def _resolve_model_path(self) -> Optional[str]:
        if self.model_type == "Depth-Anything-V2":
            p = os.path.join(self.models_dir, "depth_anything_v2.pt")
            return p if os.path.exists(p) else None
        for ext in (".pt", ".pth"):
            p = os.path.join(self.models_dir, f"{self.model_type}{ext}")
            if os.path.exists(p):
                return p
        return None

    def load_model(self, log: Optional[LogCallback] = None) -> bool:
        try:
            import cv2
            import torch
        except ImportError as exc:
            if log:
                log(f"缺少深度图推理依赖（需安装 torch / torchvision / opencv-python）: {exc}")
            return False

        device = torch.device(
            "cuda" if ("cuda" in self.hardware_accel and torch.cuda.is_available()) else "cpu"
        )
        if log:
            log(f"深度模型推理设备: {device} (CUDA 可用: {torch.cuda.is_available()})")

        model_path = self._resolve_model_path()
        if not model_path:
            if log:
                log(f"未找到模型权重文件: {self.model_type}（目录: {self.models_dir}）")
            return False

        # 优先尝试 MiDaS 官方加载器
        project_root = Path(__file__).resolve().parents[3]
        local_midas = project_root / "midas"
        if local_midas.exists() and str(local_midas) not in sys.path:
            sys.path.insert(0, str(local_midas))

        try:
            from midas.model_loader import load_model as midas_load_model
            from midas.transforms import NormalizeImage, PrepareForNet, Resize
            from torchvision.transforms import Compose

            self.model = midas_load_model(self.model_type, model_path, device)
            net_size = 256 if "small" in self.model_type.lower() else 384
            self.transform = Compose(
                [
                    Resize(
                        net_size,
                        net_size,
                        resize_target=None,
                        keep_aspect_ratio=True,
                        ensure_multiple_of=32,
                        resize_method="upper_bound",
                        image_interpolation_method=cv2.INTER_CUBIC,
                    ),
                    NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    PrepareForNet(),
                ]
            )
            self.uses_midas_transform = True
            self.model.eval()
            if log:
                log(f"已通过 MiDaS 成功加载模型: {self.model_type}")
            return True
        except Exception as exc:
            if log:
                log(f"MiDaS 加载器不可用 ({exc})，尝试通过 PyTorch 直接加载权重...")

        # 兜底：尝试直接加载 TorchScript 或 nn.Module
        try:
            try:
                loaded = torch.jit.load(model_path, map_location=device)
            except Exception:
                loaded = torch.load(model_path, map_location=device, weights_only=False)

            if not isinstance(loaded, torch.nn.Module):
                if log:
                    log(
                        "模型文件仅包含 state_dict 而非完整网络结构，请安装 midas 包或将 MiDaS 源码放入项目根目录 midas/。"
                    )
                return False

            self.model = loaded.to(device)
            self.model.eval()

            from PIL import Image
            from torchvision import transforms

            self.transform = transforms.Compose(
                [
                    transforms.Lambda(lambda arr: Image.fromarray(arr)),
                    transforms.Resize((384, 384)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            self.uses_midas_transform = False
            if log:
                log(f"已通过 PyTorch 加载完整模型: {model_path}")
            return True
        except Exception as exc:
            if log:
                log(f"加载深度模型失败: {exc}\n{traceback.format_exc()}")
            return False

    def infer_frame(self, img_bgr: np.ndarray) -> np.ndarray:
        import cv2
        import torch

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if self.uses_midas_transform:
            sample = self.transform({"image": img_rgb})["image"]
            input_batch = torch.from_numpy(sample) if isinstance(sample, np.ndarray) else sample
        else:
            input_batch = self.transform(img_rgb)

        if input_batch.ndim == 3:
            input_batch = input_batch.unsqueeze(0)

        device = next(self.model.parameters()).device
        input_batch = input_batch.to(device)

        with torch.no_grad():
            pred = self.model(input_batch)
            if isinstance(pred, dict):
                pred = pred.get("out", next(iter(pred.values())))
            elif isinstance(pred, (list, tuple)):
                pred = pred[-1]
            pred = pred.squeeze()
            depth = pred.detach().cpu().numpy().astype(np.float32)

        h, w = img_bgr.shape[:2]
        if depth.shape[:2] != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
        return depth

    def run_directory(
        self,
        frames_dir: str,
        depth_dir: str,
        log: Optional[LogCallback] = None,
        progress: Optional[ProgressCallback] = None,
        is_cancelled: Optional[CancelCheck] = None,
    ) -> bool:
        try:
            import cv2
        except ImportError as exc:
            if log:
                log(f"未安装 opencv-python，无法处理深度图: {exc}")
            return False

        os.makedirs(depth_dir, exist_ok=True)
        frame_files = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".png")))
        total = len(frame_files)
        if total == 0:
            if log:
                log("未找到待处理的帧图像")
            return False

        if not self.load_model(log=log):
            return False

        if log:
            log(f"开始逐帧生成深度图，共 {total} 帧...")

        for idx, filename in enumerate(frame_files):
            if is_cancelled and is_cancelled():
                if log:
                    log("用户已取消深度图生成")
                return False

            img = cv2.imread(os.path.join(frames_dir, filename))
            if img is None:
                continue

            depth_map = self.infer_frame(img)
            depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            out_name = f"{os.path.splitext(filename)[0]}_depth.png"
            cv2.imwrite(os.path.join(depth_dir, out_name), depth_norm)

            pct = int((idx + 1) / total * 100)
            if progress:
                progress(pct)
            if log and ((idx + 1) % 20 == 0 or (idx + 1) == total):
                log(f"深度图进度: {idx + 1}/{total} 帧 ({pct}%)")

        return True


class DepthMapWorker(QThread):
    """独立深度图生成后台线程。"""

    progress_updated = Signal(int)
    log_message = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(
        self,
        frames_dir: str,
        depth_dir: str,
        models_dir: str,
        model_type: str,
        hardware_accel: str = "cpu",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.frames_dir = frames_dir
        self.depth_dir = depth_dir
        self.estimator = DepthEstimator(models_dir, model_type, hardware_accel)
        self._cancelled = False

    def stop(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        ok = self.estimator.run_directory(
            frames_dir=self.frames_dir,
            depth_dir=self.depth_dir,
            log=self.log_message.emit,
            progress=self.progress_updated.emit,
            is_cancelled=lambda: self._cancelled,
        )
        self.finished_signal.emit(ok, "深度图生成完成" if ok else "深度图生成失败或已取消")
