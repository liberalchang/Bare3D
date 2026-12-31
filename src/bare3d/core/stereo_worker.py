"""基于深度图的左右眼立体视图生成引擎（支持 PyTorch GPU grid_sample、神经立体合成适配器与 OpenCV 兼容回退）。"""

from __future__ import annotations

import gc
import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QThread, Signal

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int], None]
CancelCheck = Callable[[], bool]

STEREO_ENGINE_GPU_GRID = "gpu_grid"
STEREO_ENGINE_NEURAL_MLBW = "neural_mlbw"
STEREO_ENGINE_OPENCV_CPU = "opencv_cpu"


def scan_stereo_models(models_dir: str, extra_dirs: Optional[List[str]] = None) -> List[str]:
    """扫描主目录及附加目录下 stereo/ 子目录的神经立体合成模型（如 TorchScript .pt 权重）。"""
    seen_dirs: set[str] = set()
    seen_names: set[str] = set()
    found: List[str] = []
    for base_dir in [models_dir, *(extra_dirs or [])]:
        if not base_dir:
            continue
        stereo_dir = os.path.join(base_dir, "stereo")
        norm = os.path.normcase(os.path.abspath(stereo_dir))
        if norm in seen_dirs or not os.path.isdir(stereo_dir):
            continue
        seen_dirs.add(norm)
        try:
            entries = sorted(os.listdir(stereo_dir))
        except OSError:
            continue
        for name in entries:
            if name.lower().endswith((".pt", ".pth")) and name.lower() not in seen_names:
                seen_names.add(name.lower())
                found.append(os.path.join(stereo_dir, name))
    return found


class StereoViewGenerator:
    """根据原帧与深度图生成左眼与右眼视角帧。

    支持三种可插拔立体合成后端：
    - gpu_grid: PyTorch CUDA grid_sample（含会聚面、前景边缘膨胀、遮挡拉伸柔化）
    - neural_mlbw: 神经立体合成适配器（自动加载 models/stereo/*.pt，无权重时自动回退至 gpu_grid）
    - opencv_cpu: OpenCV CPU 双边滤波 + remap（兼容旧流程与纯 CPU 环境）
    """

    def __init__(
        self,
        shift_strength: float = 0.05,
        hardware_accel: str = "cpu",
        use_parallel: bool = True,
        num_workers: Optional[int] = None,
        convergence: float = 0.5,
        edge_dilation: int = 2,
        occlusion_heal: bool = True,
        stereo_engine: str = STEREO_ENGINE_GPU_GRID,
        models_dir: str = "",
        stereo_model_path: str = "",
        extra_models_dirs: Optional[List[str]] = None,
    ) -> None:
        self.shift_strength = float(shift_strength)
        self.hardware_accel = hardware_accel.lower().split()[0] if hardware_accel else "cpu"
        self.use_parallel = use_parallel
        self.num_workers = num_workers or max(1, multiprocessing.cpu_count() - 1)
        self.convergence = float(np.clip(convergence, 0.0, 1.0))
        self.edge_dilation = max(0, int(edge_dilation))
        self.occlusion_heal = bool(occlusion_heal)
        self.stereo_engine = stereo_engine or STEREO_ENGINE_GPU_GRID
        self.models_dir = models_dir
        self.stereo_model_path = stereo_model_path
        self.extra_models_dirs = list(extra_models_dirs or [])

        self._grid_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._grid_lock = threading.Lock()
        self._torch_grid_cache: Dict[Tuple[int, int, str], object] = {}

        self._torch_device = None
        self._neural_model = None
        self._neural_initialized = False
        self._neural_fallback_logged = False

    def prepare(self, log: Optional[LogCallback] = None) -> None:
        """初始化 GPU 设备或神经立体合成模型。"""
        try:
            import torch

            want_cuda = "cuda" in self.hardware_accel and torch.cuda.is_available()
            self._torch_device = torch.device("cuda" if want_cuda else "cpu")
        except ImportError:
            self._torch_device = None
            if self.stereo_engine != STEREO_ENGINE_OPENCV_CPU:
                if log:
                    log("未检测到 PyTorch，立体合成自动回退至 OpenCV CPU")
                self.stereo_engine = STEREO_ENGINE_OPENCV_CPU
            return

        if self.stereo_engine == STEREO_ENGINE_NEURAL_MLBW and not self._neural_initialized:
            self._init_neural_model(log=log)

        if log:
            if self._neural_model is not None:
                log(f"立体合成引擎: 神经立体合成 ({self._torch_device})")
            elif self.stereo_engine == STEREO_ENGINE_OPENCV_CPU:
                log("立体合成引擎: OpenCV CPU 重映射")
            else:
                log(
                    f"立体合成引擎: PyTorch {str(self._torch_device).upper()} grid_sample "
                    f"(会聚面 {self.convergence:.2f} · 边缘膨胀 {self.edge_dilation}px · "
                    f"遮挡修复 {'开' if self.occlusion_heal else '关'})"
                )

    def _select_stereo_model(self, found: List[str]) -> str:
        candidate = self.stereo_model_path
        if candidate and os.path.exists(candidate):
            return candidate
        if not found:
            return ""
        # iw3 mlbw_l2 按视差范围分 d1(<=4)/d2(<=7)/d3(>7) 三档权重，优先匹配当前档位
        divergence = self.shift_strength * 100.0
        level = 1 if divergence <= 4.0 else (2 if divergence <= 7.0 else 3)
        for path in found:
            low = os.path.basename(path).lower()
            if "iw3_mlbw_l2" in low and f"_d{level}_" in low:
                return path
        return found[0]

    def _load_mlbw_checkpoint(
        self, checkpoint: dict, path: str, device, log: Optional[LogCallback]
    ):
        from .mlbw_model import MLBW, MLBWNeuralAdapter

        kwargs = checkpoint.get("kwargs") or {}
        extra = kwargs.get("kwargs") or {}
        try:
            model = MLBW(
                num_layers=int(kwargs.get("num_layers", 2)),
                base_dim=int(kwargs.get("base_dim", 32)),
                small=bool(kwargs.get("small", False)),
                cycle=bool(kwargs.get("cycle", extra.get("cycle", False))),
                hole_mask=bool(kwargs.get("hole_mask", extra.get("hole_mask", False))),
            )
            model.load_state_dict(checkpoint["state_dict"])
            model.delta_output = True
            model = model.to(device).eval()
            adapter = MLBWNeuralAdapter(model).to(device).eval()
        except Exception as exc:
            if log:
                log(f"加载 iw3 MLBW 神经立体模型失败 ({exc})，自动回退至 PyTorch GPU 重映射")
            return None
        if log:
            log(f"已加载 iw3 MLBW 神经立体合成模型: {os.path.basename(path)}")
        return adapter

    def _init_neural_model(self, log: Optional[LogCallback] = None) -> None:
        """尝试从 models/stereo/ 加载神经立体合成权重（iw3 MLBW 官方权重或 TorchScript）。"""
        self._neural_initialized = True
        import torch

        candidate = ""
        if self.stereo_model_path and os.path.exists(self.stereo_model_path):
            candidate = self.stereo_model_path
        else:
            found = (
                scan_stereo_models(self.models_dir, extra_dirs=self.extra_models_dirs)
                if (self.models_dir or self.extra_models_dirs)
                else []
            )
            candidate = self._select_stereo_model(found)

        if not candidate:
            if log and not self._neural_fallback_logged:
                self._neural_fallback_logged = True
                stereo_dir = os.path.join(self.models_dir, "stereo") if self.models_dir else "models/stereo"
                log(
                    f"未在 {stereo_dir} 检测到神经立体模型（如 iw3_mlbw_l2_d1_*.pth），"
                    "当前自动使用 PyTorch GPU 高质量重映射 + 边缘膨胀 + 遮挡修复执行"
                )
            return

        try:
            device = self._torch_device or torch.device("cpu")
            try:
                model = torch.jit.load(candidate, map_location=device)
            except Exception:
                model = torch.load(candidate, map_location=device, weights_only=False)
            if isinstance(model, dict) and "state_dict" in model:
                name = str(model.get("name", ""))
                if name and name != "sbs.mlbw":
                    if log:
                        log(
                            f"神经立体文件 {os.path.basename(candidate)} 为不支持的模型类型 ({name})，"
                            "自动回退至 PyTorch GPU 重映射"
                        )
                    return
                self._neural_model = self._load_mlbw_checkpoint(model, candidate, device, log)
            elif isinstance(model, torch.nn.Module):
                model = model.to(device).eval()
                self._neural_model = model
                if log:
                    log(f"已加载神经立体合成模型: {os.path.basename(candidate)}")
            else:
                if log:
                    log(f"神经立体文件 {os.path.basename(candidate)} 仅为权重字典，自动回退至 PyTorch GPU 重映射")
        except Exception as exc:
            if log:
                log(f"加载神经立体模型失败 ({exc})，自动回退至 PyTorch GPU 重映射")

    def release(self) -> None:
        """释放 GPU 网格缓存与神经立体模型显存。"""
        self._grid_cache.clear()
        self._torch_grid_cache.clear()
        self._neural_model = None
        self._neural_initialized = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _get_coord_grid(self, height: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (height, width)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        with self._grid_lock:
            cached = self._grid_cache.get(key)
            if cached is not None:
                return cached
            x_coords, y_coords = np.meshgrid(
                np.arange(width, dtype=np.float32),
                np.arange(height, dtype=np.float32),
            )
            x_coords.setflags(write=False)
            y_coords.setflags(write=False)
            self._grid_cache[key] = (x_coords, y_coords)
            return x_coords, y_coords

    def _get_torch_base_grid(self, height: int, width: int, device) -> Tuple[object, object]:
        import torch

        key = (height, width, str(device))
        cached = self._torch_grid_cache.get(key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        pair = (grid_x.unsqueeze(0), grid_y.unsqueeze(0))  # (1, H, W)
        self._torch_grid_cache[key] = pair
        return pair

    def _synthesize_neural(
        self, frame_bgr: np.ndarray, depth_norm: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """调用已加载的神经立体模型（兼容 2 输入或 4 输入签名）。"""
        if self._neural_model is None or self._torch_device is None:
            return None
        import torch

        device = self._torch_device
        rgb = frame_bgr[:, :, ::-1].copy()
        rgb_t = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        depth_t = torch.from_numpy(depth_norm).to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        with torch.inference_mode():
            use_amp = device.type == "cuda"
            ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else _NullContext()
            with ctx:
                try:
                    # 优先尝试 iw3 风格签名 (rgb, depth, divergence, convergence)
                    div_t = torch.tensor([self.shift_strength * 100.0], device=device, dtype=torch.float32)
                    conv_t = torch.tensor([self.convergence], device=device, dtype=torch.float32)
                    out = self._neural_model(rgb_t, depth_t, div_t, conv_t)
                except Exception:
                    out = self._neural_model(rgb_t, depth_t)

            if isinstance(out, (list, tuple)) and len(out) >= 2:
                left_t, right_t = out[0], out[1]
            elif isinstance(out, torch.Tensor) and out.shape[1] == 6:
                left_t, right_t = out[:, :3], out[:, 3:6]
            else:
                return None

            left_np = (left_t.clamp(0.0, 1.0)[0].permute(1, 2, 0).float().cpu().numpy() * 255.0).astype(np.uint8)
            right_np = (right_t.clamp(0.0, 1.0)[0].permute(1, 2, 0).float().cpu().numpy() * 255.0).astype(np.uint8)
            return left_np[:, :, ::-1].copy(), right_np[:, :, ::-1].copy()

    def _synthesize_torch_gpu(self, frame_bgr: np.ndarray, depth_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """PyTorch GPU/CPU 全张量立体合成：会聚面视差 + 前景边缘膨胀 + 遮挡拉伸柔化。"""
        import torch
        import torch.nn.functional as F

        device = self._torch_device or torch.device("cpu")
        height, width = frame_bgr.shape[:2]

        # 图像张量 (1, 3, H, W) float32 [0, 255]
        img_t = torch.from_numpy(frame_bgr).to(device=device, dtype=torch.float32, non_blocking=True)
        img_t = img_t.permute(2, 0, 1).unsqueeze(0)

        depth_t = torch.from_numpy(depth_norm).to(device=device, dtype=torch.float32, non_blocking=True)
        if depth_t.ndim == 2:
            depth_t = depth_t.unsqueeze(0).unsqueeze(0)
        if depth_t.shape[-2:] != (height, width):
            depth_t = F.interpolate(depth_t, size=(height, width), mode="bilinear", align_corners=False)

        with torch.inference_mode():
            # 1. 前景边缘膨胀（MaxPool），消除前景物体外轮廓的背景色渗出
            if self.edge_dilation > 0:
                k = self.edge_dilation * 2 + 1
                depth_t = F.max_pool2d(depth_t, kernel_size=k, stride=1, padding=self.edge_dilation)

            # 2. 轻量空间平滑（3x3 平均滤波），消除极细锯齿
            depth_smooth = F.avg_pool2d(depth_t, kernel_size=3, stride=1, padding=1)

            # 3. 基于会聚面计算归一化横向视差（单位：NDC [-1, 1]）
            # depth_smooth > convergence -> 前景出屏；depth_smooth < convergence -> 背景入屏
            max_shift_ndc = min(0.12, self.shift_strength * 2.0)
            disp_ndc = ((depth_smooth - self.convergence) * (self.shift_strength * 2.0)).clamp(
                -max_shift_ndc, max_shift_ndc
            )
            disp_hw = disp_ndc.squeeze(1)  # (1, H, W)

            base_x, base_y = self._get_torch_base_grid(height, width, device)
            # 左眼向右偏移前景（采样位置左移），右眼反向，保证正视差自然出屏
            left_x = (base_x - disp_hw * 0.5).clamp(-1.0, 1.0)
            right_x = (base_x + disp_hw * 0.5).clamp(-1.0, 1.0)

            grid_left = torch.stack((left_x, base_y), dim=-1)
            grid_right = torch.stack((right_x, base_y), dim=-1)

            left_t = F.grid_sample(img_t, grid_left, mode="bilinear", padding_mode="border", align_corners=True)
            right_t = F.grid_sample(img_t, grid_right, mode="bilinear", padding_mode="border", align_corners=True)

            # 4. 轻量遮挡拉伸柔化（Disocclusion Healing）
            # 深度剧烈跳变处（前景边界）采样坐标被拉开，用略向背景偏移的局部均值柔化橡皮筋拉伸感
            if self.occlusion_heal:
                grad_x = torch.abs(disp_ndc[:, :, :, 1:] - disp_ndc[:, :, :, :-1])
                grad_x = F.pad(grad_x, (0, 1, 0, 0), mode="replicate")
                # 阈值：单像素视差跳变超过画面宽度 0.18% 视为潜在遮挡拉伸区
                stretch_mask = ((grad_x - 0.0036) / 0.008).clamp(0.0, 1.0)
                if float(stretch_mask.max()) > 0.05:
                    # 水平方向柔化核（1x9），不模糊垂直边缘
                    left_blur = F.avg_pool2d(left_t, kernel_size=(1, 9), stride=1, padding=(0, 4))
                    right_blur = F.avg_pool2d(right_t, kernel_size=(1, 9), stride=1, padding=(0, 4))
                    blend = stretch_mask * 0.65
                    left_t = left_t * (1.0 - blend) + left_blur * blend
                    right_t = right_t * (1.0 - blend) + right_blur * blend

            left_np = left_t.clamp(0.0, 255.0)[0].permute(1, 2, 0).to(torch.uint8).cpu().numpy()
            right_np = right_t.clamp(0.0, 255.0)[0].permute(1, 2, 0).to(torch.uint8).cpu().numpy()

        return left_np, right_np

    def synthesize(self, frame_bgr: np.ndarray, depth_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """统一入口：根据当前引擎配置执行立体合成（输入 depth_norm 为 float32 [0, 1]）。"""
        if self.stereo_engine == STEREO_ENGINE_NEURAL_MLBW and self._neural_model is not None:
            res = self._synthesize_neural(frame_bgr, depth_norm)
            if res is not None:
                return res

        if self.stereo_engine in (STEREO_ENGINE_GPU_GRID, STEREO_ENGINE_NEURAL_MLBW) and self._torch_device is not None:
            return self._synthesize_torch_gpu(frame_bgr, depth_norm)

        return self._compute_stereo_pair(frame_bgr, depth_norm, use_cuda=False)

    def _compute_stereo_pair(self, frame: np.ndarray, depth_map: np.ndarray, use_cuda: bool) -> Tuple[np.ndarray, np.ndarray]:
        """兼容入口：OpenCV CPU / CUDA 重映射（同步支持会聚面与前景边缘膨胀）。"""
        import cv2

        height, width = frame.shape[:2]
        if depth_map.shape[:2] != (height, width):
            depth_map = cv2.resize(depth_map, (width, height), interpolation=cv2.INTER_LINEAR)

        depth_f = depth_map.astype(np.float32)
        if depth_f.max() > 1.0:
            depth_f = depth_f / 255.0

        if self.edge_dilation > 0:
            k = self.edge_dilation * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            depth_f = cv2.dilate(depth_f, kernel)

        depth_smooth = cv2.bilateralFilter(depth_f, 7, 0.15, 7)

        x_coords, y_coords = self._get_coord_grid(height, width)
        max_shift = width * 0.06
        shift_map = np.clip(
            self.shift_strength * (depth_smooth - self.convergence) * width,
            -max_shift,
            max_shift,
        ).astype(np.float32)

        map_left_x = x_coords - shift_map * 0.5
        map_right_x = x_coords + shift_map * 0.5

        if use_cuda:
            try:
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(frame)
                gpu_lx, gpu_rx, gpu_y = cv2.cuda_GpuMat(), cv2.cuda_GpuMat(), cv2.cuda_GpuMat()
                gpu_lx.upload(map_left_x)
                gpu_rx.upload(map_right_x)
                gpu_y.upload(y_coords)

                gpu_left = cv2.cuda_GpuMat()
                gpu_right = cv2.cuda_GpuMat()
                cv2.cuda.remap(gpu_frame, gpu_left, gpu_lx, gpu_y, cv2.INTER_CUBIC, cv2.BORDER_REPLICATE)
                cv2.cuda.remap(gpu_frame, gpu_right, gpu_rx, gpu_y, cv2.INTER_CUBIC, cv2.BORDER_REPLICATE)
                return gpu_left.download(), gpu_right.download()
            except Exception:
                pass

        left_eye = cv2.remap(frame, map_left_x, y_coords, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        right_eye = cv2.remap(frame, map_right_x, y_coords, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return left_eye, right_eye

    def run_directory(
        self,
        frames_dir: str,
        depth_dir: str,
        left_eye_dir: str,
        right_eye_dir: str,
        log: Optional[LogCallback] = None,
        progress: Optional[ProgressCallback] = None,
        is_cancelled: Optional[CancelCheck] = None,
    ) -> bool:
        try:
            import cv2
        except ImportError as exc:
            if log:
                log(f"未安装 opencv-python，无法生成左右眼视图: {exc}")
            return False

        os.makedirs(left_eye_dir, exist_ok=True)
        os.makedirs(right_eye_dir, exist_ok=True)

        frame_files = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".png")))
        total = len(frame_files)
        if total == 0:
            if log:
                log("未找到原始帧图像")
            return False

        self.prepare(log=log)
        use_gpu_torch = self._torch_device is not None and self.stereo_engine != STEREO_ENGINE_OPENCV_CPU

        def _process_one(filename: str) -> bool:
            if is_cancelled and is_cancelled():
                return False
            stem = os.path.splitext(filename)[0]
            frame = cv2.imread(os.path.join(frames_dir, filename))
            depth_path = os.path.join(depth_dir, f"{stem}_depth.png")
            if frame is None or not os.path.exists(depth_path):
                return False
            depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
            if depth is None:
                return False
            depth_norm = depth.astype(np.float32) / 255.0
            left_img, right_img = self.synthesize(frame, depth_norm)
            cv2.imwrite(os.path.join(left_eye_dir, f"{stem}.jpg"), left_img)
            cv2.imwrite(os.path.join(right_eye_dir, f"{stem}.jpg"), right_img)
            return True

        done = 0
        try:
            if self.use_parallel and total > 10 and not use_gpu_torch:
                batch_size = max(self.num_workers * 2, 16)
                with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
                    for start in range(0, total, batch_size):
                        if is_cancelled and is_cancelled():
                            if log:
                                log("用户已取消左右眼视图生成")
                            return False
                        batch = frame_files[start : start + batch_size]
                        futures = [pool.submit(_process_one, fname) for fname in batch]
                        for fut in as_completed(futures):
                            if is_cancelled and is_cancelled():
                                pool.shutdown(wait=False, cancel_futures=True)
                                if log:
                                    log("用户已取消左右眼视图生成")
                                return False
                            fut.result()
                            done += 1
                            pct = int(done / total * 100)
                            if progress:
                                progress(pct)
                            if log and (done % 20 == 0 or done == total):
                                log(f"左右眼视图进度: {done}/{total} 帧 ({pct}%)")
            else:
                for fname in frame_files:
                    if is_cancelled and is_cancelled():
                        if log:
                            log("用户已取消左右眼视图生成")
                        return False
                    _process_one(fname)
                    done += 1
                    pct = int(done / total * 100)
                    if progress:
                        progress(pct)
                    if log and (done % 20 == 0 or done == total):
                        log(f"左右眼视图进度: {done}/{total} 帧 ({pct}%)")
            return True
        finally:
            self.release()


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


class StereoViewWorker(QThread):
    """独立左右眼视图生成后台线程。"""

    progress_updated = Signal(int)
    log_message = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(
        self,
        frames_dir: str,
        depth_dir: str,
        left_eye_dir: str,
        right_eye_dir: str,
        shift_strength: float = 0.05,
        hardware_accel: str = "cpu",
        use_parallel: bool = True,
        num_workers: Optional[int] = None,
        convergence: float = 0.5,
        edge_dilation: int = 2,
        occlusion_heal: bool = True,
        stereo_engine: str = STEREO_ENGINE_GPU_GRID,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.frames_dir = frames_dir
        self.depth_dir = depth_dir
        self.left_eye_dir = left_eye_dir
        self.right_eye_dir = right_eye_dir
        self.generator = StereoViewGenerator(
            shift_strength=shift_strength,
            hardware_accel=hardware_accel,
            use_parallel=use_parallel,
            num_workers=num_workers,
            convergence=convergence,
            edge_dilation=edge_dilation,
            occlusion_heal=occlusion_heal,
            stereo_engine=stereo_engine,
        )
        self._cancelled = False

    def stop(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        ok = self.generator.run_directory(
            frames_dir=self.frames_dir,
            depth_dir=self.depth_dir,
            left_eye_dir=self.left_eye_dir,
            right_eye_dir=self.right_eye_dir,
            log=self.log_message.emit,
            progress=self.progress_updated.emit,
            is_cancelled=lambda: self._cancelled,
        )
        self.finished_signal.emit(ok, "左右眼视图生成完成" if ok else "左右眼视图生成失败或已取消")
