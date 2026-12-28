"""基于深度图的左右眼立体视图生成引擎（支持双边滤波、向量化重映射、OpenCV CUDA 与多线程并行）。"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional, Tuple

import numpy as np
from PySide6.QtCore import QThread, Signal

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int], None]
CancelCheck = Callable[[], bool]


class StereoViewGenerator:
    """根据原帧与深度图生成左眼与右眼视角帧。"""

    def __init__(
        self,
        shift_strength: float = 0.05,
        hardware_accel: str = "cpu",
        use_parallel: bool = True,
        num_workers: Optional[int] = None,
    ) -> None:
        self.shift_strength = float(shift_strength)
        self.hardware_accel = hardware_accel.lower().split()[0] if hardware_accel else "cpu"
        self.use_parallel = use_parallel
        self.num_workers = num_workers or max(1, multiprocessing.cpu_count() - 1)

    def _compute_stereo_pair(self, frame: np.ndarray, depth_map: np.ndarray, use_cuda: bool) -> Tuple[np.ndarray, np.ndarray]:
        import cv2

        height, width = frame.shape[:2]
        if depth_map.shape[:2] != (height, width):
            depth_map = cv2.resize(depth_map, (width, height), interpolation=cv2.INTER_NEAREST)

        # 双边滤波平滑深度图噪声并保留物体边缘
        depth_smooth = cv2.bilateralFilter(depth_map, 9, 75, 75)
        depth_norm = depth_smooth.astype(np.float32) / 255.0 if depth_smooth.max() > 1 else depth_smooth.astype(np.float32)

        x_coords, y_coords = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        max_shift = width * 0.05
        shift_map = np.clip(self.shift_strength * (1.0 - depth_norm) * width, 0.0, max_shift).astype(np.float32)

        map_left_x = x_coords + shift_map * 0.5
        map_right_x = x_coords - shift_map * 0.5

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

        use_cuda = (
            "cuda" in self.hardware_accel
            and hasattr(cv2, "cuda")
            and cv2.cuda.getCudaEnabledDeviceCount() > 0
        )
        if log:
            log(
                f"开始生成左右眼视图：共 {total} 帧，视差强度 {self.shift_strength:.3f}，"
                f"模式: {'CUDA' if use_cuda else 'CPU'}，"
                f"并行: {'开启 (' + str(self.num_workers) + ' 线程)' if self.use_parallel else '关闭'}"
            )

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
            left_img, right_img = self._compute_stereo_pair(frame, depth, use_cuda=use_cuda)
            cv2.imwrite(os.path.join(left_eye_dir, f"{stem}.jpg"), left_img)
            cv2.imwrite(os.path.join(right_eye_dir, f"{stem}.jpg"), right_img)
            return True

        done = 0
        if self.use_parallel and total > 10 and not use_cuda:
            with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
                futures = [pool.submit(_process_one, fname) for fname in frame_files]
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
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.frames_dir = frames_dir
        self.depth_dir = depth_dir
        self.left_eye_dir = left_eye_dir
        self.right_eye_dir = right_eye_dir
        self.generator = StereoViewGenerator(shift_strength, hardware_accel, use_parallel, num_workers)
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
