"""时序深度稳定器：鲁棒分位数归一化、EMA 跨帧防闪烁、场景切换检测与运动门控时序平滑。"""

from __future__ import annotations

from typing import Optional

import numpy as np


class TemporalDepthStabilizer:
    """将单帧或视频深度图稳定到 [0, 1] 浮点空间，显著降低帧间景深闪烁与呼吸效应。

    核心机制：
    1. 分位数鲁棒极值估计（1% - 99%），避免个别离群噪点拉偏整帧深度范围；
    2. 指数滑动平均（EMA）跨帧极值平滑，参考 iw3 --ema-normalize 思路；
    3. 帧间亮度/结构突变检测（场景切换检测），切镜瞬间立即重置 EMA 与时序缓存，避免拖影；
    4. 运动门控时序滤波：静止或慢速区域强平滑消除闪烁，快速运动物体边缘自动降权防重影。
    """

    def __init__(
        self,
        ema_normalize: bool = True,
        ema_decay: float = 0.92,
        temporal_smooth: float = 0.35,
        scene_cut_threshold: float = 28.0,
        motion_sensitivity: float = 24.0,
    ) -> None:
        self.ema_normalize = bool(ema_normalize)
        self.ema_decay = float(np.clip(ema_decay, 0.0, 0.99))
        self.temporal_smooth = float(np.clip(temporal_smooth, 0.0, 0.85))
        self.scene_cut_threshold = float(scene_cut_threshold)
        self.motion_sensitivity = float(max(1.0, motion_sensitivity))

        self._ema_min: Optional[float] = None
        self._ema_max: Optional[float] = None
        self._prev_depth: Optional[np.ndarray] = None
        self._prev_gray_small: Optional[np.ndarray] = None
        self.scene_cuts: int = 0

    def reset(self) -> None:
        """重置所有跨帧状态（新任务或场景切换时调用）。"""
        self._ema_min = None
        self._ema_max = None
        self._prev_depth = None
        self._prev_gray_small = None

    def _detect_scene_cut_and_motion(
        self, frame_bgr: Optional[np.ndarray], target_hw: tuple[int, int]
    ) -> tuple[bool, Optional[np.ndarray]]:
        """检测是否发生镜头切换，并在启用时序平滑时计算归一化运动掩码 [0, 1]。"""
        if frame_bgr is None:
            return False, None

        import cv2

        # 缩放到低分辨率灰度图快速计算帧差（几乎零开销）
        small_w, small_h = 160, 90
        gray_small = cv2.cvtColor(
            cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        ).astype(np.float32)

        if self._prev_gray_small is None:
            self._prev_gray_small = gray_small
            return False, None

        diff_small = np.abs(gray_small - self._prev_gray_small)
        mean_diff = float(diff_small.mean())
        self._prev_gray_small = gray_small

        if mean_diff >= self.scene_cut_threshold:
            self.scene_cuts += 1
            return True, None

        if self.temporal_smooth <= 1e-4:
            return False, None

        # 运动掩码：diff 越大越接近 1（快速运动区减少时序混合，防止重影）
        motion_small = np.clip(diff_small / self.motion_sensitivity, 0.0, 1.0)
        motion_small = cv2.GaussianBlur(motion_small, (5, 5), 0)
        h, w = target_hw
        motion_mask = cv2.resize(motion_small, (w, h), interpolation=cv2.INTER_LINEAR)
        return False, motion_mask

    def stabilize(self, depth_raw: np.ndarray, frame_bgr: Optional[np.ndarray] = None) -> np.ndarray:
        """输入原始深度图（任意浮点范围，越大越近），返回稳定的 float32 [0, 1] 深度图。"""
        depth = np.asarray(depth_raw, dtype=np.float32)
        h, w = depth.shape[:2]

        is_cut, motion_mask = self._detect_scene_cut_and_motion(frame_bgr, (h, w))
        if is_cut:
            self._ema_min = None
            self._ema_max = None
            self._prev_depth = None

        # 下采样估算分位数，大幅提速同时避免极端单像素噪点干扰
        stride = max(1, min(h, w) // 180)
        sample = depth[::stride, ::stride]
        cur_min = float(np.percentile(sample, 1.0))
        cur_max = float(np.percentile(sample, 99.0))
        if cur_max - cur_min < 1e-5:
            cur_min = float(depth.min())
            cur_max = float(depth.max())

        if self.ema_normalize:
            if self._ema_min is None or self._ema_max is None:
                self._ema_min = cur_min
                self._ema_max = cur_max
            else:
                d = self.ema_decay
                self._ema_min = d * self._ema_min + (1.0 - d) * cur_min
                self._ema_max = d * self._ema_max + (1.0 - d) * cur_max
            lo, hi = self._ema_min, self._ema_max
        else:
            lo, hi = cur_min, cur_max

        denom = hi - lo
        if denom > 1e-6:
            depth_norm = np.clip((depth - lo) / denom, 0.0, 1.0).astype(np.float32)
        else:
            depth_norm = np.zeros((h, w), dtype=np.float32)

        # 运动门控时序平滑：静止背景强平滑，运动前景保持锐利响应
        if self.temporal_smooth > 1e-4 and self._prev_depth is not None and self._prev_depth.shape == depth_norm.shape:
            if motion_mask is not None:
                # 运动区权重衰减到 0，静止区保留 temporal_smooth
                effective_weight = self.temporal_smooth * (1.0 - motion_mask)
                depth_norm = (
                    (1.0 - effective_weight) * depth_norm + effective_weight * self._prev_depth
                ).astype(np.float32)
            else:
                w_prev = self.temporal_smooth
                depth_norm = ((1.0 - w_prev) * depth_norm + w_prev * self._prev_depth).astype(np.float32)

        self._prev_depth = depth_norm
        return depth_norm
