"""视频裁切参数计算纯函数模块（修复原版分支边界问题并确保偶数分辨率对齐）。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple, Union


class CropMethod(str, Enum):
    TOP_BOTTOM = "top_bottom"  # 上下裁切
    LEFT_RIGHT = "left_right"  # 左右裁切
    LEFT_ONLY = "left_only"  # 仅裁左侧
    RIGHT_ONLY = "right_only"  # 仅裁右侧
    MIXED = "mixed"  # 混合均匀裁切


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float = 0.0
    fps: float = 30.0
    rotation: int = 0

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height > 0 else 0.0


@dataclass
class CropParams:
    x: int
    y: int
    width: int
    height: int
    pad: bool = False
    target_height: int = 0
    pad_top: int = 0


def _make_even(value: int) -> int:
    """H.264/yuv420p 编码要求宽高为偶数。"""
    return max(2, value - (value % 2))


def closest_ratio_label(ratio: float) -> str:
    """返回最接近的标准宽高比文本。"""
    if ratio <= 0:
        return "未知"
    standard_ratios = [
        (2.0 / 1.0, "2:1"),
        (16.0 / 9.0, "16:9"),
        (2.35, "2.35:1"),
        (1.0, "1:1"),
        (9.0 / 16.0, "9:16"),
        (1.0 / 2.0, "1:2"),
        (1.0 / 2.35, "1:2.35"),
    ]
    return min(standard_ratios, key=lambda item: abs(item[0] - ratio))[1]


def calculate_crop_params(
    video: VideoInfo,
    method: CropMethod,
    target_ratio_spec: Union[Tuple[float, float], str],
) -> Tuple[Optional[CropParams], Optional[str]]:
    """根据原视频尺寸、裁切方式和目标比例计算裁切参数。

    Returns:
        (CropParams, None) 成功；或 (None, 错误原因) 失败。
    """
    if video.width <= 0 or video.height <= 0:
        return None, "视频分辨率无效"

    if target_ratio_spec == "half":
        if video.width >= video.height:
            target_ratio = (video.width / 2.0) / video.height
        else:
            target_ratio = video.width / (video.height / 2.0)
    elif isinstance(target_ratio_spec, tuple) and len(target_ratio_spec) == 2:
        w_r, h_r = float(target_ratio_spec[0]), float(target_ratio_spec[1])
        if w_r <= 0 or h_r <= 0:
            return None, "目标比例必须大于 0"
        target_ratio = w_r / h_r
    else:
        return None, "不支持的目标比例格式"

    current_ratio = video.aspect_ratio
    if abs(current_ratio - target_ratio) < 1e-4:
        return CropParams(x=0, y=0, width=_make_even(video.width), height=_make_even(video.height)), None

    # 视频比目标更宽 -> 需要裁剪宽度
    if current_ratio > target_ratio:
        new_width = _make_even(int(video.height * target_ratio))
        width_diff = max(0, video.width - new_width)

        if method == CropMethod.TOP_BOTTOM:
            return None, "当前视频比目标比例更宽，上下裁切不适用，请选择左右裁切、左/右裁切或混合裁切。"
        if method in (CropMethod.LEFT_RIGHT, CropMethod.MIXED):
            return CropParams(x=width_diff // 2, y=0, width=new_width, height=_make_even(video.height)), None
        if method == CropMethod.LEFT_ONLY:
            return CropParams(x=width_diff, y=0, width=new_width, height=_make_even(video.height)), None
        if method == CropMethod.RIGHT_ONLY:
            return CropParams(x=0, y=0, width=new_width, height=_make_even(video.height)), None

    # 视频比目标更高 -> 需要裁剪高度
    else:
        new_height = _make_even(int(video.width / target_ratio))
        height_diff = max(0, video.height - new_height)

        if method == CropMethod.LEFT_RIGHT:
            return None, "当前视频比目标比例更高，左右裁切不适用，请选择上下裁切或混合裁切。"
        if method in (CropMethod.LEFT_ONLY, CropMethod.RIGHT_ONLY):
            return None, "当前视频比目标比例更高，单侧左右裁切不适用，请选择上下裁切或混合裁切。"
        if method in (CropMethod.TOP_BOTTOM, CropMethod.MIXED):
            return CropParams(x=0, y=height_diff // 2, width=_make_even(video.width), height=new_height), None

    return None, "无法计算有效的裁切参数"
