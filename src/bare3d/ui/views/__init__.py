"""Bare3D 功能视图页面集合。"""

from .crop_view import CropView
from .depth_view import DepthView
from .log_view import LogView
from .merge_view import MergeView
from .parallax_view import ParallaxView
from .settings_view import SettingsView

__all__ = [
    "ParallaxView",
    "DepthView",
    "MergeView",
    "CropView",
    "LogView",
    "SettingsView",
]
