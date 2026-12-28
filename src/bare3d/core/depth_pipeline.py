"""深度图版完整流水线编排器：清理 -> 分帧 -> 深度估计 -> 左右眼视图 -> 合成视频 -> 可选自动合并。"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

from .depth_worker import DepthEstimator
from .ffmpeg_service import FFmpegService
from .stereo_worker import StereoViewGenerator


@dataclass
class DepthPipelineConfig:
    """深度图版全流程任务配置。"""

    ffmpeg_path: str
    input_video: str
    fps: int
    models_dir: str
    model_type: str
    shift_strength: float
    ffmpeg_accel: str = "cpu"
    depth_accel: str = "cpu"
    stereo_accel: str = "cpu"
    stereo_parallel: bool = True
    stereo_workers: int = 4
    auto_merge: bool = True
    black_line: bool = False
    black_line_width: int = 20
    clean_intermediate_after: bool = False


class DepthPipelineWorker(QThread):
    """串行执行深度图版 3D 转换全流程，并提供阶段名称与全局进度反馈。"""

    stage_changed = Signal(str)
    stage_progress = Signal(int)
    overall_progress = Signal(int)
    log_message = Signal(str)
    finished_signal = Signal(bool, str, dict)  # ok, message, outputs dict

    def __init__(self, config: DepthPipelineConfig, parent=None) -> None:
        super().__init__(parent)
        self.cfg = config
        self._cancelled = False
        self._ffmpeg = FFmpegService(config.ffmpeg_path)

    def stop(self) -> None:
        self._cancelled = True
        self._ffmpeg.cancel_current()

    def _is_cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        base_dir = os.path.dirname(self.cfg.input_video)
        stem = os.path.splitext(os.path.basename(self.cfg.input_video))[0]

        frames_dir = os.path.join(base_dir, f"{stem}_frames")
        depth_dir = os.path.join(base_dir, f"{stem}_depth")
        left_eye_dir = os.path.join(base_dir, f"{stem}_left_eye")
        right_eye_dir = os.path.join(base_dir, f"{stem}_right_eye")

        left_video = os.path.join(base_dir, f"{stem}_left_eye.mp4")
        right_video = os.path.join(base_dir, f"{stem}_right_eye.mp4")
        merged_video = os.path.join(base_dir, f"{stem}_3D_depth.mp4")

        total_stages = 6 if self.cfg.auto_merge else 5

        def emit_stage(stage_idx: int, label: str, pct: int) -> None:
            self.stage_changed.emit(f"步骤 {stage_idx}/{total_stages} · {label}")
            self.stage_progress.emit(pct)
            overall = int(((stage_idx - 1) + pct / 100.0) / total_stages * 100)
            self.overall_progress.emit(min(overall, 100))

        try:
            # 1. 清理并重建工作子目录
            emit_stage(1, "准备临时工作目录", 10)
            for d in (frames_dir, depth_dir, left_eye_dir, right_eye_dir):
                if os.path.exists(d):
                    shutil.rmtree(d, ignore_errors=True)
                os.makedirs(d, exist_ok=True)
            emit_stage(1, "准备临时工作目录", 100)
            self.log_message.emit(f"工作目录已就绪: {base_dir}")

            if self._cancelled:
                self.finished_signal.emit(False, "任务已取消", {})
                return

            # 2. 提取视频帧
            emit_stage(2, "提取视频帧", 0)
            ok = self._ffmpeg.extract_frames(
                input_video=self.cfg.input_video,
                frames_dir=frames_dir,
                fps=self.cfg.fps,
                hw_accel=self.cfg.ffmpeg_accel,
                log=self.log_message.emit,
                progress=lambda p: emit_stage(2, "提取视频帧", p),
                is_cancelled=self._is_cancelled,
            )
            if not ok:
                self.finished_signal.emit(False, "帧提取失败或已取消", {})
                return

            # 3. AI 深度图估计
            emit_stage(3, f"AI 生成深度图 ({self.cfg.model_type})", 0)
            estimator = DepthEstimator(
                models_dir=self.cfg.models_dir,
                model_type=self.cfg.model_type,
                hardware_accel=self.cfg.depth_accel,
            )
            ok = estimator.run_directory(
                frames_dir=frames_dir,
                depth_dir=depth_dir,
                log=self.log_message.emit,
                progress=lambda p: emit_stage(3, f"AI 生成深度图 ({self.cfg.model_type})", p),
                is_cancelled=self._is_cancelled,
            )
            if not ok:
                self.finished_signal.emit(False, "深度图生成失败或已取消", {})
                return

            # 4. 生成左右眼立体视图帧
            emit_stage(4, "生成左右眼视图", 0)
            stereo = StereoViewGenerator(
                shift_strength=self.cfg.shift_strength,
                hardware_accel=self.cfg.stereo_accel,
                use_parallel=self.cfg.stereo_parallel,
                num_workers=self.cfg.stereo_workers,
            )
            ok = stereo.run_directory(
                frames_dir=frames_dir,
                depth_dir=depth_dir,
                left_eye_dir=left_eye_dir,
                right_eye_dir=right_eye_dir,
                log=self.log_message.emit,
                progress=lambda p: emit_stage(4, "生成左右眼视图", p),
                is_cancelled=self._is_cancelled,
            )
            if not ok:
                self.finished_signal.emit(False, "左右眼视图生成失败或已取消", {})
                return

            # 5. 分别合成左眼与右眼视频
            emit_stage(5, "合成左眼视频", 0)
            ok_left = self._ffmpeg.create_video_from_frames(
                frames_dir=left_eye_dir,
                output_video=left_video,
                fps=self.cfg.fps,
                hw_accel=self.cfg.ffmpeg_accel,
                log=self.log_message.emit,
                progress=lambda p: emit_stage(5, "合成左眼视频", p // 2),
                is_cancelled=self._is_cancelled,
            )
            if not ok_left:
                self.finished_signal.emit(False, "左眼视频合成失败或已取消", {})
                return

            emit_stage(5, "合成右眼视频", 50)
            ok_right = self._ffmpeg.create_video_from_frames(
                frames_dir=right_eye_dir,
                output_video=right_video,
                fps=self.cfg.fps,
                hw_accel=self.cfg.ffmpeg_accel,
                log=self.log_message.emit,
                progress=lambda p: emit_stage(5, "合成右眼视频", 50 + p // 2),
                is_cancelled=self._is_cancelled,
            )
            if not ok_right:
                self.finished_signal.emit(False, "右眼视频合成失败或已取消", {})
                return

            outputs = {"left_video": left_video, "right_video": right_video}

            # 6（可选）：自动合并为并排裸眼 3D 视频
            if self.cfg.auto_merge:
                emit_stage(6, "合并并排裸眼 3D 视频", 0)
                ok_merge = self._ffmpeg.merge_stereo_videos(
                    left_video=left_video,
                    right_video=right_video,
                    output_video=merged_video,
                    black_line=self.cfg.black_line,
                    black_line_width=self.cfg.black_line_width,
                    hw_accel=self.cfg.ffmpeg_accel,
                    log=self.log_message.emit,
                    progress=lambda p: emit_stage(6, "合并并排裸眼 3D 视频", p),
                    is_cancelled=self._is_cancelled,
                )
                if not ok_merge:
                    self.finished_signal.emit(False, "左右眼合并失败或已取消", outputs)
                    return
                outputs["merged_video"] = merged_video

            if self.cfg.clean_intermediate_after:
                for d in (frames_dir, depth_dir, left_eye_dir, right_eye_dir):
                    shutil.rmtree(d, ignore_errors=True)
                self.log_message.emit("已自动清理中间帧与深度图目录")

            self.overall_progress.emit(100)
            self.finished_signal.emit(True, "深度图版裸眼 3D 转换全部完成", outputs)
        except Exception as exc:
            self.log_message.emit(f"深度图流水线发生异常: {exc}")
            self.finished_signal.emit(False, f"处理异常: {exc}", {})
