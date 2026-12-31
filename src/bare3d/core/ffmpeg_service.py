"""统一 FFmpeg / FFprobe 视频服务：信息探测、抽帧、帧合成、左右眼合并与视频裁切。"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QThread, Signal

from .crop_calculator import CropParams, VideoInfo
from .subprocess_utils import hidden_subprocess_kwargs, terminate_process

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int], None]
CancelCheck = Callable[[], bool]


def _resolve_ffprobe(ffmpeg_path: str) -> str:
    p = Path(ffmpeg_path)
    candidate = p.with_name("ffprobe.exe" if p.suffix.lower() == ".exe" else "ffprobe")
    return str(candidate)


def _normalize_hwaccel(hw_accel: str) -> str:
    if not hw_accel:
        return "cpu"
    token = hw_accel.strip().lower().split()[0]
    return token if token else "cpu"


def _safe_remove_file(path: str) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def select_video_encoder(hw_accel: str, width: int = 0, height: int = 0) -> list[str]:
    """根据硬件加速模式与分辨率选择最优编码器参数（超 4096px 自动切换 HEVC 防 NVENC 超限）。"""
    acc = _normalize_hwaccel(hw_accel)
    over_4k = width > 4096 or height > 4096
    if acc in ("cuda", "nvidia", "nvenc"):
        if over_4k:
            return ["-c:v", "hevc_nvenc", "-preset", "p4", "-cq", "22", "-tag:v", "hvc1"]
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
    if acc == "qsv":
        if over_4k:
            return ["-c:v", "hevc_qsv", "-preset", "medium", "-global_quality", "22"]
        return ["-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "21"]
    if acc in ("amd", "amf"):
        if over_4k:
            return ["-c:v", "hevc_amf", "-quality", "balanced"]
        return ["-c:v", "h264_amf", "-quality", "balanced"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]


class FFmpegService:
    """无状态的 FFmpeg/FFprobe 核心操作封装，支持进度回调、日志回调与取消检测。"""

    def __init__(self, ffmpeg_path: str, ffprobe_path: str = "") -> None:
        self.ffmpeg_path = ffmpeg_path
        self.ffprobe_path = ffprobe_path or (_resolve_ffprobe(ffmpeg_path) if ffmpeg_path else "")
        self.current_process: Optional[subprocess.Popen] = None

    def cancel_current(self) -> None:
        proc = self.current_process
        if proc is not None:
            threading.Thread(target=terminate_process, args=(proc,), daemon=True).start()

    def open_frame_reader(
        self,
        input_video: str,
        fps: int,
        hw_accel: str = "cpu",
        log: Optional[LogCallback] = None,
    ) -> subprocess.Popen:
        """以零落盘流式管道输出原始 BGR24 视频帧到 stdout。"""
        accel = _normalize_hwaccel(hw_accel)
        cmd = [self.ffmpeg_path, "-hide_banner", "-loglevel", "error"]
        if accel != "cpu":
            cmd.extend(["-hwaccel", accel])
        cmd.extend(
            [
                "-i",
                input_video,
                "-vf",
                f"fps={fps}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "pipe:1",
            ]
        )
        if log:
            log(f"启动流式解码管道 ({accel}): {' '.join(cmd)}")
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=10**7,
            **hidden_subprocess_kwargs(),
        )

    def open_frame_writer(
        self,
        output_video: str,
        width: int,
        height: int,
        fps: int,
        audio_source: str = "",
        hw_accel: str = "cpu",
        log: Optional[LogCallback] = None,
    ) -> subprocess.Popen:
        """以零落盘流式管道从 stdin 接收 BGR24 帧并硬件编码为 MP4（可选保留原视频音轨）。"""
        encoder_args = select_video_encoder(hw_accel, width=width, height=height)
        cmd = [
            self.ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
        ]
        if audio_source and os.path.exists(audio_source):
            cmd.extend(["-i", audio_source, "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", "-shortest"])
        cmd.extend(
            [
                *encoder_args,
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                output_video,
            ]
        )
        if log:
            log(f"启动流式编码管道 ({encoder_args[1]}): {' '.join(cmd)}")
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=10**7,
            **hidden_subprocess_kwargs(),
        )

    def probe_video(self, video_path: str, log: Optional[LogCallback] = None) -> Optional[VideoInfo]:
        """使用 ffprobe 获取视频宽、高、时长、帧率与旋转信息。"""
        if not self.ffprobe_path or not os.path.exists(self.ffprobe_path):
            if log:
                log(f"未找到 ffprobe: {self.ffprobe_path}")
            return None

        cmd = [
            self.ffprobe_path,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            video_path,
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                **hidden_subprocess_kwargs(),
            )
            if res.returncode != 0:
                if log:
                    log(f"ffprobe 分析失败: {res.stderr.strip()}")
                return None

            data = json.loads(res.stdout)
            video_stream = next(
                (s for s in data.get("streams", []) if s.get("codec_type") == "video"),
                None,
            )
            if not video_stream:
                if log:
                    log("未在文件中检测到视频流")
                return None

            width = int(video_stream.get("width", 0))
            height = int(video_stream.get("height", 0))
            duration = float(video_stream.get("duration") or data.get("format", {}).get("duration") or 0.0)

            fps = 30.0
            fps_str = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
            if "/" in fps_str:
                num, den = fps_str.split("/", 1)
                if float(den) > 0:
                    fps = round(float(num) / float(den), 2)
            elif fps_str:
                fps = float(fps_str)

            rotation = 0
            for k, v in (video_stream.get("tags") or {}).items():
                if k.lower() in ("rotate", "rotation"):
                    try:
                        rotation = int(float(v))
                    except ValueError:
                        pass
            # FFmpeg 5/6 默认将手机竖屏旋转角度存于 side_data_list 的 Display Matrix 中
            if rotation == 0:
                for sd in video_stream.get("side_data_list") or []:
                    if "rotation" in sd:
                        try:
                            rotation = int(round(float(sd["rotation"])))
                            break
                        except (ValueError, TypeError):
                            pass
            if abs(rotation) % 180 == 90:
                width, height = height, width

            return VideoInfo(width=width, height=height, duration=duration, fps=fps, rotation=rotation)
        except Exception as exc:
            if log:
                log(f"探测视频信息出错: {exc}")
            return None

    def extract_single_frame(
        self,
        input_video: str,
        timestamp_sec: float = 0.0,
        is_cancelled: Optional[CancelCheck] = None,
        timeout: float = 15.0,
    ):
        """按指定时间戳快速抽取单帧 BGR 图像（支持取消，供单帧 3D/深度图即时预览使用）。"""
        import tempfile
        import time

        import cv2
        import numpy as np

        ts = max(0.0, float(timestamp_sec))
        cmd = [
            self.ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{ts:.2f}",
            "-i",
            input_video,
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ]
        deadline = time.monotonic() + max(0.1, float(timeout))
        try:
            with tempfile.TemporaryFile() as out_file, tempfile.TemporaryFile() as err_file:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=out_file,
                    stderr=err_file,
                    **hidden_subprocess_kwargs(),
                )
                try:
                    while proc.poll() is None:
                        if is_cancelled and is_cancelled():
                            terminate_process(proc)
                            return None
                        if time.monotonic() >= deadline:
                            terminate_process(proc)
                            raise TimeoutError(f"抽帧超时（{float(timeout):.0f} 秒）")
                        time.sleep(0.05)
                    if proc.returncode != 0:
                        return None
                    out_file.seek(0)
                    raw = out_file.read()
                finally:
                    if proc.poll() is None:
                        terminate_process(proc)
        except OSError:
            return None
        if not raw:
            return None
        buf = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    def extract_frames(
        self,
        input_video: str,
        frames_dir: str,
        fps: int,
        hw_accel: str = "cpu",
        log: Optional[LogCallback] = None,
        progress: Optional[ProgressCallback] = None,
        is_cancelled: Optional[CancelCheck] = None,
    ) -> bool:
        """从视频中按指定帧率提取 JPG 帧图像，硬件加速失败时自动回退 CPU。"""
        os.makedirs(frames_dir, exist_ok=True)
        info = self.probe_video(input_video, log=log)
        total_frames = int(info.duration * fps) if (info and info.duration > 0) else 0

        accel = _normalize_hwaccel(hw_accel)
        output_pattern = os.path.join(frames_dir, "%05d.jpg")

        for attempt_accel in ([accel, "cpu"] if accel != "cpu" else ["cpu"]):
            cmd = [self.ffmpeg_path]
            if attempt_accel != "cpu":
                cmd.extend(["-hwaccel", attempt_accel])
            cmd.extend(["-i", input_video, "-vf", f"fps={fps}", "-q:v", "2", "-y", output_pattern])

            if log:
                log(f"执行分帧命令 ({attempt_accel}): {' '.join(cmd)}")

            self.current_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **hidden_subprocess_kwargs(),
            )
            assert self.current_process.stdout is not None
            for line in self.current_process.stdout:
                if is_cancelled and is_cancelled():
                    self.cancel_current()
                    if log:
                        log("用户已取消帧提取")
                    return False
                m = re.search(r"frame=\s*(\d+)", line)
                if m and total_frames > 0 and progress:
                    pct = min(int(int(m.group(1)) / total_frames * 100), 99)
                    progress(pct)

            rc = self.current_process.wait()
            self.current_process = None
            if rc == 0:
                if progress:
                    progress(100)
                count = len([f for f in os.listdir(frames_dir) if f.endswith(".jpg")])
                if log:
                    log(f"帧提取完成，共 {count} 帧")
                return count > 0

            if attempt_accel != "cpu" and log:
                log(f"硬件加速 ({attempt_accel}) 分帧失败 (返回码 {rc})，正在回退到 CPU 模式...")

        return False

    def create_video_from_frames(
        self,
        frames_dir: str,
        output_video: str,
        fps: int,
        hw_accel: str = "cpu",
        log: Optional[LogCallback] = None,
        progress: Optional[ProgressCallback] = None,
        is_cancelled: Optional[CancelCheck] = None,
    ) -> bool:
        """将帧序列合成为 MP4 视频。"""
        frame_files = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".png")))
        if not frame_files:
            if log:
                log(f"目录 {frames_dir} 中未找到帧图像")
            return False

        first_stem, first_ext = os.path.splitext(frame_files[0])
        if first_stem.isdigit():
            pattern = os.path.join(frames_dir, f"%0{len(first_stem)}d{first_ext}")
        else:
            pattern = os.path.join(frames_dir, f"%05d{first_ext}")

        total_frames = len(frame_files)
        accel = _normalize_hwaccel(hw_accel)

        for attempt_accel in ([accel, "cpu"] if accel != "cpu" else ["cpu"]):
            cmd = [self.ffmpeg_path]
            if attempt_accel != "cpu":
                cmd.extend(["-hwaccel", attempt_accel])
            cmd.extend(
                [
                    "-framerate",
                    str(fps),
                    "-i",
                    pattern,
                    *select_video_encoder(attempt_accel),
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-y",
                    output_video,
                ]
            )
            if log:
                log(f"执行帧合成命令 ({attempt_accel}): {' '.join(cmd)}")

            self.current_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **hidden_subprocess_kwargs(),
            )
            assert self.current_process.stdout is not None
            for line in self.current_process.stdout:
                if is_cancelled and is_cancelled():
                    self.cancel_current()
                    if log:
                        log("用户已取消视频合成")
                    return False
                m = re.search(r"frame=\s*(\d+)", line)
                if m and total_frames > 0 and progress:
                    pct = min(int(int(m.group(1)) / total_frames * 100), 99)
                    progress(pct)

            rc = self.current_process.wait()
            self.current_process = None
            if rc == 0:
                if progress:
                    progress(100)
                if log:
                    log(f"视频合成成功: {output_video}")
                return True

            if attempt_accel != "cpu" and log:
                log(f"硬件加速 ({attempt_accel}) 合成失败 (返回码 {rc})，正在回退到 CPU 模式...")

        return False

    def merge_stereo_videos(
        self,
        left_video: str,
        right_video: str,
        output_video: str,
        black_line: bool = False,
        black_line_width: int = 20,
        hw_accel: str = "cpu",
        log: Optional[LogCallback] = None,
        progress: Optional[ProgressCallback] = None,
        is_cancelled: Optional[CancelCheck] = None,
    ) -> bool:
        """将左眼与右眼视频水平拼接为并排裸眼 3D 视频，支持可选黑色分隔线。"""
        info = self.probe_video(left_video, log=log)
        duration = info.duration if info else 0.0
        accel = _normalize_hwaccel(hw_accel)

        if black_line and black_line_width > 0:
            filter_complex = (
                f"[0:v]pad=iw+{black_line_width}:ih:0:0:black[left_padded];"
                "[left_padded][1:v]hstack=inputs=2"
            )
        else:
            filter_complex = "[0:v][1:v]hstack=inputs=2"

        for attempt_accel in ([accel, "cpu"] if accel != "cpu" else ["cpu"]):
            if is_cancelled and is_cancelled():
                if log:
                    log("用户已取消左右眼合并")
                return False
            cmd = [self.ffmpeg_path]
            if attempt_accel != "cpu":
                cmd.extend(["-hwaccel", attempt_accel])
            cmd.extend(
                [
                    "-i",
                    left_video,
                    "-i",
                    right_video,
                    "-filter_complex",
                    filter_complex,
                    *select_video_encoder(attempt_accel),
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-y",
                    output_video,
                ]
            )
            if log:
                log(f"执行左右眼合并命令 ({attempt_accel}): {' '.join(cmd)}")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **hidden_subprocess_kwargs(),
            )
            self.current_process = proc
            try:
                assert proc.stdout is not None
                try:
                    for line in proc.stdout:
                        if is_cancelled and is_cancelled():
                            self.cancel_current()
                            if log:
                                log("用户已取消左右眼合并")
                            return False
                        t_match = re.search(r"time=(\d+):(\d+):(\d+)\.(\d+)", line)
                        if t_match and duration > 0 and progress:
                            h, m, s, cs = map(int, t_match.groups())
                            cur = h * 3600 + m * 60 + s + cs / 100.0
                            progress(min(int(cur / duration * 100), 99))
                except (OSError, ValueError):
                    pass
                rc = proc.wait()
            finally:
                if self.current_process is proc:
                    self.current_process = None

            if is_cancelled and is_cancelled():
                _safe_remove_file(output_video)
                if log:
                    log("用户已取消左右眼合并，已清理未完成文件")
                return False
            if rc == 0:
                if progress:
                    progress(100)
                if log:
                    log(f"左右眼视频合并成功: {output_video}")
                return True

            if attempt_accel != "cpu" and log:
                log(f"硬件加速 ({attempt_accel}) 合并失败 (返回码 {rc})，正在回退到 CPU 模式...")

        return False

    def crop_video(
        self,
        input_video: str,
        output_video: str,
        params: CropParams,
        hw_accel: str = "cpu",
        log: Optional[LogCallback] = None,
        progress: Optional[ProgressCallback] = None,
        is_cancelled: Optional[CancelCheck] = None,
    ) -> bool:
        """按裁切参数裁切视频并保留音频。"""
        info = self.probe_video(input_video, log=log)
        duration = info.duration if info else 0.0
        accel = _normalize_hwaccel(hw_accel)

        if params.pad:
            vf = f"pad={params.width}:{params.target_height}:0:{params.pad_top}:black"
        else:
            vf = f"crop={params.width}:{params.height}:{params.x}:{params.y}"

        for attempt_accel in ([accel, "cpu"] if accel != "cpu" else ["cpu"]):
            if is_cancelled and is_cancelled():
                if log:
                    log("用户已取消视频裁切")
                return False
            cmd = [self.ffmpeg_path, "-y"]
            if attempt_accel != "cpu":
                cmd.extend(["-hwaccel", attempt_accel])
            cmd.extend(
                [
                    "-i",
                    input_video,
                    "-vf",
                    vf,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "23",
                    "-c:a",
                    "copy",
                    output_video,
                ]
            )
            if log:
                log(f"执行视频裁切命令 ({attempt_accel}): {' '.join(cmd)}")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **hidden_subprocess_kwargs(),
            )
            self.current_process = proc
            try:
                assert proc.stdout is not None
                try:
                    for line in proc.stdout:
                        if is_cancelled and is_cancelled():
                            self.cancel_current()
                            if log:
                                log("用户已取消视频裁切")
                            return False
                        t_match = re.search(r"time=(\d+):(\d+):(\d+)\.(\d+)", line)
                        if t_match and duration > 0 and progress:
                            h, m, s, cs = map(int, t_match.groups())
                            cur = h * 3600 + m * 60 + s + cs / 100.0
                            progress(min(int(cur / duration * 100), 99))
                except (OSError, ValueError):
                    pass
                rc = proc.wait()
            finally:
                if self.current_process is proc:
                    self.current_process = None

            if is_cancelled and is_cancelled():
                _safe_remove_file(output_video)
                if log:
                    log("用户已取消视频裁切，已清理未完成文件")
                return False
            if rc == 0:
                if progress:
                    progress(100)
                if log:
                    log(f"视频裁切成功: {output_video}")
                return True

            if attempt_accel != "cpu" and log:
                log(f"硬件加速 ({attempt_accel}) 裁切失败 (返回码 {rc})，正在回退到 CPU 模式...")

        return False


class VideoMergeWorker(QThread):
    """左右眼视频合并后台线程。"""

    progress_updated = Signal(int)
    log_message = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(
        self,
        ffmpeg_path: str,
        left_video: str,
        right_video: str,
        output_video: str,
        black_line: bool = False,
        black_line_width: int = 20,
        hw_accel: str = "cpu",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.service = FFmpegService(ffmpeg_path)
        self.left_video = left_video
        self.right_video = right_video
        self.output_video = output_video
        self.black_line = black_line
        self.black_line_width = black_line_width
        self.hw_accel = hw_accel
        self._cancelled = False

    def stop(self) -> None:
        self._cancelled = True
        self.service.cancel_current()

    def run(self) -> None:
        ok = self.service.merge_stereo_videos(
            left_video=self.left_video,
            right_video=self.right_video,
            output_video=self.output_video,
            black_line=self.black_line,
            black_line_width=self.black_line_width,
            hw_accel=self.hw_accel,
            log=self.log_message.emit,
            progress=self.progress_updated.emit,
            is_cancelled=lambda: self._cancelled,
        )
        if self._cancelled:
            self.finished_signal.emit(False, "已取消左右眼合并")
        elif ok:
            self.finished_signal.emit(True, self.output_video)
        else:
            self.finished_signal.emit(False, "左右眼视频合并失败，请查看日志")


class VideoCropWorker(QThread):
    """视频裁切后台线程。"""

    progress_updated = Signal(int)
    log_message = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(
        self,
        ffmpeg_path: str,
        input_video: str,
        output_video: str,
        crop_params: CropParams,
        hw_accel: str = "cpu",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.service = FFmpegService(ffmpeg_path)
        self.input_video = input_video
        self.output_video = output_video
        self.crop_params = crop_params
        self.hw_accel = hw_accel
        self._cancelled = False

    def stop(self) -> None:
        self._cancelled = True
        self.service.cancel_current()

    def run(self) -> None:
        ok = self.service.crop_video(
            input_video=self.input_video,
            output_video=self.output_video,
            params=self.crop_params,
            hw_accel=self.hw_accel,
            log=self.log_message.emit,
            progress=self.progress_updated.emit,
            is_cancelled=lambda: self._cancelled,
        )
        if self._cancelled:
            self.finished_signal.emit(False, "已取消视频裁切")
        elif ok:
            self.finished_signal.emit(True, self.output_video)
        else:
            self.finished_signal.emit(False, "视频裁切失败，请查看日志")
