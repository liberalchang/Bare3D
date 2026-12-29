"""视差版（时间偏移）批量裸眼 3D 视频处理线程（单通道零临时文件滤镜图 + 硬件编码 + 保留原音轨）。"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

from PySide6.QtCore import QThread, Signal

from bare3d.resources import get_watermark_bytes

from .ffmpeg_service import FFmpegService, select_video_encoder
from .subprocess_utils import hidden_subprocess_kwargs, terminate_process

_FFMPEG_TIME_RE = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")


def parse_ffmpeg_time_seconds(line: str) -> Optional[float]:
    """从 FFmpeg stderr 输出行中提取当前编码进度时间（秒）。"""
    m = _FFMPEG_TIME_RE.search(line)
    if not m:
        return None
    hours = int(m.group(1))
    minutes = int(m.group(2))
    seconds = float(m.group(3))
    return hours * 3600.0 + minutes * 60.0 + seconds


@dataclass
class ParallaxConfig:
    """视差版转换任务参数。"""

    ffmpeg_path: str
    input_files: List[str]
    time_offset_ms: int = 30
    add_black_line: bool = False
    black_line_width: int = 1
    add_watermark: bool = False
    watermark_size: float = 1.0
    custom_watermark_path: str = ""
    hw_accel: str = "cpu"  # cpu | nvidia | amd | qsv
    video_bitrate: str = ""  # 留空则自动使用高质量 CQ/CRF 模式
    output_fps: int = 0  # 0 表示保持原视频帧率
    output_dir: str = ""


class ParallaxWorker(QThread):
    """基于时间偏移的左右眼裸眼 3D 视频批量转换线程（单次 FFmpeg 滤镜图直接出片 + 单文件平滑进度）。"""

    progress_updated = Signal(int, int)  # completed, total
    overall_progress = Signal(int, str)  # percent (0..100), detail label
    status_changed = Signal(str)
    log_message = Signal(str)
    error_occurred = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(self, config: ParallaxConfig, parent=None) -> None:
        super().__init__(parent)
        self.cfg = config
        self._cancelled = False
        self._current_proc: Optional[subprocess.Popen] = None
        self._ffmpeg = FFmpegService(config.ffmpeg_path)
        self.last_output_dir: str = ""

    def stop(self) -> None:
        self._cancelled = True
        proc = self._current_proc
        if proc is not None:
            threading.Thread(target=terminate_process, args=(proc,), daemon=True).start()

    def _run_cmd(
        self,
        cmd: List[str],
        duration_sec: float = 0.0,
        file_idx: int = 0,
        total_files: int = 1,
    ) -> subprocess.CompletedProcess:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
            **hidden_subprocess_kwargs(),
        )
        self._current_proc = proc
        stderr_tail: List[str] = []
        last_pct = -1
        last_emit = 0.0
        try:
            if proc.stderr is not None:
                buf = b""
                while True:
                    try:
                        chunk = proc.stderr.read(4096)
                    except (OSError, ValueError):
                        break
                    if not chunk:
                        break
                    buf += chunk
                    parts = re.split(rb"[\r\n]+", buf)
                    buf = parts.pop()
                    for raw_line in parts:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        stderr_tail.append(line)
                        if len(stderr_tail) > 25:
                            stderr_tail.pop(0)
                        if duration_sec > 0.0:
                            cur_sec = parse_ffmpeg_time_seconds(line)
                            if cur_sec is not None:
                                file_frac = min(0.99, max(0.0, cur_sec / duration_sec))
                                overall_pct = min(99, int(((file_idx + file_frac) / max(1, total_files)) * 100))
                                now = time.monotonic()
                                if overall_pct != last_pct and (now - last_emit >= 0.15 or overall_pct > last_pct):
                                    last_pct = overall_pct
                                    last_emit = now
                                    file_pct = int(file_frac * 100)
                                    self.overall_progress.emit(
                                        overall_pct,
                                        f"{file_idx + 1}/{total_files} · 当前 {file_pct}% (总 {overall_pct}%)",
                                    )
            rc = proc.poll()
            if rc is None:
                rc = proc.wait()
        finally:
            if self._current_proc is proc:
                self._current_proc = None
        stderr_text = "\n".join(stderr_tail)
        if self._cancelled:
            raise InterruptedError("任务已取消")
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, output="", stderr=stderr_text)
        return subprocess.CompletedProcess(cmd, rc, "", stderr_text)

    @staticmethod
    def _hw_decode_prefix(ffmpeg_path: str, hw: str) -> List[str]:
        if hw == "nvidia":
            return [ffmpeg_path, "-hwaccel", "cuda"]
        if hw == "amd":
            return [ffmpeg_path, "-hwaccel", "d3d11va"]
        if hw == "qsv":
            return [ffmpeg_path, "-hwaccel", "qsv"]
        return [ffmpeg_path]

    def _prepare_watermark(self) -> tuple[Optional[str], bool]:
        """返回 (水印路径, 是否为需要清理的临时文件)。"""
        if not self.cfg.add_watermark:
            return None, False
        if self.cfg.custom_watermark_path and os.path.exists(self.cfg.custom_watermark_path):
            self.log_message.emit(f"使用自定义水印: {self.cfg.custom_watermark_path}")
            return self.cfg.custom_watermark_path, False

        fd, temp_path = tempfile.mkstemp(suffix=".png", prefix="bare3d_mark_")
        os.close(fd)
        with open(temp_path, "wb") as f:
            f.write(get_watermark_bytes())
        self.log_message.emit("已加载内置底部标记水印")
        return temp_path, True

    def _build_filter_complex(self, has_watermark: bool) -> str:
        """构建单次执行的零临时文件滤镜图：可选水印 -> 时间偏移分流 -> 可选黑线 -> 水平并排。"""
        parts: List[str] = []
        if has_watermark:
            scale_expr = f"scale=iw*{self.cfg.watermark_size}:ih*{self.cfg.watermark_size}"
            parts.append(f"[1:v]{scale_expr}[wm]")
            parts.append("[0:v][wm]overlay=(W-w)/2:(H-h-10)[base]")
        else:
            parts.append("[0:v]null[base]")

        offset_sec = max(0.001, self.cfg.time_offset_ms / 1000.0)
        parts.append("[base]split=2[orig][delayed_in]")
        parts.append(f"[delayed_in]trim=start={offset_sec:.3f},setpts=PTS-STARTPTS[left]")
        parts.append("[orig]setpts=PTS-STARTPTS[right]")

        if self.cfg.add_black_line and self.cfg.black_line_width > 0:
            bw = self.cfg.black_line_width
            if bw % 2 != 0:
                bw += 1
            parts.append(f"[left]pad=iw+{bw}:ih:0:0:black[left_pad]")
            parts.append("[left_pad][right]hstack=inputs=2:shortest=1[vout]")
        else:
            parts.append("[left][right]hstack=inputs=2:shortest=1[vout]")

        return ";".join(parts)

    def run(self) -> None:
        total = len(self.cfg.input_files)
        if total == 0:
            self.finished_signal.emit(False, "未选择任何输入视频")
            return

        watermark_path: Optional[str] = None
        watermark_is_temp = False
        try:
            watermark_path, watermark_is_temp = self._prepare_watermark()
        except Exception as exc:
            msg = f"准备水印图片失败: {exc}"
            self.log_message.emit(msg)
            self.finished_signal.emit(False, msg)
            return

        active_hw = self.cfg.hw_accel
        succeeded = 0
        failed_files: List[str] = []

        try:
            for idx, input_file in enumerate(self.cfg.input_files):
                if self._cancelled:
                    self.log_message.emit("用户已取消批量处理")
                    self.finished_signal.emit(False, "任务已取消")
                    return

                basename = os.path.basename(input_file)
                self.status_changed.emit(f"正在处理 ({idx + 1}/{total}): {basename}")
                self.log_message.emit(f"===== 开始处理 [{idx + 1}/{total}]: {input_file} =====")

                stem, ext = os.path.splitext(input_file)
                if self.cfg.output_dir:
                    os.makedirs(self.cfg.output_dir, exist_ok=True)
                    out_stem = os.path.join(self.cfg.output_dir, os.path.basename(stem))
                    self.last_output_dir = self.cfg.output_dir
                else:
                    out_stem = stem
                    self.last_output_dir = os.path.dirname(input_file)

                output_file = f"{out_stem}_3D{ext}"
                has_wm = bool(self.cfg.add_watermark and watermark_path)
                filter_complex = self._build_filter_complex(has_watermark=has_wm)

                info = self._ffmpeg.probe_video(input_file)
                duration_sec = info.duration if info is not None and info.duration > 0 else 0.0
                out_w = (info.width * 2) if info is not None and info.width > 0 else 0
                out_h = info.height if info is not None and info.height > 0 else 0

                try:
                    for attempt_hw in ([active_hw, "cpu"] if active_hw != "cpu" else ["cpu"]):
                        if self._cancelled:
                            break
                        try:
                            cmd = [
                                *self._hw_decode_prefix(self.cfg.ffmpeg_path, attempt_hw),
                                "-i",
                                input_file,
                            ]
                            if has_wm and watermark_path:
                                cmd.extend(["-i", watermark_path])

                            cmd.extend(
                                [
                                    "-filter_complex",
                                    filter_complex,
                                    "-map",
                                    "[vout]",
                                    "-map",
                                    "0:a?",
                                    *select_video_encoder(attempt_hw, width=out_w, height=out_h),
                                    "-pix_fmt",
                                    "yuv420p",
                                    "-c:a",
                                    "copy",
                                    "-shortest",
                                    "-movflags",
                                    "+faststart",
                                ]
                            )
                            if self.cfg.video_bitrate:
                                cmd.extend(["-b:v", self.cfg.video_bitrate])
                            if self.cfg.output_fps > 0:
                                cmd.extend(["-r:v", str(self.cfg.output_fps)])
                            cmd.extend(["-y", output_file])

                            self.log_message.emit(f"执行单通道 3D 合成 ({attempt_hw}): {' '.join(cmd)}")
                            self._run_cmd(cmd, duration_sec=duration_sec, file_idx=idx, total_files=total)
                            break
                        except Exception as merge_exc:
                            if self._cancelled:
                                break
                            self.log_message.emit(f"单通道 3D 合成失败 ({attempt_hw}): {merge_exc}")
                            if attempt_hw != "cpu":
                                active_hw = "cpu"
                                self.log_message.emit("硬件加速合成失败，自动回退为 CPU 模式")
                            else:
                                raise

                    if self._cancelled:
                        if os.path.exists(output_file):
                            try:
                                os.remove(output_file)
                            except OSError:
                                pass
                        self.log_message.emit("用户已取消批量处理，已清理未完成文件")
                        self.finished_signal.emit(False, "任务已取消")
                        return

                    succeeded += 1
                    self.log_message.emit(f"输出成功（零临时文件，已保留原音轨）: {output_file}")
                except Exception as file_exc:
                    if self._cancelled:
                        if os.path.exists(output_file):
                            try:
                                os.remove(output_file)
                            except OSError:
                                pass
                        self.log_message.emit("用户已取消批量处理，已清理未完成文件")
                        self.finished_signal.emit(False, "任务已取消")
                        return
                    failed_files.append(basename)
                    err_msg = f"处理 {basename} 失败: {file_exc}"
                    self.log_message.emit(err_msg)
                    self.error_occurred.emit(err_msg)

                self.progress_updated.emit(idx + 1, total)
                done_pct = int((idx + 1) / total * 100)
                self.overall_progress.emit(done_pct, f"{idx + 1}/{total} ({done_pct}%)")

            if self._cancelled:
                self.finished_signal.emit(False, "任务已取消")
            elif failed_files:
                self.finished_signal.emit(
                    succeeded > 0,
                    f"处理完成：成功 {succeeded}/{total}，失败 {len(failed_files)} 个 ({', '.join(failed_files)})",
                )
            else:
                self.finished_signal.emit(True, f"全部 {succeeded} 个视差 3D 视频处理完成")
        finally:
            if watermark_is_temp and watermark_path and os.path.exists(watermark_path):
                try:
                    os.remove(watermark_path)
                except OSError:
                    pass
