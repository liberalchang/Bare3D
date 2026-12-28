"""视差版（时间偏移）批量裸眼 3D 视频处理线程。"""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List, Optional

from PySide6.QtCore import QThread, Signal

from bare3d.resources import get_watermark_bytes

from .subprocess_utils import hidden_subprocess_kwargs, terminate_process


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
    video_bitrate: str = "1200k"
    output_fps: int = 25
    output_dir: str = ""


class ParallaxWorker(QThread):
    """基于时间偏移的左右眼裸眼 3D 视频批量转换线程。"""

    progress_updated = Signal(int, int)  # completed, total
    status_changed = Signal(str)
    log_message = Signal(str)
    error_occurred = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(self, config: ParallaxConfig, parent=None) -> None:
        super().__init__(parent)
        self.cfg = config
        self._cancelled = False
        self._current_proc: Optional[subprocess.Popen] = None

    def stop(self) -> None:
        self._cancelled = True
        terminate_process(self._current_proc)

    def _run_cmd(self, cmd: List[str]) -> subprocess.CompletedProcess:
        self._current_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **hidden_subprocess_kwargs(),
        )
        stdout, stderr = self._current_proc.communicate()
        rc = self._current_proc.returncode
        self._current_proc = None
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, output=stdout, stderr=stderr)
        return subprocess.CompletedProcess(cmd, rc, stdout, stderr)

    @staticmethod
    def _hw_prefix(ffmpeg_path: str, hw: str) -> List[str]:
        if hw == "nvidia":
            return [ffmpeg_path, "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        if hw == "amd":
            return [ffmpeg_path, "-hwaccel", "d3d11va"]
        if hw == "qsv":
            return [ffmpeg_path, "-hwaccel", "qsv", "-hwaccel_output_format", "qsv"]
        return [ffmpeg_path]

    @staticmethod
    def _encoder_args(hw: str, include_preset: bool = False) -> List[str]:
        if hw == "nvidia":
            return ["-c:v", "h264_nvenc", *(["-preset", "medium"] if include_preset else [])]
        if hw == "amd":
            return ["-c:v", "h264_amf"]
        if hw == "qsv":
            return ["-c:v", "h264_qsv", *(["-preset", "medium"] if include_preset else [])]
        return ["-c:v", "libx264", *(["-preset", "medium"] if include_preset else [])]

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
                else:
                    out_stem = stem

                output_file = f"{out_stem}_3D{ext}"
                temp_offset_file = f"{out_stem}_bare3d_offset_tmp{ext}"
                temp_wm_file = f"{out_stem}_bare3d_wm_tmp{ext}"

                try:
                    processing_input = input_file

                    # 步骤 1（可选）：叠加底部水印
                    if self.cfg.add_watermark and watermark_path:
                        self.status_changed.emit(f"正在添加水印: {basename}")
                        scale_filter = f"scale=iw*{self.cfg.watermark_size}:ih*{self.cfg.watermark_size}"
                        filter_complex = (
                            f"[1:v]{scale_filter}[watermark];"
                            "[0:v][watermark]overlay=(W-w)/2:(H-h-10)"
                        )
                        wm_ok = False
                        for attempt_hw in ([active_hw, "cpu"] if active_hw != "cpu" else ["cpu"]):
                            try:
                                wm_cmd = [
                                    *self._hw_prefix(self.cfg.ffmpeg_path, attempt_hw),
                                    "-i",
                                    input_file,
                                    "-i",
                                    watermark_path,
                                    "-filter_complex",
                                    filter_complex,
                                    *self._encoder_args(attempt_hw),
                                    "-c:a",
                                    "copy",
                                    "-y",
                                    temp_wm_file,
                                ]
                                self.log_message.emit(f"执行水印命令 ({attempt_hw}): {' '.join(wm_cmd)}")
                                self._run_cmd(wm_cmd)
                                processing_input = temp_wm_file
                                wm_ok = True
                                break
                            except Exception as wm_exc:
                                self.log_message.emit(f"水印命令失败 ({attempt_hw}): {wm_exc}")
                                if attempt_hw != "cpu":
                                    active_hw = "cpu"
                                    self.log_message.emit("硬件加速添加水印失败，自动切换为 CPU 模式")
                        if not wm_ok:
                            self.log_message.emit("水印叠加失败，将使用原始视频继续后续处理")

                    if self._cancelled:
                        break

                    # 步骤 2：按时间偏移裁剪出偏移画面
                    self.status_changed.emit(f"正在生成时间偏移画面: {basename}")
                    offset_str = f"00:00:00.{self.cfg.time_offset_ms:03d}"
                    for attempt_hw in ([active_hw, "cpu"] if active_hw != "cpu" else ["cpu"]):
                        try:
                            if attempt_hw == "cpu":
                                cmd1 = [
                                    self.cfg.ffmpeg_path,
                                    "-ss",
                                    offset_str,
                                    "-i",
                                    processing_input,
                                    "-vcodec",
                                    "copy",
                                    "-acodec",
                                    "copy",
                                    "-y",
                                    temp_offset_file,
                                ]
                            else:
                                cmd1 = [
                                    *self._hw_prefix(self.cfg.ffmpeg_path, attempt_hw),
                                    "-ss",
                                    offset_str,
                                    "-i",
                                    processing_input,
                                    *self._encoder_args(attempt_hw),
                                    "-c:a",
                                    "copy",
                                    "-y",
                                    temp_offset_file,
                                ]
                            self.log_message.emit(f"执行时间偏移命令 ({attempt_hw}): {' '.join(cmd1)}")
                            self._run_cmd(cmd1)
                            break
                        except Exception as cut_exc:
                            self.log_message.emit(f"时间偏移失败 ({attempt_hw}): {cut_exc}")
                            if attempt_hw != "cpu":
                                active_hw = "cpu"
                                self.log_message.emit("硬件加速偏移失败，自动切换为 CPU 模式")
                            else:
                                raise

                    if self._cancelled:
                        break

                    # 步骤 3：合成左右并排裸眼 3D 视频（含可选黑色分隔线）
                    self.status_changed.emit(f"正在合成 3D 视频: {basename}")
                    escaped_temp = temp_offset_file.replace("\\", "\\\\").replace(":", "\\:")
                    if self.cfg.add_black_line and self.cfg.black_line_width > 0:
                        bw = self.cfg.black_line_width
                        vf_cmd = (
                            f"movie='{escaped_temp}' [in1]; "
                            f"[in]pad=iw*2+{bw}:ih:iw+{bw}:0[middle]; "
                            f"[middle]drawbox=x=iw/2:y=0:w={bw}:h=ih:color=black:t=fill[in0]; "
                            "[in0][in1] overlay=0:0 [out]"
                        )
                    else:
                        vf_cmd = (
                            f"movie='{escaped_temp}' [in1]; "
                            "[in]pad=iw*2:ih:iw:0[in0]; "
                            "[in0][in1] overlay=0:0 [out]"
                        )

                    for attempt_hw in ([active_hw, "cpu"] if active_hw != "cpu" else ["cpu"]):
                        try:
                            cmd2 = [
                                *self._hw_prefix(self.cfg.ffmpeg_path, attempt_hw),
                                "-i",
                                processing_input,
                                "-vf",
                                vf_cmd,
                                *self._encoder_args(attempt_hw, include_preset=True),
                                "-b:v",
                                self.cfg.video_bitrate,
                                "-r:v",
                                str(self.cfg.output_fps),
                                "-f",
                                "mp4",
                                "-y",
                                output_file,
                            ]
                            self.log_message.emit(f"执行 3D 合成命令 ({attempt_hw}): {' '.join(cmd2)}")
                            self._run_cmd(cmd2)
                            break
                        except Exception as merge_exc:
                            self.log_message.emit(f"3D 合成失败 ({attempt_hw}): {merge_exc}")
                            if attempt_hw != "cpu":
                                active_hw = "cpu"
                                self.log_message.emit("硬件加速 3D 合成失败，自动切换为 CPU 模式")
                            else:
                                raise

                    succeeded += 1
                    self.log_message.emit(f"输出成功: {output_file}")
                except Exception as file_exc:
                    failed_files.append(basename)
                    err_msg = f"处理 {basename} 失败: {file_exc}"
                    self.log_message.emit(err_msg)
                    self.error_occurred.emit(err_msg)
                finally:
                    for tmp in (temp_offset_file, temp_wm_file):
                        if os.path.exists(tmp):
                            try:
                                os.remove(tmp)
                            except OSError:
                                pass

                self.progress_updated.emit(idx + 1, total)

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
