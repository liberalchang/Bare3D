"""深度图版三线程异步零落盘流式流水线：解码线程 -> GPU 深度估计/时序稳定/立体合成 -> 编码写入线程（支持 Full/Half-SBS、4K HEVC 自动切换与原音轨保留）。"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QThread, Signal

from .depth_worker import DepthEstimator
from .ffmpeg_service import FFmpegService
from .stereo_worker import STEREO_ENGINE_GPU_GRID, StereoViewGenerator
from .subprocess_utils import terminate_process
from .temporal_depth import TemporalDepthStabilizer


def _drain_stderr(proc: subprocess.Popen, collector: List[str]) -> threading.Thread:
    """后台排空子进程 stderr，防止 Windows 管道缓冲区写满导致死锁。"""

    def _worker() -> None:
        if proc.stderr is None:
            return
        try:
            for raw in proc.stderr:
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    collector.append(line)
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t


def _read_exact(stream, num_bytes: int) -> bytes:
    """从管道精确读取一帧字节数，遇到 EOF 时返回空字节。"""
    chunks = []
    remaining = num_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _safe_remove(path: str) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


@dataclass
class DepthPipelineConfig:
    """深度图版全流程任务配置（支持三段式可插拔管线、Full/Half-SBS 与自定义输出目录）。"""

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
    # 三段式管线质量与立体合成参数
    quality_preset: str = "balanced"  # fast | balanced | high_quality
    stereo_engine: str = STEREO_ENGINE_GPU_GRID  # gpu_grid | neural_mlbw | opencv_cpu
    convergence: float = 0.50  # 0.0 (纯入屏) ~ 0.5 (均衡) ~ 1.0 (强出屏)
    edge_dilation: int = 2  # 前景边缘膨胀像素 (0-6)
    ema_normalize: bool = True  # EMA 跨帧防闪烁归一化
    temporal_smooth: float = 0.35  # 运动门控帧间深度平滑 (0.0-0.8)
    occlusion_heal: bool = True  # 轻量遮挡拉伸柔化
    stereo_model_path: str = ""  # 可选：指定神经立体权重路径
    sbs_mode: str = "full"  # full (全宽并排) | half (半宽并排)
    output_dir: str = ""  # 留空则输出到原视频所在目录
    extra_models_dirs: tuple[str, ...] = ()  # 附加只读模型目录（如安装目录 models/）


class DepthPipelineWorker(QThread):
    """三线程异步有界队列流式执行深度图版 3D 转换全流程（支持非阻塞取消与残缺文件清理）。"""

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
        self._active_procs: List[subprocess.Popen] = []

    def stop(self) -> None:
        self._cancelled = True
        self._ffmpeg.cancel_current()
        procs = list(self._active_procs)
        if procs:
            def _kill_all() -> None:
                for proc in procs:
                    terminate_process(proc)

            threading.Thread(target=_kill_all, daemon=True).start()

    def _close_proc(self, proc: Optional[subprocess.Popen], is_writer: bool = False) -> int:
        if proc is None:
            return 0
        try:
            if is_writer and proc.stdin is not None:
                proc.stdin.close()
            if not is_writer and proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        try:
            return proc.wait(timeout=30)
        except Exception:
            terminate_process(proc)
            return -1

    def _cleanup_outputs(self, paths: List[str]) -> None:
        for p in paths:
            _safe_remove(p)

    def run(self) -> None:
        base_dir = self.cfg.output_dir.strip() or os.path.dirname(self.cfg.input_video)
        os.makedirs(base_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(self.cfg.input_video))[0]

        left_video = os.path.join(base_dir, f"{stem}_left_eye.mp4")
        right_video = os.path.join(base_dir, f"{stem}_right_eye.mp4")
        sbs_suffix = "_3D_half_sbs.mp4" if self.cfg.sbs_mode == "half" else "_3D_depth.mp4"
        merged_video = os.path.join(base_dir, f"{stem}{sbs_suffix}")
        target_outputs = [merged_video] if self.cfg.auto_merge else [left_video, right_video]

        reader_proc: Optional[subprocess.Popen] = None
        writer_procs: List[subprocess.Popen] = []
        estimator: Optional[DepthEstimator] = None
        stereo: Optional[StereoViewGenerator] = None

        def emit_stage(stage_idx: int, label: str, pct: int) -> None:
            self.stage_changed.emit(f"步骤 {stage_idx}/3 · {label}")
            self.stage_progress.emit(pct)
            if stage_idx == 1:
                overall = int(pct * 0.1)
            elif stage_idx == 2:
                overall = 10 + int(pct * 0.85)
            else:
                overall = 95 + int(pct * 0.05)
            self.overall_progress.emit(min(overall, 100))

        try:
            import cv2
            import torch

            # ==================== 阶段 1/3：探测视频并初始化深度与立体引擎 ====================
            emit_stage(1, "探测视频与初始化 AI 引擎", 10)
            info = self._ffmpeg.probe_video(self.cfg.input_video, log=self.log_message.emit)
            if info is None or info.width <= 0 or info.height <= 0:
                self.finished_signal.emit(False, "无法探测输入视频分辨率，请检查 ffprobe 与视频文件", {})
                return

            width, height = info.width, info.height
            enc_w = width if width % 2 == 0 else width - 1
            enc_h = height if height % 2 == 0 else height - 1
            is_half_sbs = self.cfg.auto_merge and self.cfg.sbs_mode == "half"
            eye_out_w = max(2, (enc_w // 2) - ((enc_w // 2) % 2)) if is_half_sbs else enc_w

            est_total = max(1, int(round(info.duration * self.cfg.fps))) if info.duration > 0 else 0
            sbs_tag = "Half-SBS 半宽" if is_half_sbs else "Full-SBS 全宽"
            self.log_message.emit(
                f"三线程异步流式管线启动 [{self.cfg.quality_preset} · {sbs_tag}]: "
                f"{width}x{height} · 目标 {self.cfg.fps} fps · 预估约 {est_total} 帧"
            )

            estimator = DepthEstimator(
                models_dir=self.cfg.models_dir,
                model_type=self.cfg.model_type,
                hardware_accel=self.cfg.depth_accel,
                extra_models_dirs=list(self.cfg.extra_models_dirs),
            )
            if not estimator.load_model(log=self.log_message.emit):
                self.finished_signal.emit(False, "深度模型加载失败", {})
                return

            use_depth_cuda = estimator.device is not None and estimator.device.type == "cuda"
            effective_stereo_accel = self.cfg.stereo_accel
            if use_depth_cuda and "cuda" not in effective_stereo_accel.lower():
                effective_stereo_accel = "cuda"

            stereo = StereoViewGenerator(
                shift_strength=self.cfg.shift_strength,
                hardware_accel=effective_stereo_accel,
                use_parallel=False,
                num_workers=1,
                convergence=self.cfg.convergence,
                edge_dilation=self.cfg.edge_dilation,
                occlusion_heal=self.cfg.occlusion_heal,
                stereo_engine=self.cfg.stereo_engine,
                models_dir=self.cfg.models_dir,
                stereo_model_path=self.cfg.stereo_model_path,
                extra_models_dirs=list(self.cfg.extra_models_dirs),
            )
            stereo.prepare(log=self.log_message.emit)

            stabilizer = TemporalDepthStabilizer(
                ema_normalize=self.cfg.ema_normalize,
                ema_decay=0.92,
                temporal_smooth=self.cfg.temporal_smooth,
            )
            self.log_message.emit(
                f"时序稳定器已就绪: EMA 防闪烁={'开' if self.cfg.ema_normalize else '关'} · "
                f"运动门控时序平滑={self.cfg.temporal_smooth:.2f}"
            )

            emit_stage(1, "探测视频与初始化 AI 引擎", 100)

            if self._cancelled:
                self.finished_signal.emit(False, "任务已取消", {})
                return

            # ==================== 阶段 2/3 & 3/3：三线程异步流式（支持硬件编码失败自动回退 CPU） ====================
            black_w = (
                self.cfg.black_line_width
                if (self.cfg.auto_merge and self.cfg.black_line and self.cfg.black_line_width > 0)
                else 0
            )
            if self.cfg.auto_merge and (eye_out_w * 2 + black_w) % 2 != 0:
                black_w += 1
            black_sep = np.zeros((enc_h, black_w, 3), dtype=np.uint8) if black_w > 0 else None

            hw_attempts = [self.cfg.ffmpeg_accel, "cpu"] if self.cfg.ffmpeg_accel != "cpu" else ["cpu"]
            frame_idx = 0
            t_start = time.monotonic()

            for attempt_idx, active_ffmpeg_hw in enumerate(hw_attempts):
                if self._cancelled:
                    break
                if attempt_idx > 0:
                    stabilizer = TemporalDepthStabilizer(
                        ema_normalize=self.cfg.ema_normalize,
                        ema_decay=0.92,
                        temporal_smooth=self.cfg.temporal_smooth,
                    )
                    self.log_message.emit(
                        f"硬件编码器 ({hw_attempts[attempt_idx - 1]}) 启动失败或中断，已自动回退至 CPU (libx264) 重新编码"
                    )

                emit_stage(2, "流式 AI 深度估计与 3D 编码", 0)

                reader_stderr: List[str] = []
                writer_stderrs: List[List[str]] = []

                reader_proc = self._ffmpeg.open_frame_reader(
                    input_video=self.cfg.input_video,
                    fps=self.cfg.fps,
                    hw_accel=active_ffmpeg_hw,
                    log=self.log_message.emit,
                )
                self._active_procs.append(reader_proc)
                _drain_stderr(reader_proc, reader_stderr)

                if self.cfg.auto_merge:
                    sbs_w = eye_out_w * 2 + black_w
                    writer_procs = [
                        self._ffmpeg.open_frame_writer(
                            output_video=merged_video,
                            width=sbs_w,
                            height=enc_h,
                            fps=self.cfg.fps,
                            audio_source=self.cfg.input_video,
                            hw_accel=active_ffmpeg_hw,
                            log=self.log_message.emit,
                        )
                    ]
                else:
                    writer_procs = [
                        self._ffmpeg.open_frame_writer(
                            output_video=left_video,
                            width=enc_w,
                            height=enc_h,
                            fps=self.cfg.fps,
                            audio_source=self.cfg.input_video,
                            hw_accel=active_ffmpeg_hw,
                            log=self.log_message.emit,
                        ),
                        self._ffmpeg.open_frame_writer(
                            output_video=right_video,
                            width=enc_w,
                            height=enc_h,
                            fps=self.cfg.fps,
                            audio_source=self.cfg.input_video,
                            hw_accel=active_ffmpeg_hw,
                            log=self.log_message.emit,
                        ),
                    ]

                self._active_procs.extend(writer_procs)
                for wp in writer_procs:
                    err_buf: List[str] = []
                    writer_stderrs.append(err_buf)
                    _drain_stderr(wp, err_buf)

                frame_bytes = width * height * 3
                decode_q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=4)
                encode_q: "queue.Queue[Optional[Tuple[bytes, ...]]]" = queue.Queue(maxsize=4)
                writer_error: List[str] = []

                def _put_with_cancel(q: queue.Queue, item) -> bool:
                    while not self._cancelled and not writer_error:
                        try:
                            q.put(item, timeout=0.1)
                            return True
                        except queue.Full:
                            continue
                    return False

                # 线程 1：异步解码读帧线程
                def _reader_thread() -> None:
                    assert reader_proc is not None and reader_proc.stdout is not None
                    try:
                        while not self._cancelled and not writer_error:
                            try:
                                raw = _read_exact(reader_proc.stdout, frame_bytes)
                            except (OSError, ValueError):
                                break
                            if not raw or self._cancelled:
                                break
                            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                            if width != enc_w or height != enc_h:
                                frame = frame[:enc_h, :enc_w]
                            if not _put_with_cancel(decode_q, frame):
                                break
                    finally:
                        try:
                            decode_q.put(None, timeout=0.5)
                        except queue.Full:
                            pass

                # 线程 3：异步编码写入线程
                def _writer_thread() -> None:
                    try:
                        while True:
                            try:
                                payload = encode_q.get(timeout=0.1)
                            except queue.Empty:
                                if self._cancelled:
                                    break
                                continue
                            if payload is None:
                                break
                            if self._cancelled:
                                break
                            try:
                                for idx_p, data in enumerate(payload):
                                    stdin = writer_procs[idx_p].stdin
                                    assert stdin is not None
                                    stdin.write(data)
                            except (BrokenPipeError, OSError, ValueError) as exc:
                                if not self._cancelled:
                                    writer_error.append(str(exc))
                                break
                    except Exception as exc:
                        if not self._cancelled:
                            writer_error.append(str(exc))

                t_reader = threading.Thread(target=_reader_thread, daemon=True)
                t_writer = threading.Thread(target=_writer_thread, daemon=True)
                t_reader.start()
                t_writer.start()

                frame_idx = 0
                t_start = time.monotonic()

                # 主工作线程（线程 2）：专注 GPU 深度估计 + 时序稳定 + GPU 立体合成
                try:
                    while not self._cancelled and not writer_error:
                        try:
                            frame = decode_q.get(timeout=0.1)
                        except queue.Empty:
                            continue
                        if frame is None:
                            break

                        depth_raw = estimator.infer_frame(frame)
                        if self._cancelled or writer_error:
                            break

                        depth_norm = stabilizer.stabilize(depth_raw, frame_bgr=frame)
                        left_img, right_img = stereo.synthesize(frame, depth_norm)
                        if self._cancelled or writer_error:
                            break

                        if self.cfg.auto_merge:
                            if is_half_sbs:
                                left_out = cv2.resize(left_img, (eye_out_w, enc_h), interpolation=cv2.INTER_AREA)
                                right_out = cv2.resize(right_img, (eye_out_w, enc_h), interpolation=cv2.INTER_AREA)
                            else:
                                left_out, right_out = left_img, right_img
                            if black_sep is not None:
                                sbs = np.concatenate((left_out, black_sep, right_out), axis=1)
                            else:
                                sbs = np.hstack((left_out, right_out))
                            if not _put_with_cancel(encode_q, (sbs.tobytes(),)):
                                break
                        else:
                            if not _put_with_cancel(encode_q, (left_img.tobytes(), right_img.tobytes())):
                                break

                        frame_idx += 1
                        if use_depth_cuda and frame_idx % 100 == 0:
                            torch.cuda.empty_cache()

                        if est_total > 0:
                            pct = min(99, int(frame_idx / est_total * 100))
                            emit_stage(2, "流式 AI 深度估计与 3D 编码", pct)

                        if frame_idx % 20 == 0 or frame_idx == est_total:
                            elapsed = max(0.001, time.monotonic() - t_start)
                            cur_fps = frame_idx / elapsed
                            eta_str = ""
                            if est_total > frame_idx and cur_fps > 0:
                                eta_s = int((est_total - frame_idx) / cur_fps)
                                eta_str = f" · 预计剩余 {eta_s // 60}m{eta_s % 60:02d}s"
                            self.log_message.emit(
                                f"流式处理进度: {frame_idx}/{est_total or '?'} 帧 ({cur_fps:.1f} fps{eta_str})"
                            )
                finally:
                    try:
                        encode_q.put(None, timeout=0.5)
                    except queue.Full:
                        pass
                    t_reader.join(timeout=2.0)
                    t_writer.join(timeout=5.0)

                if self._cancelled:
                    if reader_proc is not None:
                        terminate_process(reader_proc)
                        reader_proc = None
                    for wp in writer_procs:
                        terminate_process(wp)
                    writer_procs.clear()
                    self._active_procs.clear()
                    self._cleanup_outputs(target_outputs)
                    self.log_message.emit("用户已取消流式 3D 转换，已清理未完成输出文件")
                    self.finished_signal.emit(False, "任务已取消", {})
                    return

                has_fallback = attempt_idx + 1 < len(hw_attempts)

                if writer_error:
                    err_detail = " | ".join("; ".join(b[-3:]) for b in writer_stderrs if b)
                    self.log_message.emit(
                        f"编码管道意外中断 ({active_ffmpeg_hw}): {err_detail or writer_error[0] or '请检查 FFmpeg 编码器配置'}"
                    )
                    if reader_proc is not None:
                        terminate_process(reader_proc)
                        reader_proc = None
                    for wp in writer_procs:
                        terminate_process(wp)
                    writer_procs.clear()
                    self._active_procs.clear()
                    self._cleanup_outputs(target_outputs)
                    if has_fallback:
                        continue
                    self.finished_signal.emit(False, "视频编码管道中断，请查看运行日志", {})
                    return

                # 阶段 3/3：封装输出视频与校验退出码
                emit_stage(3, "封装视频与释放显存", 30)
                self._close_proc(reader_proc, is_writer=False)
                reader_proc = None

                writer_failed = False
                for idx_w, wp in enumerate(writer_procs):
                    rc = self._close_proc(wp, is_writer=True)
                    if rc != 0:
                        writer_failed = True
                        err_msg = "; ".join(writer_stderrs[idx_w][-3:]) if idx_w < len(writer_stderrs) else ""
                        self.log_message.emit(f"FFmpeg 编码退出码异常 ({active_ffmpeg_hw}, rc={rc}): {err_msg}")
                writer_procs.clear()
                self._active_procs.clear()

                if frame_idx == 0 or writer_failed:
                    self._cleanup_outputs(target_outputs)
                    if has_fallback:
                        continue
                    self.finished_signal.emit(False, "流式 3D 转换失败，请查看运行日志", {})
                    return
                break

            outputs = (
                {"merged_video": merged_video}
                if self.cfg.auto_merge
                else {"left_video": left_video, "right_video": right_video}
            )
            emit_stage(3, "封装视频与释放显存", 100)
            self.overall_progress.emit(100)
            total_s = time.monotonic() - t_start
            cut_note = f" · 自动切镜重置 {stabilizer.scene_cuts} 次" if stabilizer.scene_cuts > 0 else ""
            self.log_message.emit(
                f"流式 3D 转换完成：共处理 {frame_idx} 帧，耗时 {total_s:.1f}s（零临时文件，已保留原音轨{cut_note}）"
            )
            self.finished_signal.emit(True, "深度图版裸眼 3D 转换全部完成", outputs)
        except Exception as exc:
            self.log_message.emit(f"深度图流水线发生异常: {exc}")
            self.finished_signal.emit(False, f"处理异常: {exc}", {})
        finally:
            if reader_proc is not None:
                terminate_process(reader_proc)
            for wp in writer_procs:
                terminate_process(wp)
            self._active_procs.clear()
            if stereo is not None:
                stereo.release()
                del stereo
            if estimator is not None:
                estimator.release(log=self.log_message.emit)
                del estimator
