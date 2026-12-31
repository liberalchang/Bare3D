"""整体功能自检入口（不执行耗时的视频级合成），用于源码版与安装版回归验证。

用法：Bare3D.exe --self-test <report.json>  或  python run.py --self-test <report.json>
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime


def _run_check(checks: list, name: str, fn) -> bool:
    t0 = time.monotonic()
    try:
        detail = fn()
        checks.append(
            {
                "name": name,
                "ok": True,
                "duration_sec": round(time.monotonic() - t0, 3),
                "detail": detail,
            }
        )
        return True
    except Exception as exc:
        checks.append(
            {
                "name": name,
                "ok": False,
                "duration_sec": round(time.monotonic() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(),
            }
        )
        return False


def _first_model_path(models_dir: str, model_name: str, extra_dirs: list) -> str:
    from bare3d.core.depth_worker import resolve_model_file

    path = resolve_model_file(models_dir, model_name, extra_dirs=extra_dirs)
    if not path:
        raise RuntimeError(f"模型权重不存在: {model_name}")
    return path


def run_self_test(out_path: str = "") -> int:
    import bare3d

    out_path = out_path or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"),
        "Bare3D",
        "self_test_report.json",
    )
    report = {
        "app": getattr(bare3d, "__app_name__", "Bare3D"),
        "version": getattr(bare3d, "__version__", ""),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "executable": sys.executable,
        "platform": sys.platform,
        "checks": [],
    }
    checks = report["checks"]

    def _check_environment():
        from bare3d.config import get_model_search_dirs
        from bare3d.core.ai_env_manager import detect_build_mode

        return {
            "build_mode": detect_build_mode(),
            "python": sys.version.split()[0],
            "search_dirs": get_model_search_dirs(),
        }

    def _check_ai_runtime():
        from bare3d.core.ai_env_manager import check_ai_runtime_status

        status = check_ai_runtime_status()
        if not status.is_ready:
            raise RuntimeError(
                f"AI 运行时未就绪: {status.error_kind} | "
                f"{status.diagnostic_hint or status.missing_packages or status.broken_packages}"
            )
        return {"target_dir": status.target_dir, "torch_cuda": status.cuda_available}

    def _check_ai_installer():
        from bare3d.core import ai_env_manager as mgr

        kind, base_cmd, reason, verify_cmd = mgr.find_installer_command_with_reason()
        if not base_cmd or not verify_cmd:
            raise RuntimeError(reason or "未找到可用安装解释器")
        verify_py = verify_cmd[0]
        if not os.path.isfile(verify_py):
            raise RuntimeError(f"验证解释器不存在: {verify_py}")
        if mgr._is_packaged():
            bundled = os.path.join(mgr.get_app_root_dir(), "python", "python.exe")
            if os.path.isfile(bundled):
                if os.path.normcase(os.path.abspath(verify_py)) != os.path.normcase(os.path.abspath(bundled)):
                    raise RuntimeError(f"打包版未优先使用内置 Python: {verify_py} != {bundled}")
        return {"tool": kind, "verify_python": verify_py, "base_cmd": base_cmd[:4]}

    def _check_models_scan():
        from bare3d.config import ConfigManager, get_model_search_dirs
        from bare3d.core.depth_worker import scan_local_models
        from bare3d.core.stereo_worker import scan_stereo_models

        cfg = ConfigManager().config
        search_dirs = get_model_search_dirs(cfg.models_dir)
        primary = search_dirs[0] if search_dirs else cfg.models_dir
        models = scan_local_models(primary, extra_dirs=search_dirs[1:])
        stereo = scan_stereo_models(primary, extra_dirs=search_dirs[1:])
        if not models:
            raise RuntimeError(f"未发现任何深度模型，搜索目录: {search_dirs}")
        return {"depth_models": models, "stereo_models": [os.path.basename(p) for p in stereo]}

    def _check_models_catalog():
        from bare3d.ui.widgets.model_download_dialog import DEPTH_MODEL_CATALOG, STEREO_MODEL_CATALOG

        if len(DEPTH_MODEL_CATALOG) != 9:
            raise RuntimeError(f"深度模型清单数量异常: {len(DEPTH_MODEL_CATALOG)}")
        if len(STEREO_MODEL_CATALOG) != 3:
            raise RuntimeError(f"立体模型清单数量异常: {len(STEREO_MODEL_CATALOG)}")
        for item in [*DEPTH_MODEL_CATALOG, *STEREO_MODEL_CATALOG]:
            if item.get("source_type") == "direct_url" and not item.get("url", "").startswith("https://"):
                raise RuntimeError(f"直链无效: {item}")
        return {"depth": len(DEPTH_MODEL_CATALOG), "stereo": len(STEREO_MODEL_CATALOG)}

    def _ctx():
        from bare3d.config import ConfigManager, get_model_search_dirs

        cfg = ConfigManager().config
        search_dirs = get_model_search_dirs(cfg.models_dir)
        primary = search_dirs[0] if search_dirs else cfg.models_dir
        return cfg, primary, search_dirs[1:]

    def _check_model_load_vda():
        from bare3d.core.depth_worker import DepthEstimator

        cfg, primary, extra = _ctx()
        path = _first_model_path(primary, "video_depth_anything_vits", extra)
        logs: list = []
        est = DepthEstimator(primary, "video_depth_anything_vits", cfg.depth_hw_accel, extra_models_dirs=extra)
        ok = est.load_model(logs.append)
        if not ok:
            raise RuntimeError(" | ".join(logs[-4:]))
        return {"path": os.path.basename(path), "logs": logs[-2:]}

    def _check_model_load_da_v2():
        from bare3d.core.depth_worker import DepthEstimator

        cfg, primary, extra = _ctx()
        _first_model_path(primary, "depth_anything_v2_vits", extra)
        logs: list = []
        est = DepthEstimator(primary, "depth_anything_v2_vits", cfg.depth_hw_accel, extra_models_dirs=extra)
        if not est.load_model(logs.append):
            raise RuntimeError(" | ".join(logs[-4:]))
        return {"logs": logs[-2:]}

    def _check_model_load_midas():
        from bare3d.core.depth_worker import DepthEstimator

        cfg, primary, extra = _ctx()
        _first_model_path(primary, "dpt_swin2_large_384", extra)
        logs: list = []
        est = DepthEstimator(primary, "dpt_swin2_large_384", cfg.depth_hw_accel, extra_models_dirs=extra)
        if not est.load_model(logs.append):
            raise RuntimeError(" | ".join(logs[-4:]))
        return {"logs": logs[-2:]}

    def _check_preview_chain():
        import numpy as np

        from bare3d.core.depth_worker import DepthEstimator
        from bare3d.core.stereo_worker import STEREO_ENGINE_GPU_GRID, StereoViewGenerator

        cfg, primary, extra = _ctx()
        _first_model_path(primary, "video_depth_anything_vits", extra)
        logs: list = []
        est = DepthEstimator(primary, "video_depth_anything_vits", cfg.depth_hw_accel, extra_models_dirs=extra)
        if not est.load_model(logs.append):
            raise RuntimeError(" | ".join(logs[-4:]))
        frame = np.random.randint(0, 255, (96, 128, 3), dtype=np.uint8)
        depth = est.infer_frame(frame)
        if depth.ndim != 2 or depth.shape[0] <= 0 or depth.shape[1] <= 0:
            raise RuntimeError(f"深度推理输出异常: shape={getattr(depth, 'shape', None)}")
        if not np.isfinite(depth).all():
            raise RuntimeError("深度推理输出包含 NaN/Inf")
        dmin, dmax = float(depth.min()), float(depth.max())
        norm = (depth - dmin) / (dmax - dmin) if dmax > dmin else np.zeros_like(depth)
        gen = StereoViewGenerator(
            shift_strength=0.035,
            hardware_accel=cfg.stereo_hw_accel,
            use_parallel=False,
            convergence=0.5,
            stereo_engine=STEREO_ENGINE_GPU_GRID,
            models_dir=primary,
            extra_models_dirs=extra,
        )
        gen.prepare()
        left, right = gen.synthesize(frame, norm.astype(np.float32))
        gen.release()
        if left.shape != frame.shape or right.shape != frame.shape:
            raise RuntimeError(f"立体输出尺寸异常: {left.shape} / {right.shape}")
        if left.dtype != np.uint8 or right.dtype != np.uint8:
            raise RuntimeError("立体输出类型异常")
        return {"depth_shape": list(depth.shape), "stereo_shape": list(left.shape)}

    def _check_stereo_engines():
        import numpy as np

        from bare3d.core.stereo_worker import (
            STEREO_ENGINE_GPU_GRID,
            STEREO_ENGINE_NEURAL_MLBW,
            STEREO_ENGINE_OPENCV_CPU,
            StereoViewGenerator,
            scan_stereo_models,
        )

        cfg, primary, extra = _ctx()
        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        depth = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
        result = {}
        for name, engine in (
            ("gpu_grid", STEREO_ENGINE_GPU_GRID),
            ("opencv_cpu", STEREO_ENGINE_OPENCV_CPU),
        ):
            gen = StereoViewGenerator(
                shift_strength=0.035,
                hardware_accel=cfg.stereo_hw_accel,
                use_parallel=False,
                convergence=0.5,
                stereo_engine=engine,
                models_dir=primary,
                extra_models_dirs=extra,
            )
            gen.prepare()
            left, right = gen.synthesize(frame, depth)
            gen.release()
            if left.shape != frame.shape or right.shape != frame.shape:
                raise RuntimeError(f"{name} 输出尺寸异常")
            result[name] = "ok"
        stereo_models = scan_stereo_models(primary, extra_dirs=extra)
        if stereo_models:
            gen = StereoViewGenerator(
                shift_strength=0.035,
                hardware_accel=cfg.stereo_hw_accel,
                use_parallel=False,
                convergence=0.5,
                stereo_engine=STEREO_ENGINE_NEURAL_MLBW,
                models_dir=primary,
                extra_models_dirs=extra,
            )
            logs: list = []
            gen.prepare(log=logs.append)
            if gen._neural_model is None:
                raise RuntimeError(f"神经立体模型加载失败: {' | '.join(logs[-3:])}")
            left, right = gen.synthesize(frame, depth)
            gen.release()
            if left.shape != frame.shape or right.shape != frame.shape:
                raise RuntimeError("neural_mlbw 输出尺寸异常")
            result["neural_mlbw"] = os.path.basename(stereo_models[0])
        else:
            result["neural_mlbw"] = "skipped: 无立体模型权重"
        return result

    def _check_ffmpeg():
        from bare3d.config import ConfigManager
        from bare3d.core.ffmpeg_service import FFmpegService

        cfg = ConfigManager().config
        if not cfg.ffmpeg_path or not os.path.isfile(cfg.ffmpeg_path):
            raise RuntimeError(f"FFmpeg 不存在: {cfg.ffmpeg_path}")
        svc = FFmpegService(cfg.ffmpeg_path, cfg.ffprobe_path)
        return {"ffmpeg": cfg.ffmpeg_path, "ffprobe": cfg.ffprobe_path or "", "service": svc is not None}

    def _check_ui_smoke():
        from PySide6.QtWidgets import QApplication

        from bare3d.config import ConfigManager
        from bare3d.ui.views.depth_view import DepthView
        from bare3d.ui.widgets.model_download_dialog import MODEL_CATALOG, ModelDownloadDialog

        app = QApplication.instance() or QApplication([])
        cfg = ConfigManager()
        view = DepthView(cfg)
        try:
            combo_count = view.model_combo.count()
            view.close()
        finally:
            app.processEvents()
        dlg = ModelDownloadDialog(cfg.config.models_dir, parent=None)
        try:
            dlg_count = dlg.model_combo.count()
            dlg.close()
        finally:
            app.processEvents()
        if dlg_count != len(MODEL_CATALOG):
            raise RuntimeError(f"模型下载弹窗条目数异常: {dlg_count} != {len(MODEL_CATALOG)}")
        return {"depth_view_model_combo": combo_count, "download_dialog_items": dlg_count}

    _run_check(checks, "environment", _check_environment)
    _run_check(checks, "ai_runtime_ready", _check_ai_runtime)
    _run_check(checks, "ai_installer_available", _check_ai_installer)
    _run_check(checks, "models_scan", _check_models_scan)
    _run_check(checks, "models_catalog", _check_models_catalog)
    _run_check(checks, "model_load_vda", _check_model_load_vda)
    _run_check(checks, "model_load_da_v2", _check_model_load_da_v2)
    _run_check(checks, "model_load_midas", _check_model_load_midas)
    _run_check(checks, "preview_single_frame_chain", _check_preview_chain)
    _run_check(checks, "stereo_engines", _check_stereo_engines)
    _run_check(checks, "ffmpeg", _check_ffmpeg)
    _run_check(checks, "ui_smoke", _check_ui_smoke)

    failed = [c for c in checks if not c["ok"]]
    report["passed"] = not failed
    report["total"] = len(checks)
    report["failed"] = len(failed)
    report["finished_at"] = datetime.now().isoformat(timespec="seconds")
    try:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    except OSError:
        pass
    return 0 if not failed else 1
