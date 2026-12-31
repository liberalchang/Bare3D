"""Bare3D 核心算法与管线回归测试。"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from bare3d.core.crop_calculator import CropMethod, VideoInfo, calculate_crop_params, closest_ratio_label
from bare3d.core.depth_worker import (
    FAMILY_DEPTH_ANYTHING_V2,
    FAMILY_MIDAS,
    FAMILY_VIDEO_DEPTH_ANYTHING,
    detect_model_family,
)
from bare3d.core.ffmpeg_service import select_video_encoder
from bare3d.core.hardware import HardwareReport, compute_optimal_profile
from bare3d.core.stereo_worker import STEREO_ENGINE_GPU_GRID, StereoViewGenerator
from bare3d.core.temporal_depth import TemporalDepthStabilizer


class TestBare3DCore(unittest.TestCase):
    def test_crop_calculator_even_dimensions(self) -> None:
        info = VideoInfo(width=1920, height=1080)
        params, err = calculate_crop_params(info, CropMethod.LEFT_RIGHT, (1, 1))
        self.assertIsNone(err)
        self.assertIsNotNone(params)
        self.assertEqual(params.width % 2, 0)
        self.assertEqual(params.height % 2, 0)
        self.assertEqual(params.width, 1080)
        self.assertEqual(closest_ratio_label(16 / 9), "16:9")

    def test_detect_model_family(self) -> None:
        self.assertEqual(detect_model_family("video_depth_anything_vits"), FAMILY_VIDEO_DEPTH_ANYTHING)
        self.assertEqual(detect_model_family("depth_anything_v2_vits"), FAMILY_DEPTH_ANYTHING_V2)
        self.assertEqual(detect_model_family("dpt_swin2_large_384"), FAMILY_MIDAS)

    def test_select_video_encoder_4k_hevc_switch(self) -> None:
        enc_hd = select_video_encoder("cuda", width=3840, height=1080)
        self.assertIn("h264_nvenc", enc_hd)
        enc_8k_sbs = select_video_encoder("cuda", width=7680, height=2160)
        self.assertIn("hevc_nvenc", enc_8k_sbs)

    def test_hardware_optimal_uses_torch_cuda_for_stereo(self) -> None:
        report = HardwareReport(
            ffmpeg_valid=True,
            ffmpeg_encoders=["cpu", "nvidia"],
            ffmpeg_hwaccels=["cpu", "cuda"],
            host_gpus=["NVIDIA GeForce RTX 3060 Laptop GPU"],
            torch_installed=True,
            torch_cuda_available=True,
            opencv_cuda_available=False,
        )
        opt = compute_optimal_profile(report)
        self.assertEqual(opt.depth_hw_accel, "cuda")
        self.assertEqual(opt.stereo_hw_accel, "cuda")
        self.assertEqual(opt.parallax_hw_accel, "nvidia")

    def test_temporal_depth_stabilizer_scene_cut_and_ema(self) -> None:
        stab = TemporalDepthStabilizer(ema_normalize=True, temporal_smooth=0.4)
        f_dark = np.full((180, 320, 3), 30, dtype=np.uint8)
        f_bright = np.full((180, 320, 3), 220, dtype=np.uint8)
        d = np.linspace(0.0, 100.0, 180 * 320, dtype=np.float32).reshape(180, 320)

        out1 = stab.stabilize(d, f_dark)
        out2 = stab.stabilize(d, f_dark)
        out3 = stab.stabilize(d, f_bright)

        self.assertEqual(out1.shape, (180, 320))
        self.assertEqual(out2.dtype, np.float32)
        self.assertGreaterEqual(float(out3.min()), 0.0)
        self.assertLessEqual(float(out3.max()), 1.0)
        self.assertEqual(stab.scene_cuts, 1)

    def test_stereo_view_generator_gpu_grid(self) -> None:
        gen = StereoViewGenerator(
            shift_strength=0.05,
            hardware_accel="cuda",
            convergence=0.5,
            edge_dilation=2,
            occlusion_heal=True,
            stereo_engine=STEREO_ENGINE_GPU_GRID,
        )
        gen.prepare()
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        depth = np.linspace(0.0, 1.0, 240 * 320, dtype=np.float32).reshape(240, 320)
        left, right = gen.synthesize(frame, depth)
        gen.release()
        self.assertEqual(left.shape, frame.shape)
        self.assertEqual(right.shape, frame.shape)
        self.assertEqual(left.dtype, np.uint8)

    def test_parse_ffmpeg_time_seconds(self) -> None:
        from bare3d.core.parallax_worker import parse_ffmpeg_time_seconds

        self.assertAlmostEqual(
            parse_ffmpeg_time_seconds("frame= 120 fps= 60 q=23.0 size= 1024kB time=00:01:23.45 bitrate= 100kbits/s"),
            83.45,
            places=2,
        )
        self.assertIsNone(parse_ffmpeg_time_seconds("Stream #0:0: Video: h264"))

    def test_probe_video_display_matrix_rotation(self) -> None:
        import json
        from unittest.mock import MagicMock, patch

        from bare3d.core.ffmpeg_service import FFmpegService

        fake_payload = {
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "r_frame_rate": "60/1",
                    "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}],
                }
            ],
            "format": {"duration": "12.5"},
        }
        fake_res = MagicMock(returncode=0, stdout=json.dumps(fake_payload))
        with patch("bare3d.core.ffmpeg_service.subprocess.run", return_value=fake_res):
            svc = FFmpegService("ffmpeg")
            svc.ffprobe_path = __file__
            info = svc.probe_video("dummy_vertical.mp4")

        self.assertIsNotNone(info)
        self.assertEqual(info.width, 1080)
        self.assertEqual(info.height, 1920)
        self.assertAlmostEqual(info.fps, 60.0, places=2)
        self.assertAlmostEqual(info.duration, 12.5, places=2)

    def test_depth_pipeline_hw_fallback_and_cancel_cleanup(self) -> None:
        import io
        import tempfile
        from unittest.mock import MagicMock, patch

        from bare3d.core.depth_pipeline import DepthPipelineConfig, DepthPipelineWorker

        frame_raw = np.zeros((16, 16, 3), dtype=np.uint8).tobytes()

        class FakeReader:
            def __init__(self, n_frames: int = 2) -> None:
                self.stdout = io.BytesIO(frame_raw * n_frames)
                self.stderr = io.BytesIO(b"")

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        class BrokenWriter:
            def __init__(self) -> None:
                self.stdin = MagicMock()
                self.stdin.write.side_effect = BrokenPipeError("nvenc init failed")
                self.stderr = io.BytesIO(b"Cannot load nvenc\n")

            def poll(self):
                return 1

            def wait(self, timeout=None):
                return 1

        class OkWriter:
            def __init__(self, out_path: str) -> None:
                self.out_path = out_path
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO(b"")
                with open(out_path, "wb") as f:
                    f.write(b"fake_mp4")

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        # 1) 验证硬件编码失败时自动回退 CPU 且无需重新加载深度模型
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_in = os.path.join(tmpdir, "sample.mp4")
            with open(dummy_in, "wb") as f:
                f.write(b"in")

            cfg = DepthPipelineConfig(
                ffmpeg_path="ffmpeg",
                input_video=dummy_in,
                fps=30,
                models_dir=tmpdir,
                model_type="depth_anything_v2_vits",
                shift_strength=0.04,
                ffmpeg_accel="cuda",
                depth_accel="cpu",
                stereo_accel="cpu",
                output_dir=tmpdir,
            )
            worker = DepthPipelineWorker(cfg)
            results = []
            worker.finished_signal.connect(lambda ok, msg, outs: results.append((ok, msg, outs)))

            writer_hw_calls = []

            def fake_open_writer(output_video, width, height, fps, audio_source="", hw_accel="cpu", log=None):
                writer_hw_calls.append(hw_accel)
                if hw_accel != "cpu":
                    with open(output_video, "wb") as f:
                        f.write(b"partial")
                    return BrokenWriter()
                return OkWriter(output_video)

            fake_est = MagicMock()
            fake_est.device = None
            fake_est.load_model.return_value = True
            fake_est.infer_frame.return_value = np.ones((16, 16), dtype=np.float32)

            fake_stereo = MagicMock()
            fake_stereo.synthesize.side_effect = lambda fr, dp: (fr, fr)

            with (
                patch.object(worker._ffmpeg, "probe_video", return_value=VideoInfo(width=16, height=16, fps=30.0, duration=0.1)),
                patch.object(worker._ffmpeg, "open_frame_reader", side_effect=lambda **kw: FakeReader(2)),
                patch.object(worker._ffmpeg, "open_frame_writer", side_effect=fake_open_writer),
                patch("bare3d.core.depth_pipeline.DepthEstimator", return_value=fake_est),
                patch("bare3d.core.depth_pipeline.StereoViewGenerator", return_value=fake_stereo),
            ):
                worker.run()

            self.assertEqual(writer_hw_calls, ["cuda", "cpu"])
            self.assertEqual(fake_est.load_model.call_count, 1)
            self.assertEqual(len(results), 1)
            self.assertTrue(results[0][0])
            self.assertTrue(os.path.exists(results[0][2]["merged_video"]))

        # 2) 验证取消时清理未完成输出文件
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_in = os.path.join(tmpdir, "cancel_me.mp4")
            with open(dummy_in, "wb") as f:
                f.write(b"in")
            expected_out = os.path.join(tmpdir, "cancel_me_3D_depth.mp4")

            cfg2 = DepthPipelineConfig(
                ffmpeg_path="ffmpeg",
                input_video=dummy_in,
                fps=30,
                models_dir=tmpdir,
                model_type="depth_anything_v2_vits",
                shift_strength=0.04,
                ffmpeg_accel="cpu",
                depth_accel="cpu",
                stereo_accel="cpu",
                output_dir=tmpdir,
            )
            worker2 = DepthPipelineWorker(cfg2)
            cancel_results = []
            worker2.finished_signal.connect(lambda ok, msg, outs: cancel_results.append((ok, msg, outs)))

            fake_est2 = MagicMock()
            fake_est2.device = None
            fake_est2.load_model.return_value = True

            def _cancel_on_infer(frame):
                worker2.stop()
                return np.ones((16, 16), dtype=np.float32)

            fake_est2.infer_frame.side_effect = _cancel_on_infer

            fake_stereo2 = MagicMock()
            fake_stereo2.synthesize.side_effect = lambda fr, dp: (fr, fr)

            with (
                patch.object(worker2._ffmpeg, "probe_video", return_value=VideoInfo(width=16, height=16, fps=30.0, duration=1.0)),
                patch.object(worker2._ffmpeg, "open_frame_reader", side_effect=lambda **kw: FakeReader(5)),
                patch.object(worker2._ffmpeg, "open_frame_writer", side_effect=lambda output_video, **kw: OkWriter(output_video)),
                patch("bare3d.core.depth_pipeline.DepthEstimator", return_value=fake_est2),
                patch("bare3d.core.depth_pipeline.StereoViewGenerator", return_value=fake_stereo2),
            ):
                worker2.run()

            self.assertEqual(len(cancel_results), 1)
            self.assertFalse(cancel_results[0][0])
            self.assertIn("取消", cancel_results[0][1])
            self.assertFalse(os.path.exists(expected_out))

    def test_recommend_cuda_tag_and_runtime_status(self) -> None:
        from bare3d.core.ai_env_manager import check_ai_runtime_status, recommend_cuda_tag

        self.assertEqual(recommend_cuda_tag("621.47"), "cu126")
        self.assertEqual(recommend_cuda_tag("560.94"), "cu126")
        self.assertEqual(recommend_cuda_tag("552.12"), "cu124")
        self.assertEqual(recommend_cuda_tag("535.10"), "cu121")
        self.assertEqual(recommend_cuda_tag("522.25"), "cu118")
        self.assertEqual(recommend_cuda_tag("472.12"), "cpu")
        self.assertEqual(recommend_cuda_tag(""), "cpu")

        status = check_ai_runtime_status()
        self.assertTrue(status.is_ready)
        self.assertTrue(status.torch_installed)

    def test_neural_stereo_torchscript_end_to_end(self) -> None:
        import tempfile

        import torch

        from bare3d.core.stereo_worker import STEREO_ENGINE_NEURAL_MLBW

        class DummyNeuralStereo(torch.nn.Module):
            def forward(self, rgb: torch.Tensor, depth: torch.Tensor, div: torch.Tensor, conv: torch.Tensor):
                return rgb, rgb

        with tempfile.TemporaryDirectory() as tmpdir:
            stereo_dir = os.path.join(tmpdir, "stereo")
            os.makedirs(stereo_dir, exist_ok=True)
            pt_path = os.path.join(stereo_dir, "dummy_mlbw.pt")
            scripted = torch.jit.script(DummyNeuralStereo())
            scripted.save(pt_path)

            gen = StereoViewGenerator(
                shift_strength=0.04,
                hardware_accel="cuda",
                convergence=0.5,
                stereo_engine=STEREO_ENGINE_NEURAL_MLBW,
                models_dir=tmpdir,
            )
            gen.prepare()
            self.assertIsNotNone(gen._neural_model)
            frame = np.random.randint(0, 255, (64, 96, 3), dtype=np.uint8)
            depth = np.linspace(0.0, 1.0, 64 * 96, dtype=np.float32).reshape(64, 96)
            left, right = gen.synthesize(frame, depth)
            gen.release()
            self.assertEqual(left.shape, frame.shape)
            self.assertEqual(right.shape, frame.shape)
            self.assertEqual(left.dtype, np.uint8)

    def test_packaged_depth_worker_uses_executable_dir_as_project_root(self) -> None:
        from pathlib import Path
        from unittest.mock import patch

        import tempfile

        from bare3d.core import depth_worker

        fake_exe = os.path.join(tempfile.gettempdir(), "Bare3D_Test_Root", "Bare3D.exe")
        had_path = list(sys.path)
        try:
            with (
                patch.object(depth_worker, "_is_packaged", return_value=True),
                patch.object(depth_worker.sys, "executable", fake_exe),
            ):
                est = depth_worker.DepthEstimator("models", "video_depth_anything_vits")
                root = est._ensure_project_on_path()
            self.assertEqual(root, Path(fake_exe).resolve().parent)
            self.assertEqual(sys.path[0], str(root))
        finally:
            sys.path[:] = had_path

    def test_iw3_mlbw_neural_stereo_end_to_end(self) -> None:
        import tempfile

        import torch

        from bare3d.core.mlbw_model import MLBW
        from bare3d.core.stereo_worker import STEREO_ENGINE_NEURAL_MLBW

        real_weight = os.path.join(PROJECT_ROOT, "models", "stereo", "iw3_mlbw_l2_d1_20250627.pth")
        with tempfile.TemporaryDirectory() as tmpdir:
            stereo_dir = os.path.join(tmpdir, "stereo")
            os.makedirs(stereo_dir, exist_ok=True)
            target = os.path.join(stereo_dir, "iw3_mlbw_l2_d1_20250627.pth")
            if os.path.isfile(real_weight):
                with open(real_weight, "rb") as src, open(target, "wb") as dst:
                    dst.write(src.read())
            else:
                model = MLBW(num_layers=2, base_dim=32, small=False)
                torch.save(
                    {
                        "name": "sbs.mlbw",
                        "kwargs": {"num_layers": 2, "base_dim": 32, "small": False},
                        "state_dict": model.state_dict(),
                    },
                    target,
                )

            gen = StereoViewGenerator(
                shift_strength=0.04,
                hardware_accel="cuda",
                convergence=0.5,
                stereo_engine=STEREO_ENGINE_NEURAL_MLBW,
                models_dir=tmpdir,
            )
            logs = []
            gen.prepare(log=logs.append)
            self.assertEqual(type(gen._neural_model).__name__, "MLBWNeuralAdapter")
            self.assertTrue(any("iw3 MLBW" in line for line in logs))
            frame = np.random.randint(0, 255, (64, 96, 3), dtype=np.uint8)
            depth = np.linspace(0.0, 1.0, 64 * 96, dtype=np.float32).reshape(64, 96)
            left, right = gen.synthesize(frame, depth)
            gen.release()
            self.assertEqual(left.shape, frame.shape)
            self.assertEqual(right.shape, frame.shape)
            self.assertEqual(left.dtype, np.uint8)
            self.assertFalse(np.array_equal(left, right))

            # 多档位权重并存时按 divergence 自动选择 d2
            gen2 = StereoViewGenerator(
                shift_strength=0.05,
                hardware_accel="cpu",
                stereo_engine=STEREO_ENGINE_NEURAL_MLBW,
                models_dir=tmpdir,
            )
            extra = os.path.join(stereo_dir, "iw3_mlbw_l2_d2_20250627.pth")
            with open(extra, "wb") as f:
                f.write(b"placeholder")
            self.assertEqual(
                os.path.basename(gen2._select_stereo_model([target, extra])),
                "iw3_mlbw_l2_d2_20250627.pth",
            )

    def test_updater_version_and_asset_selection(self) -> None:
        from bare3d.core.updater import (
            apply_mirror_prefix,
            is_newer_version,
            parse_version,
            select_release_asset,
        )

        self.assertEqual(parse_version("v2.1.0"), (2, 1, 0))
        self.assertEqual(parse_version("2.0.10-beta.1"), (2, 0, 10))
        self.assertTrue(is_newer_version("2.0.1", "2.0.0"))
        self.assertTrue(is_newer_version("v2.1.0", "2.0.9"))
        self.assertFalse(is_newer_version("2.0.0", "2.0.0"))
        self.assertFalse(is_newer_version("1.9.9", "2.0.0"))

        assets = [
            {
                "name": "Bare3D-2.1.0-win64-full-setup.exe",
                "browser_download_url": "downloads/Bare3D-2.1.0-win64-full-setup.exe",
                "size": 3000000000,
            },
            {
                "name": "Bare3D-2.1.0-win64-lite-setup.exe",
                "browser_download_url": "downloads/Bare3D-2.1.0-win64-lite-setup.exe",
                "size": 100000000,
            },
        ]
        lite_asset = select_release_asset(assets, build_mode="lite")
        full_asset = select_release_asset(assets, build_mode="full")
        self.assertIsNotNone(lite_asset)
        self.assertIsNotNone(full_asset)
        self.assertIn("lite", lite_asset["name"].lower())
        self.assertIn("full", full_asset["name"].lower())

        raw_path = "downloads/Bare3D-2.1.0-win64-lite-setup.exe"
        self.assertEqual(apply_mirror_prefix(raw_path, ""), raw_path)
        self.assertEqual(
            apply_mirror_prefix(raw_path, "mirror-prefix"),
            f"mirror-prefix/{raw_path}",
        )
        self.assertEqual(
            apply_mirror_prefix(raw_path, "mirror-prefix/"),
            f"mirror-prefix/{raw_path}",
        )
        self.assertEqual(
            apply_mirror_prefix(raw_path, "proxy?target={url}"),
            f"proxy?target={raw_path}",
        )

        # 验证 HTTP 403 限流时的免限流网页资产 HTML 解析
        from bare3d.core.updater import _parse_expanded_assets_html

        sample_html = (
            '<a href="/liberalchang/Bare3D/releases/download/v2.1.0/Bare3D-2.1.0-lite-setup.exe">lite</a>'
            '<a href="/liberalchang/Bare3D/releases/download/v2.1.0/Bare3D-2.1.0-full-setup.exe">full</a>'
        )
        parsed = _parse_expanded_assets_html(sample_html)
        self.assertEqual(len(parsed), 2)
        chosen = select_release_asset(parsed, build_mode="lite")
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["name"], "Bare3D-2.1.0-lite-setup.exe")

    def test_describe_model_and_multi_dir_scanning(self) -> None:
        import tempfile

        from bare3d.core.depth_worker import describe_model, resolve_model_file, scan_local_models
        from bare3d.core.stereo_worker import scan_stereo_models

        self.assertIn("推荐主力", describe_model("video_depth_anything_vits"))
        self.assertIn("DA-V2", describe_model("depth_anything_v2_custom_vitb"))
        self.assertIn("MiDaS", describe_model("dpt_swin2_large_384"))
        self.assertIn("自定义", describe_model("my_custom_net"))

        with tempfile.TemporaryDirectory() as user_dir, tempfile.TemporaryDirectory() as bundled_dir:
            # 模拟用户目录有一个新模型 + 同名覆盖模型，预置目录有两个模型
            with open(os.path.join(user_dir, "video_depth_anything_vitb.pth"), "wb") as f:
                f.write(b"user-b")
            with open(os.path.join(user_dir, "video_depth_anything_vits.pth"), "wb") as f:
                f.write(b"user-s")
            with open(os.path.join(bundled_dir, "video_depth_anything_vits.pth"), "wb") as f:
                f.write(b"bundled-s")
            with open(os.path.join(bundled_dir, "dpt_swin2_large_384.pt"), "wb") as f:
                f.write(b"bundled-midas")

            found = scan_local_models(user_dir, extra_dirs=[bundled_dir])
            self.assertEqual(
                found,
                ["video_depth_anything_vitb", "video_depth_anything_vits", "dpt_swin2_large_384"],
            )
            # 同名模型优先解析到主目录（用户目录）
            resolved_s = resolve_model_file(user_dir, "video_depth_anything_vits", extra_dirs=[bundled_dir])
            self.assertEqual(resolved_s, os.path.join(user_dir, "video_depth_anything_vits.pth"))
            # 仅存在于预置目录的模型也能解析
            resolved_m = resolve_model_file(user_dir, "dpt_swin2_large_384", extra_dirs=[bundled_dir])
            self.assertEqual(resolved_m, os.path.join(bundled_dir, "dpt_swin2_large_384.pt"))

            # stereo 子目录同样跨目录合并去重
            os.makedirs(os.path.join(user_dir, "stereo"), exist_ok=True)
            os.makedirs(os.path.join(bundled_dir, "stereo"), exist_ok=True)
            with open(os.path.join(user_dir, "stereo", "demo.pt"), "wb") as f:
                f.write(b"u")
            with open(os.path.join(bundled_dir, "stereo", "demo.pt"), "wb") as f:
                f.write(b"b")
            with open(os.path.join(bundled_dir, "stereo", "extra.pt"), "wb") as f:
                f.write(b"e")
            stereo_found = scan_stereo_models(user_dir, extra_dirs=[bundled_dir])
            self.assertEqual(
                stereo_found,
                [
                    os.path.join(user_dir, "stereo", "demo.pt"),
                    os.path.join(bundled_dir, "stereo", "extra.pt"),
                ],
            )

    def test_model_download_catalog_and_dialog_logic(self) -> None:
        import tempfile
        from unittest.mock import patch

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QWidget

        from bare3d.ui.widgets.model_download_dialog import (
            DEPTH_MODEL_CATALOG,
            MODEL_CATALOG,
            STEREO_MODEL_CATALOG,
            ModelDownloadDialog,
            ModelDownloadWorker,
        )

        self.assertGreaterEqual(len(STEREO_MODEL_CATALOG), 3)
        self.assertEqual(len(MODEL_CATALOG), len(DEPTH_MODEL_CATALOG) + len(STEREO_MODEL_CATALOG))
        for item in STEREO_MODEL_CATALOG:
            self.assertEqual(item.get("subdir"), "stereo")
            self.assertTrue(item.get("url", "").startswith("https://github.com/"))
            self.assertTrue(item.get("filename", "").startswith("iw3_mlbw_l2_d"))
            w = ModelDownloadWorker(item, ".")
            self.assertEqual(w._build_candidate_urls(), [("GitHub Releases", item["url"])])

        self.assertGreaterEqual(len(DEPTH_MODEL_CATALOG), 6)
        for item in DEPTH_MODEL_CATALOG:
            self.assertTrue(item.get("filename", "").endswith((".pt", ".pth")))
            self.assertTrue(item.get("label"))
            self.assertTrue(item.get("desc"))
            if item.get("source_type") == "direct_url":
                self.assertTrue(item.get("url", "").startswith("https://"))
                w = ModelDownloadWorker(item, ".")
                self.assertEqual(w._build_candidate_urls(), [("GitHub Releases", item["url"])])
            else:
                self.assertTrue(item.get("repo_id"))
                w = ModelDownloadWorker(item, ".", endpoint="https://hf-mirror.example")
                cands = w._build_candidate_urls()
                self.assertEqual(len(cands), 2)
                self.assertTrue(cands[0][1].startswith("https://hf-mirror.example/"))
                self.assertTrue(cands[1][1].startswith("https://huggingface.co/"))

        _app = QApplication.instance() or QApplication([])
        host = QWidget()
        host.resize(800, 600)
        with tempfile.TemporaryDirectory() as user_dir, tempfile.TemporaryDirectory() as bundled_dir:
            # 模拟两个随包预置权重（不在可写 user_dir）
            with open(os.path.join(bundled_dir, "video_depth_anything_vits.pth"), "wb") as f:
                f.write(b"vda-s")
            with open(os.path.join(user_dir, "depth_anything_v2_vits.pth"), "wb") as f:
                f.write(b"da-s")

            # 模拟 bundled_dir 只读 -> 自动重定向到 user_dir
            def fake_writable(path: str) -> bool:
                return os.path.normcase(os.path.abspath(path)) != os.path.normcase(os.path.abspath(bundled_dir))

            with (
                patch("bare3d.config.app_config.is_directory_writable", side_effect=fake_writable),
                patch("bare3d.config.app_config.get_user_models_dir", return_value=user_dir),
            ):
                dlg = ModelDownloadDialog(bundled_dir, parent=host, search_dirs=[bundled_dir, user_dir])
                try:
                    self.assertEqual(dlg.models_dir, user_dir)
                    self.assertTrue(dlg._redirected_from_readonly)
                    # 默认应自动选中第一个未下载模型（index 1: video_depth_anything_vitb）
                    self.assertEqual(DEPTH_MODEL_CATALOG[dlg.model_combo.currentIndex()]["filename"], "video_depth_anything_vitb.pth")
                    self.assertEqual(dlg.download_btn.text(), "开始下载")
                    # 切到随包内置项
                    dlg.model_combo.setCurrentIndex(0)
                    self.assertEqual(dlg.download_btn.text(), "下载到用户目录")
                    # 切到已下载到用户目录的项
                    da_s_idx = next(i for i, x in enumerate(DEPTH_MODEL_CATALOG) if x["filename"] == "depth_anything_v2_vits.pth")
                    dlg.model_combo.setCurrentIndex(da_s_idx)
                    self.assertEqual(dlg.download_btn.text(), "重新下载")
                    # 切到 MiDaS 直链项，端点输入框应禁用
                    midas_idx = next(i for i, x in enumerate(DEPTH_MODEL_CATALOG) if x["source_type"] == "direct_url")
                    dlg.model_combo.setCurrentIndex(midas_idx)
                    self.assertFalse(dlg.endpoint_edit.isEnabled())
                finally:
                    dlg.close()

    def test_depth_view_model_and_stereo_hints(self) -> None:
        import tempfile

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from bare3d.config import ConfigManager
        from bare3d.ui.views.depth_view import DepthView

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "cfg.json")
            from pathlib import Path

            cm = ConfigManager(Path(cfg_path))
            cm.config.models_dir = tmpdir
            with open(os.path.join(tmpdir, "video_depth_anything_vits.pth"), "wb") as f:
                f.write(b"v")
            with open(os.path.join(tmpdir, "dpt_swin2_large_384.pt"), "wb") as f:
                f.write(b"m")

            view = DepthView(cm)
            try:
                # 本地 models 目录可能同时作为随包搜索路径提供更多模型，显式选中测试创建的 VDA-Small
                vda_small_idx = view._model_names.index("video_depth_anything_vits")
                view.model_combo.setCurrentIndex(vda_small_idx)
                self.assertIn("推荐主力", view.model_desc_label.text())
                # 切换到 MiDaS 模型时说明动态更新
                midas_idx = view._model_names.index("dpt_swin2_large_384")
                view.model_combo.setCurrentIndex(midas_idx)
                self.assertIn("MiDaS", view.model_desc_label.text())
                # 立体合成引擎说明随选项动态更新
                view.stereo_engine_combo.setCurrentIndex(0)
                self.assertIn("无需额外模型", view.stereo_engine_desc_label.text())
                view.stereo_engine_combo.setCurrentIndex(1)
                self.assertIn("iw3 MLBW", view.stereo_engine_desc_label.text())
                view.stereo_engine_combo.setCurrentIndex(2)
                self.assertIn("CPU", view.stereo_engine_desc_label.text())
            finally:
                view.close()

    def test_preview_dialog_async_close_and_fluentkit(self) -> None:
        from unittest.mock import MagicMock, patch

        import fluentkit

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtWidgets import QApplication, QWidget

        from bare3d.core.ffmpeg_service import FFmpegService
        from bare3d.ui.widgets.preview_dialog import StereoPreviewDialog

        self.assertTrue(hasattr(fluentkit, "FluentWindow"))
        app = QApplication.instance() or QApplication([])
        host = QWidget()
        host.resize(1000, 700)

        fake_frame = np.zeros((32, 32, 3), dtype=np.uint8)
        fake_est = MagicMock()
        fake_est.device = None
        fake_est.load_model.return_value = True
        fake_est.infer_frame.return_value = np.ones((32, 32), dtype=np.float32)

        fake_stereo = MagicMock()
        fake_stereo.synthesize.side_effect = lambda fr, dp: (fr, fr)

        with (
            patch.object(FFmpegService, "extract_single_frame", return_value=fake_frame),
            patch("bare3d.ui.widgets.preview_dialog.DepthEstimator", return_value=fake_est),
            patch("bare3d.ui.widgets.preview_dialog.StereoViewGenerator", return_value=fake_stereo),
        ):
            dlg = StereoPreviewDialog(
                preview_kwargs={
                    "ffmpeg_path": "ffmpeg",
                    "input_video": "dummy.mp4",
                    "models_dir": ".",
                    "model_type": "video_depth_anything_vits",
                    "depth_accel": "cpu",
                    "stereo_accel": "cpu",
                    "stereo_engine": "gpu_grid",
                    "shift_strength": 0.035,
                    "convergence": 0.5,
                    "edge_dilation": 2,
                    "occlusion_heal": True,
                },
                duration_sec=10.0,
                parent=host,
            )
            loop = QEventLoop()
            dlg.finished.connect(loop.quit)
            QTimer.singleShot(80, lambda: dlg.done(0))
            QTimer.singleShot(4000, loop.quit)
            loop.exec()
            app.processEvents()
            self.assertTrue(dlg._cleaned_up)
            self.assertTrue(dlg._final_done_sent)

    def test_file_dialog_parent_avoids_native_child_promotion(self) -> None:
        from pathlib import Path
        from unittest.mock import patch

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QWidget

        from bare3d.config import ConfigManager
        from bare3d.ui.dialog_utils import native_dialog_parent
        from bare3d.ui.views.parallax_view import ParallaxView

        _app = QApplication.instance() or QApplication([])
        host = QWidget()
        view = ParallaxView(ConfigManager(Path(os.devnull)), host)
        captured = {}

        def fake_open(parent, *args, **kwargs):
            captured["parent"] = parent
            return [], ""

        try:
            self.assertIs(native_dialog_parent(view), None if sys.platform == "win32" else view.window())
            with patch(
                "bare3d.ui.views.parallax_view.QFileDialog.getOpenFileNames", side_effect=fake_open
            ):
                view._select_files()
            if sys.platform == "win32":
                self.assertIsNone(captured["parent"])
            else:
                self.assertIs(captured["parent"], view.window())
        finally:
            view.close()

    def test_preview_dialog_closes_immediately_while_worker_running(self) -> None:
        import time
        from unittest.mock import patch

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication, QWidget

        from bare3d.core.ffmpeg_service import FFmpegService
        from bare3d.ui.widgets.preview_dialog import StereoPreviewDialog

        app = QApplication.instance() or QApplication([])
        host = QWidget()
        host.resize(1000, 700)
        cancel_seen = []

        def slow_extract(svc, input_video, timestamp_sec=0.0, is_cancelled=None, timeout=15.0):
            for _ in range(200):
                if is_cancelled and is_cancelled():
                    cancel_seen.append(True)
                    return None
                time.sleep(0.02)
            return None

        with patch.object(FFmpegService, "extract_single_frame", new=slow_extract):
            dlg = StereoPreviewDialog(
                preview_kwargs={
                    "ffmpeg_path": "ffmpeg",
                    "input_video": "dummy.mp4",
                    "models_dir": ".",
                    "model_type": "video_depth_anything_vits",
                    "depth_accel": "cpu",
                    "stereo_accel": "cpu",
                    "stereo_engine": "gpu_grid",
                    "shift_strength": 0.035,
                    "convergence": 0.5,
                    "edge_dilation": 2,
                    "occlusion_heal": True,
                },
                duration_sec=10.0,
                parent=host,
            )
            QTimer.singleShot(80, lambda: dlg.done(0))
            t0 = time.monotonic()
            r = dlg.exec()
            elapsed = time.monotonic() - t0
            self.assertEqual(r, 0)
            self.assertLess(elapsed, 1.5)
            self.assertTrue(dlg._cleaned_up)
            self.assertTrue(dlg._final_done_sent)

            deadline = time.monotonic() + 2.0
            while not cancel_seen and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.02)
            self.assertTrue(cancel_seen)


if __name__ == "__main__":
    unittest.main()
