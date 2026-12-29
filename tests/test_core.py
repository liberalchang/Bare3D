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


if __name__ == "__main__":
    unittest.main()
