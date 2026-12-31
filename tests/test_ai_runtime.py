"""AI 运行时检查、安全暂存安装、回滚、脱敏日志与 Nuitka 打包配置回归测试。

所有测试均通过临时 LOCALAPPDATA 完全隔离，绝不触碰用户真实目录或系统 Python。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from bare3d.core import ai_env_manager as mgr


def _load_build_nuitka_module():
    path = os.path.join(PROJECT_ROOT, "scripts", "build_nuitka.py")
    spec = importlib.util.spec_from_file_location("build_nuitka_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestAIRuntimeRepair(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.local_app_data = os.path.join(self._tmp.name, "LocalAppData")
        os.makedirs(self.local_app_data, exist_ok=True)
        self._env_patch = patch.dict(os.environ, {"LOCALAPPDATA": self.local_app_data}, clear=False)
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_build_nuitka_includes_required_stdlib_and_pil(self) -> None:
        bn = _load_build_nuitka_module()
        self.assertNotIn("unittest", bn.NUITKA_EXCLUDE_MODULES)
        for pkg in ("PIL", "unittest", "asyncio", "xml", "logging", "ctypes"):
            self.assertIn(pkg, bn.NUITKA_INCLUDE_PACKAGES)
        for mod in ("_asyncio", "_overlapped", "_elementtree", "ctypes.util", "cProfile", "profile", "xml.etree.ElementTree"):
            self.assertIn(mod, bn.NUITKA_INCLUDE_MODULES)
        cmd = bn.build_nuitka_command(sys.executable, Path(self._tmp.name))
        self.assertIn("--include-package=unittest", cmd)
        self.assertIn("--include-package=PIL", cmd)
        self.assertNotIn("--nofollow-import-to=unittest", cmd)
        for pkg in ("video_depth_anything", "depth_anything_v2", "midas"):
            self.assertTrue(os.path.isfile(os.path.join(PROJECT_ROOT, pkg, "__init__.py")), pkg)
            self.assertIn(f"--nofollow-import-to={pkg}", cmd)

    def test_packaged_app_prefers_bundled_python_runtime(self) -> None:
        bundled_dir = os.path.join(self._tmp.name, "app_root")
        os.makedirs(os.path.join(bundled_dir, "python"), exist_ok=True)
        bundled_py = os.path.join(bundled_dir, "python", "python.exe")
        with open(bundled_py, "wb") as f:
            f.write(b"MZ")
        maj, minor = sys.version_info.major, sys.version_info.minor
        with (
            patch.object(mgr, "_is_packaged", return_value=True),
            patch.object(mgr, "get_app_root_dir", return_value=bundled_dir),
            patch.object(mgr.shutil, "which", return_value=None),
        ):
            candidates = mgr._iter_python_candidates((maj, minor))
            self.assertEqual(candidates[0], [bundled_py])

            def fake_probe(cmd, ver):
                return (True, f"{maj}.{minor}", "") if cmd == [bundled_py] else (False, "", "not found")

            with patch.object(mgr, "_probe_python_candidate", side_effect=fake_probe):
                kind, base_cmd, err, verify_cmd = mgr.find_installer_command_with_reason((maj, minor))
            self.assertEqual(kind, "pip")
            self.assertEqual(err, "")
            self.assertEqual(verify_cmd, [bundled_py])
            self.assertEqual(base_cmd, [bundled_py, "-m", "pip", "install"])

    def test_build_nuitka_bundles_python_runtime(self) -> None:
        bn = _load_build_nuitka_module()
        fake_runtime = Path(self._tmp.name) / "fake_runtime"
        fake_runtime.mkdir()
        (fake_runtime / "python.exe").write_bytes(b"MZ")
        (fake_runtime / "Lib").mkdir()
        (fake_runtime / "Lib" / "marker.txt").write_text("ok", encoding="utf-8")
        dist_dir = Path(self._tmp.name) / "dist"
        dist_dir.mkdir()
        with patch.object(bn, "ensure_bundled_python_runtime", return_value=fake_runtime):
            bn.bundle_python_runtime(sys.executable, dist_dir)
        self.assertTrue((dist_dir / "python" / "python.exe").is_file())
        self.assertTrue((dist_dir / "python" / "Lib" / "marker.txt").is_file())

    def test_windows_store_stub_detection(self) -> None:
        stub = r"C:\Users\Administrator\AppData\Local\Microsoft\WindowsApps\python3.exe"
        real = r"C:\Users\Administrator\AppData\Local\Programs\Python\Python313\python.exe"
        if os.name == "nt":
            self.assertTrue(mgr._is_windows_store_stub(stub))
            self.assertFalse(mgr._is_windows_store_stub(real))

    def test_classify_import_exception_distinguishes_builtin_missing(self) -> None:
        for mod_name in ("unittest", "PIL.ImageDraw", "xml.etree.ElementTree", "ctypes.util", "_asyncio", "_overlapped", "logging", "cProfile"):
            exc = ModuleNotFoundError(f"No module named '{mod_name}'", name=mod_name)
            kind, found = mgr._classify_import_exception(exc, "torch", is_packaged_env=True)
            self.assertEqual(kind, mgr.ERROR_PACKAGING_MISSING_MODULE, f"failed for {mod_name}")
            self.assertEqual(found, mod_name)

        exc_torch = ModuleNotFoundError("No module named 'torch.amp.autocast_mode'", name="torch.amp.autocast_mode")
        kind, _ = mgr._classify_import_exception(exc_torch, "torch", is_packaged_env=True)
        self.assertEqual(kind, mgr.ERROR_CORRUPTED_TORCH)

        exc_dll = OSError("[WinError 126] The specified module could not be found: c10.dll")
        kind, _ = mgr._classify_import_exception(exc_dll, "torch", is_packaged_env=True)
        self.assertEqual(kind, mgr.ERROR_DLL_OR_PERMISSION)

    def test_detect_external_abi_mismatch(self) -> None:
        py312_dir = os.path.join(self.local_app_data, "Bare3D", "ai_deps", "py312")
        os.makedirs(py312_dir, exist_ok=True)
        bad, detail = mgr.detect_external_abi_mismatch(py312_dir, expected_version=(3, 13))
        self.assertTrue(bad)
        self.assertIn("312", detail)

        neutral_dir = os.path.join(self._tmp.name, "ext_site")
        torch_dir = os.path.join(neutral_dir, "torch")
        os.makedirs(torch_dir, exist_ok=True)
        with open(os.path.join(torch_dir, "_C.cp312-win_amd64.pyd"), "wb") as f:
            f.write(b"fake")
        bad2, detail2 = mgr.detect_external_abi_mismatch(neutral_dir, expected_version=(3, 13))
        self.assertTrue(bad2)
        self.assertIn("cp312", detail2)

        ok_dir = os.path.join(self._tmp.name, "ext_site_ok")
        torch_ok = os.path.join(ok_dir, "torch")
        os.makedirs(torch_ok, exist_ok=True)
        with open(os.path.join(torch_ok, "_C.cp313-win_amd64.pyd"), "wb") as f:
            f.write(b"fake")
        bad3, _ = mgr.detect_external_abi_mismatch(ok_dir, expected_version=(3, 13))
        self.assertFalse(bad3)

    def test_corrupted_torch_record_integrity_check(self) -> None:
        deps_dir = os.path.join(self.local_app_data, "Bare3D", "ai_deps", mgr.get_python_tag())
        torch_dir = os.path.join(deps_dir, "torch")
        os.makedirs(os.path.join(torch_dir, "lib"), exist_ok=True)
        os.makedirs(os.path.join(torch_dir, "amp"), exist_ok=True)
        os.makedirs(os.path.join(torch_dir, "nn"), exist_ok=True)
        os.makedirs(os.path.join(torch_dir, "cuda"), exist_ok=True)
        for rel in (
            "torch/__init__.py",
            "torch/_C.cp313-win_amd64.pyd",
            "torch/lib/c10.dll",
            "torch/amp/autocast_mode.py",
            "torch/nn/__init__.py",
            "torch/cuda/__init__.py",
        ):
            with open(os.path.join(deps_dir, *rel.split("/")), "wb") as f:
                f.write(b"ok")

        dist_info = os.path.join(deps_dir, "torch-2.14.1+cu126.dist-info")
        os.makedirs(dist_info, exist_ok=True)
        with open(os.path.join(dist_info, "RECORD"), "w", encoding="utf-8", newline="") as f:
            f.write("torch/__init__.py,,\n")
            f.write("torch/missing_a.py,,\n")
            f.write("torch/missing_b.py,,\n")

        checked, missing, samples = mgr.check_package_record_integrity("torch", deps_dir)
        self.assertEqual(checked, 3)
        self.assertEqual(missing, 2)
        self.assertIn("torch/missing_a.py", samples)
        self.assertFalse(mgr._is_external_torch_intact(deps_dir))

    def test_error_classification_and_redaction(self) -> None:
        raw = "ERROR: Failed https://user:supersecret@mirror.example.com/simple?token=abc123 Authorization: Bearer eyJhbGciOiJIUzI1NiJ9"
        red = mgr.redact_log_line(raw)
        self.assertNotIn("supersecret", red)
        self.assertNotIn("abc123", red)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", red)
        self.assertIn("***:***@mirror.example.com", red)

        self.assertEqual(mgr.classify_install_error("No space left on device", 1)[0], "disk_full")
        self.assertEqual(mgr.classify_install_error("PermissionError: [WinError 5] Access is denied", 1)[0], "permission_or_lock")
        self.assertEqual(mgr.classify_install_error("BadZipFile: File is not a zip file", 1)[0], "package_corrupt")
        self.assertEqual(mgr.classify_install_error("No matching distribution found for torch", 1)[0], "version_or_abi")
        self.assertEqual(mgr.classify_install_error("ReadTimeout: timed out", 1)[0], "network")
        self.assertEqual(mgr.classify_install_error("Some obscure failure", 42)[0], "unknown")
        self.assertIn("42", mgr.classify_install_error("Some obscure failure", 42)[1])
        self.assertEqual(mgr.classify_install_error("anything", -1, cancelled=True)[0], "cancelled")

    def test_healthy_runtime_zero_install_no_subprocess(self) -> None:
        status = mgr.AIRuntimeStatus(
            torch_installed=True,
            torch_version="2.14.1+cu126",
            torchvision_installed=True,
            torchvision_version="0.29.1+cu126",
            cuda_available=False,  # CPU-only must still be ready
            missing_packages=[],
            broken_packages=[],
            error_kind=mgr.ERROR_HEALTHY,
        )
        self.assertTrue(status.is_ready)
        plan = mgr.build_install_plan(status)
        self.assertEqual(plan.mode, "none")

        worker = mgr.AIRuntimeInstallerWorker(cuda_tag="cpu", status=status)
        results = []
        worker.finished_signal.connect(lambda ok, msg: results.append((ok, msg)))
        with patch("bare3d.core.ai_env_manager.subprocess.Popen") as mock_popen:
            worker.run()
        mock_popen.assert_not_called()
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0][0])

    def test_blocked_on_packaging_missing_module_prevents_torch_reinstall(self) -> None:
        status = mgr.AIRuntimeStatus(
            torch_installed=False,
            torch_import_error="ModuleNotFoundError: No module named 'unittest'",
            missing_builtin_modules=["unittest"],
            error_kind=mgr.ERROR_PACKAGING_MISSING_MODULE,
            diagnostic_hint="缺少内置模块 unittest，重新安装 PyTorch 无法解决",
            needs_torch_install=False,
        )
        self.assertFalse(status.is_ready)
        self.assertFalse(status.can_auto_repair)
        plan = mgr.build_install_plan(status)
        self.assertEqual(plan.mode, "blocked")

        worker = mgr.AIRuntimeInstallerWorker(cuda_tag="cu126", status=status)
        results = []
        worker.finished_signal.connect(lambda ok, msg: results.append((ok, msg)))
        with patch("bare3d.core.ai_env_manager.subprocess.Popen") as mock_popen:
            worker.run()
        mock_popen.assert_not_called()
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0][0])
        self.assertEqual(worker.error_kind, mgr.ERROR_PACKAGING_MISSING_MODULE)

    def test_incremental_missing_small_package_skips_torch(self) -> None:
        active_dir = os.path.join(self.local_app_data, "Bare3D", "ai_deps", mgr.get_python_tag())
        os.makedirs(active_dir, exist_ok=True)
        mgr.set_active_ai_deps_dir(active_dir)

        status = mgr.AIRuntimeStatus(
            torch_installed=True,
            torch_version="2.14.1+cu126",
            torchvision_installed=True,
            torchvision_version="0.29.1+cu126",
            cuda_available=True,
            missing_packages=["einops", "timm"],
            missing_aux_packages=[],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=False,
            target_dir=active_dir,
        )
        plan = mgr.build_install_plan(status)
        self.assertEqual(plan.mode, "incremental_aux")
        self.assertFalse(plan.install_torch)
        self.assertIn("einops", plan.aux_packages)
        self.assertTrue(plan.install_timm)

        cmds_run = []

        def fake_run_pip(self_w, cmd):
            cmds_run.append(list(cmd))
            # 模拟 pip 写入目标暂存目录
            tgt = cmd[cmd.index("--target") + 1]
            if "einops" in cmd:
                os.makedirs(os.path.join(tgt, "einops"), exist_ok=True)
            if "timm" in cmd:
                os.makedirs(os.path.join(tgt, "timm"), exist_ok=True)
            return 0, "Successfully installed"

        worker = mgr.AIRuntimeInstallerWorker(cuda_tag="cu126", status=status, target_dir=active_dir)
        results = []
        worker.finished_signal.connect(lambda ok, msg: results.append((ok, msg)))
        with (
            patch.object(mgr.AIRuntimeInstallerWorker, "_run_pip", fake_run_pip),
            patch("bare3d.core.ai_env_manager.find_installer_command_with_reason", return_value=("pip", [sys.executable, "-m", "pip", "install"], "", [sys.executable])),
            patch("bare3d.core.ai_env_manager.verify_staging_environment", return_value=(True, {"ok": True, "torch": "2.14.1+cu126"}, "")),
        ):
            worker.run()

        self.assertTrue(results[0][0], results[0][1])
        # 验证从未安装 torch 或 torchvision
        for cmd in cmds_run:
            self.assertNotIn("torch", cmd)
            self.assertNotIn("torchvision", cmd)
        # timm 必须带 --no-deps
        timm_cmds = [c for c in cmds_run if "timm" in c]
        self.assertEqual(len(timm_cmds), 1)
        self.assertIn("--no-deps", timm_cmds[0])
        self.assertTrue(os.path.isdir(os.path.join(active_dir, "einops")))
        self.assertTrue(os.path.isdir(os.path.join(active_dir, "timm")))
        self.assertTrue(worker.log_file_path and os.path.isfile(worker.log_file_path))

    def test_failed_install_preserves_old_active_slot_and_cleans_staging(self) -> None:
        base_dir = os.path.join(self.local_app_data, "Bare3D", "ai_deps")
        old_slot = os.path.join(base_dir, f"{mgr.get_python_tag()}_r1000")
        os.makedirs(old_slot, exist_ok=True)
        sentinel = os.path.join(old_slot, "old_ok.txt")
        with open(sentinel, "w", encoding="utf-8") as f:
            f.write("keep-me")
        mgr.set_active_ai_deps_dir(old_slot)

        status = mgr.AIRuntimeStatus(
            torch_installed=False,
            missing_packages=["torch", "torchvision", "timm", "einops", "easydict"],
            error_kind=mgr.ERROR_CORRUPTED_TORCH,
            needs_torch_install=True,
            target_dir=old_slot,
        )
        call_count = {"n": 0}

        def fake_run_pip(self_w, cmd):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return 0, "torch installed"
            # 第 2 步权限失败（不应回退官方源，也不应笼统归为网络故障）
            return 1, "PermissionError: [WinError 5] Access is denied"

        worker = mgr.AIRuntimeInstallerWorker(cuda_tag="cu126", mirror_key="nju", status=status, target_dir=old_slot)
        results = []
        worker.finished_signal.connect(lambda ok, msg: results.append((ok, msg)))
        with (
            patch.object(mgr.AIRuntimeInstallerWorker, "_run_pip", fake_run_pip),
            patch("bare3d.core.ai_env_manager.find_installer_command_with_reason", return_value=("pip", [sys.executable, "-m", "pip", "install"], "", [sys.executable])),
        ):
            worker.run()

        self.assertFalse(results[0][0])
        self.assertEqual(worker.error_kind, "permission_or_lock")
        self.assertEqual(call_count["n"], 2)
        self.assertEqual(mgr.get_user_ai_deps_dir(), os.path.abspath(old_slot))
        self.assertTrue(os.path.isfile(sentinel))
        # 暂存目录已被清理
        staging_left = [n for n in os.listdir(base_dir) if mgr._is_staging_dir_name(n)]
        self.assertEqual(staging_left, [])
        self.assertTrue(os.path.isfile(worker.log_file_path))

    def test_cancel_install_preserves_old_active_slot(self) -> None:
        base_dir = os.path.join(self.local_app_data, "Bare3D", "ai_deps")
        old_slot = os.path.join(base_dir, f"{mgr.get_python_tag()}_r2000")
        os.makedirs(old_slot, exist_ok=True)
        mgr.set_active_ai_deps_dir(old_slot)

        status = mgr.AIRuntimeStatus(
            torch_installed=False,
            missing_packages=["torch"],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=True,
            target_dir=old_slot,
        )
        worker = mgr.AIRuntimeInstallerWorker(cuda_tag="cu126", status=status, target_dir=old_slot)
        results = []
        worker.finished_signal.connect(lambda ok, msg: results.append((ok, msg)))

        def fake_run_pip_cancel(self_w, cmd):
            self_w._cancelled = True
            return -1, ""

        with (
            patch.object(mgr.AIRuntimeInstallerWorker, "_run_pip", fake_run_pip_cancel),
            patch("bare3d.core.ai_env_manager.find_installer_command_with_reason", return_value=("pip", [sys.executable, "-m", "pip", "install"], "", [sys.executable])),
        ):
            worker.run()

        self.assertFalse(results[0][0])
        self.assertEqual(worker.error_kind, "cancelled")
        self.assertEqual(mgr.get_user_ai_deps_dir(), os.path.abspath(old_slot))
        self.assertEqual([n for n in os.listdir(base_dir) if mgr._is_staging_dir_name(n)], [])

    def test_locked_slot_switch_requires_restart_before_claiming_ready(self) -> None:
        base_dir = os.path.join(self.local_app_data, "Bare3D", "ai_deps")
        old_slot = os.path.join(base_dir, f"{mgr.get_python_tag()}_r3000")
        os.makedirs(old_slot, exist_ok=True)
        mgr.set_active_ai_deps_dir(old_slot)

        status = mgr.AIRuntimeStatus(
            torch_installed=False,
            missing_packages=["torch", "torchvision", "timm", "einops", "easydict"],
            error_kind=mgr.ERROR_CORRUPTED_TORCH,
            needs_torch_install=True,
            target_dir=old_slot,
        )
        worker = mgr.AIRuntimeInstallerWorker(cuda_tag="cu126", status=status, target_dir=old_slot)
        results = []
        worker.finished_signal.connect(lambda ok, msg: results.append((ok, msg)))

        with (
            patch.object(mgr.AIRuntimeInstallerWorker, "_run_pip", return_value=(0, "ok")),
            patch("bare3d.core.ai_env_manager.find_installer_command_with_reason", return_value=("pip", [sys.executable, "-m", "pip", "install"], "", [sys.executable])),
            patch("bare3d.core.ai_env_manager.verify_staging_environment", return_value=(True, {"ok": True, "torch": "2.14.1+cu126", "torchvision": "0.29.1+cu126", "timm": "1.0.32", "cuda_available": True}, "")),
            patch.dict(sys.modules, {"torch": object()}),
        ):
            worker.run()

        self.assertTrue(results[0][0])
        self.assertTrue(worker.needs_restart)
        self.assertIn("重启", results[0][1])
        self.assertNotIn("现在即可使用", results[0][1])
        self.assertNotEqual(os.path.abspath(worker.actual_install_dir), os.path.abspath(old_slot))
        self.assertEqual(mgr.get_user_ai_deps_dir(), os.path.abspath(worker.actual_install_dir))
        # 旧槽位在重启前未被删除
        self.assertTrue(os.path.isdir(old_slot))

    def test_atomic_copy_rollback_on_move_failure(self) -> None:
        src = os.path.join(self._tmp.name, "src_pkg")
        dst = os.path.join(self._tmp.name, "dst_pkg")
        os.makedirs(os.path.join(src, "pkg_a"), exist_ok=True)
        os.makedirs(os.path.join(src, "pkg_b"), exist_ok=True)
        os.makedirs(os.path.join(dst, "pkg_a"), exist_ok=True)
        with open(os.path.join(dst, "pkg_a", "v.txt"), "w", encoding="utf-8") as f:
            f.write("old")
        with open(os.path.join(src, "pkg_a", "v.txt"), "w", encoding="utf-8") as f:
            f.write("new")
        with open(os.path.join(src, "pkg_b", "v.txt"), "w", encoding="utf-8") as f:
            f.write("new_b")

        real_move = mgr.shutil.move

        def failing_move(s, d):
            if "pkg_b" in os.path.basename(s):
                raise OSError("simulated failure")
            return real_move(s, d)

        with patch("bare3d.core.ai_env_manager.shutil.move", side_effect=failing_move):
            ok, err = mgr._atomic_copy_package_into_dir(src, dst)

        self.assertFalse(ok)
        self.assertIn("simulated failure", err)
        with open(os.path.join(dst, "pkg_a", "v.txt"), "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "old")

    def test_cleanup_stale_slots_respects_active_and_recent_staging(self) -> None:
        base_dir = os.path.join(self.local_app_data, "Bare3D", "ai_deps")
        py_tag = mgr.get_python_tag()
        active_slot = os.path.join(base_dir, f"{py_tag}_r9000")
        old_slot = os.path.join(base_dir, f"{py_tag}_r1000")
        recent_staging = os.path.join(base_dir, f"{py_tag}_staging_recent")
        old_staging = os.path.join(base_dir, f"{py_tag}_staging_old")
        for d in (active_slot, old_slot, recent_staging, old_staging):
            os.makedirs(d, exist_ok=True)
        # 将 old_staging 的修改时间调早 8 小时
        old_ts = time.time() - 8 * 3600
        os.utime(old_staging, (old_ts, old_ts))
        mgr.set_active_ai_deps_dir(active_slot)

        # 模拟跨进程/同进程锁持有 -> 什么都不能删
        lock = mgr._InstallFileLock()
        self.assertTrue(lock.acquire())
        try:
            removed_locked = mgr.cleanup_stale_slots(active_slot)
            self.assertEqual(removed_locked, [])
            self.assertTrue(os.path.isdir(old_slot))
            self.assertTrue(os.path.isdir(old_staging))
        finally:
            lock.release()

        # 释放锁后 -> 保守策略：仅清理过期 old_staging，绝不自动删未知旧槽位 old_slot
        removed = mgr.cleanup_stale_slots(active_slot)
        self.assertTrue(os.path.isdir(active_slot))
        self.assertTrue(os.path.isdir(recent_staging))
        self.assertTrue(os.path.isdir(old_slot))
        self.assertFalse(os.path.isdir(old_staging))
        self.assertEqual(removed, [old_staging])

    def test_verify_staging_rejects_cpu_torch_when_cuda_requested(self) -> None:
        fake_res = {
            "ok": True,
            "torch": "2.16.0+cpu",
            "torchvision": "0.29.2+cpu",
            "timm": "1.0.32",
            "cuda_build": None,
            "cuda_available": False,
            "cuda_op_ok": False,
            "error": "",
        }
        fake_proc = unittest.mock.MagicMock()
        fake_proc.poll.return_value = 0
        fake_proc.returncode = 0
        fake_proc.communicate.return_value = (json.dumps(fake_res), "")
        with patch("bare3d.core.ai_env_manager.subprocess.Popen", return_value=fake_proc):
            ok, payload, err = mgr.verify_staging_environment(
                [self._tmp.name],
                expected_cuda_tag="cu126",
                verify_python_cmd=[sys.executable],
                check_record=False,
            )
        self.assertFalse(ok)
        self.assertIn("CPU 版 PyTorch", err)

    def test_verify_staging_cuda_matmul_expectation_is_64(self) -> None:
        # 使用真实子进程校验脚本中的矩阵乘法期望值（4x4 全 1 矩阵相乘元素和为 64.0）
        import inspect

        src = inspect.getsource(mgr.verify_staging_environment)
        self.assertIn("b == 64.0", src)
        self.assertNotIn("b == 16.0", src)

    def test_file_exists_helper(self) -> None:
        p = os.path.join(self._tmp.name, "exists.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write("ok")
        self.assertTrue(mgr._file_exists(p))
        self.assertFalse(mgr._file_exists(p + ".missing"))

    def test_dialog_states_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QWidget
        from bare3d.ui.widgets.ai_env_dialog import AIRuntimeSetupDialog

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        parent = QWidget()

        st_pack = mgr.AIRuntimeStatus(
            error_kind=mgr.ERROR_PACKAGING_MISSING_MODULE,
            missing_builtin_modules=["unittest"],
            torch_import_error="No module named 'unittest'",
            diagnostic_hint="打包缺失",
            needs_torch_install=False,
        )
        dlg_pack = AIRuntimeSetupDialog(st_pack, parent)
        self.assertFalse(dlg_pack.install_btn.isEnabled())
        self.assertIn("无需重装", dlg_pack.titleLabel.text())
        dlg_pack.close()

        st_inc = mgr.AIRuntimeStatus(
            torch_installed=True,
            torch_version="2.14.1+cu126",
            torchvision_installed=True,
            torchvision_version="0.29.1+cu126",
            missing_packages=["einops"],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=False,
            installer_available=True,
        )
        dlg_inc = AIRuntimeSetupDialog(st_inc, parent)
        self.assertTrue(dlg_inc.install_btn.isEnabled())
        self.assertFalse(dlg_inc.cuda_combo.isEnabled())
        self.assertIn("补装", dlg_inc.install_btn.text())
        dlg_inc.close()

        st_no_inst = mgr.AIRuntimeStatus(
            error_kind=mgr.ERROR_INSTALLER_UNAVAILABLE,
            missing_packages=["torch"],
            installer_available=False,
            installer_error="未找到 Python 3.13 pip",
            needs_torch_install=True,
        )
        dlg_no_inst = AIRuntimeSetupDialog(st_no_inst, parent)
        self.assertFalse(dlg_no_inst.install_btn.isEnabled())
        dlg_no_inst.close()
        parent.close()

    def test_verify_staging_rejects_empty_dir_even_with_venv_python(self) -> None:
        empty_dir = os.path.join(self._tmp.name, "empty_staging")
        os.makedirs(empty_dir, exist_ok=True)
        ok, payload, err = mgr.verify_staging_environment([empty_dir], "cpu", [sys.executable], check_record=False)
        self.assertFalse(ok, f"Must not borrow external site-packages: {payload}")
        self.assertTrue("导入验证失败" in err or "No module named" in err, err)

    def test_verify_staging_rejects_none_python_cmd(self) -> None:
        empty_dir = os.path.join(self._tmp.name, "no_py_staging")
        os.makedirs(empty_dir, exist_ok=True)
        ok, _, err = mgr.verify_staging_environment([empty_dir], "cpu", None, check_record=False)
        self.assertFalse(ok)
        self.assertIn("验证解释器", err)

    def test_cancel_during_verify_aborts_full_and_incremental(self) -> None:
        base_dir = os.path.join(self.local_app_data, "Bare3D", "ai_deps")
        old_slot = os.path.join(base_dir, f"{mgr.get_python_tag()}_r5000")
        os.makedirs(old_slot, exist_ok=True)
        mgr.set_active_ai_deps_dir(old_slot)

        # 1) full_torch: verify 中触发 stop() 后即使返回 True 也绝不得切换指针
        st_full = mgr.AIRuntimeStatus(
            torch_installed=False,
            missing_packages=["torch"],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=True,
            target_dir=old_slot,
        )
        w_full = mgr.AIRuntimeInstallerWorker(cuda_tag="cu126", status=st_full, target_dir=old_slot)
        res_full = []
        w_full.finished_signal.connect(lambda ok, msg: res_full.append((ok, msg)))

        def fake_verify_cancel(*args, **kwargs):
            w_full.stop()
            return True, {"ok": True, "torch": "2.14.1+cu126"}, ""

        with (
            patch.object(mgr.AIRuntimeInstallerWorker, "_run_pip", return_value=(0, "ok")),
            patch("bare3d.core.ai_env_manager.find_installer_command_with_reason", return_value=("pip", [sys.executable, "-m", "pip", "install"], "", [sys.executable])),
            patch("bare3d.core.ai_env_manager.verify_staging_environment", side_effect=fake_verify_cancel),
        ):
            w_full.run()

        self.assertFalse(res_full[0][0])
        self.assertEqual(w_full.error_kind, "cancelled")
        self.assertEqual(mgr.get_user_ai_deps_dir(), os.path.abspath(old_slot))
        self.assertEqual([n for n in os.listdir(base_dir) if mgr._is_staging_dir_name(n)], [])
        with open(w_full.log_file_path, "r", encoding="utf-8") as f:
            self.assertIn("cancelled", f.read())

        # 2) incremental_aux: verify 中触发 stop() 后绝不得合并到活动目录
        st_inc = mgr.AIRuntimeStatus(
            torch_installed=True,
            torch_version="2.14.1+cu126",
            torchvision_installed=True,
            torchvision_version="0.29.1+cu126",
            missing_packages=["einops"],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=False,
            target_dir=old_slot,
        )
        w_inc = mgr.AIRuntimeInstallerWorker(cuda_tag="cu126", status=st_inc, target_dir=old_slot)
        res_inc = []
        w_inc.finished_signal.connect(lambda ok, msg: res_inc.append((ok, msg)))

        def fake_pip_inc(self_w, cmd):
            tgt = cmd[cmd.index("--target") + 1]
            os.makedirs(os.path.join(tgt, "einops"), exist_ok=True)
            return 0, "ok"

        def fake_verify_cancel_inc(*args, **kwargs):
            w_inc.stop()
            return True, {"ok": True, "torch": "2.14.1+cu126"}, ""

        with (
            patch.object(mgr.AIRuntimeInstallerWorker, "_run_pip", fake_pip_inc),
            patch("bare3d.core.ai_env_manager.find_installer_command_with_reason", return_value=("pip", [sys.executable, "-m", "pip", "install"], "", [sys.executable])),
            patch("bare3d.core.ai_env_manager.verify_staging_environment", side_effect=fake_verify_cancel_inc),
        ):
            w_inc.run()

        self.assertFalse(res_inc[0][0])
        self.assertEqual(w_inc.error_kind, "cancelled")
        self.assertFalse(os.path.exists(os.path.join(old_slot, "einops")))
        self.assertEqual([n for n in os.listdir(base_dir) if mgr._is_staging_dir_name(n)], [])

    def test_install_file_lock_cross_process_mutex(self) -> None:
        import subprocess

        lock_file = mgr._get_install_lock_file()
        holder_code = (
            f"import sys, time; sys.path.insert(0, {SRC_DIR!r}); "
            "from bare3d.core import ai_env_manager as m; "
            f"lk = m._InstallFileLock({lock_file!r}); "
            "assert lk.acquire(); "
            "print('LOCKED', flush=True); "
            "sys.stdin.readline(); "
            "lk.release()"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", holder_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            line = proc.stdout.readline().strip()
            self.assertEqual(line, "LOCKED")
            other = mgr._InstallFileLock(lock_file)
            self.assertFalse(other.acquire())
        finally:
            if proc.stdin is not None:
                proc.stdin.write("\n")
                proc.stdin.flush()
                proc.stdin.close()
            if proc.stdout is not None:
                proc.stdout.close()
            proc.wait(timeout=5)
        after = mgr._InstallFileLock(lock_file)
        self.assertTrue(after.acquire())
        after.release()

    def test_missing_aux_safetensors_is_not_ready_and_plans_incremental(self) -> None:
        st = mgr.AIRuntimeStatus(
            torch_installed=True,
            torch_version="2.14.1+cu126",
            torchvision_installed=True,
            torchvision_version="0.29.1+cu126",
            missing_packages=[],
            missing_aux_packages=["safetensors"],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=False,
        )
        self.assertFalse(st.is_ready)
        plan = mgr.build_install_plan(st)
        self.assertEqual(plan.mode, "incremental_aux")
        self.assertFalse(plan.install_torch)
        self.assertEqual(plan.aux_packages, ["safetensors"])

    def test_missing_only_torchvision_reuses_healthy_torch(self) -> None:
        st = mgr.AIRuntimeStatus(
            torch_installed=True,
            torch_version="2.14.1+cu126",
            torch_cuda_tag="cu126",
            torchvision_installed=False,
            missing_packages=["torchvision"],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=False,
        )
        plan = mgr.build_install_plan(st)
        self.assertEqual(plan.mode, "incremental_aux")
        self.assertFalse(plan.install_torch)
        self.assertTrue(plan.install_torchvision)
        self.assertEqual(plan.torchvision_cuda_tag, "cu126")

    def test_full_mode_never_targets_bundled_ai_deps(self) -> None:
        bundled = os.path.join(mgr.get_app_root_dir(), "ai_deps")
        worker = mgr.AIRuntimeInstallerWorker(cuda_tag="cu126", target_dir=bundled)
        self.assertFalse(mgr._is_under_dir(worker.target_dir, bundled))
        self.assertTrue(mgr._is_under_dir(worker.target_dir, mgr._get_ai_deps_base_dir()))

    def test_depth_view_blocks_when_requires_restart(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from bare3d.config import ConfigManager
        from bare3d.ui.views.depth_view import DepthView

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        cfg_mgr = ConfigManager(Path(self._tmp.name) / "cfg.json")
        view = DepthView(cfg_mgr)

        fake_status = mgr.AIRuntimeStatus(
            torch_installed=False,
            missing_packages=["torch"],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=True,
        )
        fake_dlg = unittest.mock.MagicMock()
        fake_dlg.install_succeeded = True
        fake_dlg.requires_restart = True
        fake_dlg.exec.return_value = 1

        with (
            patch("bare3d.core.ai_env_manager.check_ai_runtime_status", return_value=fake_status),
            patch("bare3d.ui.widgets.ai_env_dialog.AIRuntimeSetupDialog", return_value=fake_dlg),
        ):
            self.assertFalse(view._ensure_ai_runtime_ready())
        view.close()

    def test_dialog_defers_close_while_worker_running(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QWidget
        from bare3d.ui.widgets.ai_env_dialog import AIRuntimeSetupDialog

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        parent = QWidget()
        st = mgr.AIRuntimeStatus(
            torch_installed=False,
            missing_packages=["torch"],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=True,
            installer_available=True,
        )
        dlg = AIRuntimeSetupDialog(st, parent)
        fake_worker = unittest.mock.MagicMock()
        fake_worker.isRunning.return_value = True
        fake_worker.log_file_path = ""
        dlg._worker = fake_worker

        dlg.done(0)
        fake_worker.stop.assert_called_once()
        self.assertTrue(dlg._close_after_finish)
        self.assertFalse(dlg.install_btn.isEnabled())
        self.assertFalse(dlg.yesButton.isEnabled())
        fake_worker.isRunning.return_value = False
        dlg._on_finished(False, "cancelled")
        self.assertFalse(dlg._close_after_finish)
        parent.close()

    def test_real_qthread_close_before_result_and_during_cleanup(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtWidgets import QApplication, QWidget
        from bare3d.ui.widgets.ai_env_dialog import AIRuntimeSetupDialog

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)

        def _run_case(close_delay_ms: int, cleanup_delay_s: float) -> None:
            parent = QWidget()
            st = mgr.AIRuntimeStatus(
                torch_installed=False,
                missing_packages=["torch"],
                error_kind=mgr.ERROR_MISSING_DEPS,
                needs_torch_install=True,
                installer_available=True,
                target_dir=os.path.join(self.local_app_data, "Bare3D", "ai_deps", mgr.get_python_tag()),
            )
            dlg = AIRuntimeSetupDialog(st, parent)
            loop = QEventLoop()
            events = {"dlg_finished_running": None, "dlg_finished_lock_free": None, "saw_cleanup": False, "premature_cleanup": False}
            cleanup_started = {"flag": False}

            def slow_step(self_w, *args, **kwargs):
                time.sleep(0.2)
                return False, "network", "ReadTimeout: simulated failure"

            def slow_rmtree(path):
                cleanup_started["flag"] = True
                events["saw_cleanup"] = True
                if dlg._cleaned_up:
                    events["premature_cleanup"] = True
                time.sleep(cleanup_delay_s)
                shutil.rmtree(mgr._win_long_path(path), ignore_errors=True)

            def on_dlg_finished(_code: int) -> None:
                events["dlg_finished_running"] = bool(dlg._worker is not None and dlg._worker.isRunning())
                lk = mgr._InstallFileLock()
                can_acquire = lk.acquire()
                events["dlg_finished_lock_free"] = can_acquire
                if can_acquire:
                    lk.release()
                loop.quit()

            dlg.finished.connect(on_dlg_finished)

            with (
                patch.object(mgr.AIRuntimeInstallerWorker, "_run_step_with_fallback", slow_step),
                patch("bare3d.core.ai_env_manager._rmtree_safe", side_effect=slow_rmtree),
                patch("bare3d.core.ai_env_manager.find_installer_command_with_reason", return_value=("pip", [sys.executable, "-m", "pip", "install"], "", [sys.executable])),
            ):
                dlg._start_install()
                if close_delay_ms >= 0:
                    QTimer.singleShot(close_delay_ms, lambda: dlg.done(0))
                else:
                    # 轮询等到真正进入 _rmtree_safe 清理阶段再触发 close
                    poll = QTimer()

                    def _trigger_on_cleanup() -> None:
                        if cleanup_started["flag"]:
                            poll.stop()
                            dlg.done(0)

                    poll.timeout.connect(_trigger_on_cleanup)
                    poll.start(10)

                timeout_timer = QTimer()
                timeout_timer.setSingleShot(True)
                timeout_timer.timeout.connect(loop.quit)
                timeout_timer.start(5000)
                loop.exec()
                timeout_timer.stop()

            self.assertTrue(events["saw_cleanup"], "Expected finally cleanup to execute")
            self.assertFalse(events["premature_cleanup"], "Dialog cleaned up before finally finished")
            self.assertIsNotNone(events["dlg_finished_running"], "Dialog hung and never emitted finished")
            self.assertFalse(events["dlg_finished_running"], "Dialog finished while QThread was still running")
            self.assertTrue(events["dlg_finished_lock_free"], "Install lock still held when dialog finished")
            self.assertTrue(dlg._cleaned_up)
            self.assertFalse(dlg._worker.isRunning())
            parent.close()

        import shutil

        # 场景 A：结果返回前（50ms）调用 dlg.done(0)，清理耗时 0.8s
        _run_case(close_delay_ms=50, cleanup_delay_s=0.8)
        # 场景 B：进入 finally _rmtree_safe 清理期间调用 dlg.done(0)，清理耗时 0.8s
        _run_case(close_delay_ms=-1, cleanup_delay_s=0.8)

    def test_worker_emits_finished_signal_after_cleanup_and_lock_release(self) -> None:
        order = []
        status = mgr.AIRuntimeStatus(
            torch_installed=False,
            missing_packages=["torch"],
            error_kind=mgr.ERROR_MISSING_DEPS,
            needs_torch_install=True,
        )
        worker = mgr.AIRuntimeInstallerWorker(cuda_tag="cu126", status=status)

        def on_sig(ok, msg):
            lk = mgr._InstallFileLock()
            free = lk.acquire()
            if free:
                lk.release()
            order.append(("signal", ok, free))

        def track_rmtree(path):
            order.append(("rmtree", True, True))
            import shutil

            shutil.rmtree(mgr._win_long_path(path), ignore_errors=True)

        worker.finished_signal.connect(on_sig)
        with (
            patch.object(mgr.AIRuntimeInstallerWorker, "_run_step_with_fallback", return_value=(False, "network", "err")),
            patch("bare3d.core.ai_env_manager._rmtree_safe", side_effect=track_rmtree),
            patch("bare3d.core.ai_env_manager.find_installer_command_with_reason", return_value=("pip", [sys.executable, "-m", "pip", "install"], "", [sys.executable])),
        ):
            worker.run()

        self.assertEqual(len(order), 2)
        self.assertEqual(order[0][0], "rmtree")
        self.assertEqual(order[1][0], "signal")
        self.assertFalse(order[1][1])
        self.assertTrue(order[1][2], "Lock must already be released when finished_signal emits")

    def test_set_active_ai_deps_dir_atomic_pointer(self) -> None:
        target = os.path.join(self.local_app_data, "Bare3D", "ai_deps", f"{mgr.get_python_tag()}_r42")
        os.makedirs(target, exist_ok=True)
        mgr.set_active_ai_deps_dir(target)
        pointer = mgr._get_active_slot_pointer_file()
        self.assertTrue(os.path.isfile(pointer))
        self.assertEqual(mgr.get_user_ai_deps_dir(), os.path.abspath(target))
        # 确保没有残留 .tmp 文件
        base = os.path.dirname(pointer)
        self.assertEqual([n for n in os.listdir(base) if ".tmp." in n], [])


if __name__ == "__main__":
    unittest.main()
