"""首次启动 / 缺失或异常 AI 依赖时的原生 Fluent 环境检测与安全安装弹窗。"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Optional

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QHBoxLayout
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ComboBox,
    FluentIcon,
    IndeterminateProgressBar,
    MessageBoxBase,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    SubtitleLabel,
)

from bare3d.core.ai_env_manager import (
    AIRuntimeInstallerWorker,
    AIRuntimeStatus,
    ERROR_ABI_MISMATCH,
    ERROR_CORRUPTED_TORCH,
    ERROR_DLL_OR_PERMISSION,
    ERROR_INSTALLER_UNAVAILABLE,
    ERROR_PACKAGING_MISSING_MODULE,
    MIRROR_PROFILES,
    build_install_plan,
    get_ai_install_logs_dir,
)

CUDA_TAG_OPTIONS = [
    ("cu126", "NVIDIA CUDA 12.6（驱动 ≥ 560 · 推荐）"),
    ("cu124", "NVIDIA CUDA 12.4（驱动 ≥ 550 · 稳定）"),
    ("cu121", "NVIDIA CUDA 12.1（驱动 ≥ 530 · 兼容性佳）"),
    ("cu118", "NVIDIA CUDA 11.8（驱动 ≥ 520 · 老驱动兼容）"),
    ("cpu", "仅 CPU 运行（无 NVIDIA 显卡 · 体积最小约 200MB）"),
]


class AIRuntimeSetupDialog(MessageBoxBase):
    """原生 Fluent AI 环境引导安装对话框（支持健康区分、增量补装、暂存验证与持久化日志）。"""

    def __init__(self, status: AIRuntimeStatus, parent=None) -> None:
        super().__init__(parent)
        self._status = status
        self._plan = build_install_plan(status)
        self._worker: Optional[AIRuntimeInstallerWorker] = None
        self._cleaned_up = False
        self._close_after_finish = False
        self._pending_done_result: Optional[int] = None
        self._pending_result: Optional[tuple[bool, str]] = None
        self._log_file_path: str = ""
        self.install_succeeded = False
        self.requires_restart = False

        title_text = self._build_title(status)
        self.titleLabel = SubtitleLabel(title_text, self)
        self.viewLayout.addWidget(self.titleLabel)

        self.desc_label = BodyLabel(self._build_description(status), self)
        self.desc_label.setWordWrap(True)
        self.viewLayout.addWidget(self.desc_label)

        is_incremental = self._plan.mode == "incremental_aux"
        is_blocked = self._plan.mode == "blocked" or not status.installer_available

        # PyTorch 版本选择（仅在需要安装/修复 torch 时显示并启用）
        cuda_row = QHBoxLayout()
        cuda_row.addWidget(BodyLabel("计算后端:", self))
        self.cuda_combo = ComboBox(self)
        for tag, label in CUDA_TAG_OPTIONS:
            self.cuda_combo.addItem(label, userData=tag)
        rec_idx = self.cuda_combo.findData(status.recommended_cuda_tag)
        self.cuda_combo.setCurrentIndex(rec_idx if rec_idx >= 0 else len(CUDA_TAG_OPTIONS) - 1)
        self.cuda_combo.setEnabled(not is_incremental and not is_blocked)
        cuda_row.addWidget(self.cuda_combo, 1)
        self.viewLayout.addLayout(cuda_row)

        # 国内镜像源选择
        mirror_row = QHBoxLayout()
        mirror_row.addWidget(BodyLabel("下载镜像:", self))
        self.mirror_combo = ComboBox(self)
        for key, info in MIRROR_PROFILES.items():
            self.mirror_combo.addItem(info["label"], userData=key)
        self.mirror_combo.setEnabled(not is_blocked)
        mirror_row.addWidget(self.mirror_combo, 1)
        self.viewLayout.addLayout(mirror_row)

        self.progress_bar = IndeterminateProgressBar(self)
        self.progress_bar.setVisible(False)
        self.viewLayout.addWidget(self.progress_bar)

        self.log_box = PlainTextEdit(self)
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(165)
        if is_blocked:
            self.log_box.setPlaceholderText("当前错误无法通过重新下载 PyTorch 修复，请按上方提示处理或复制诊断信息。")
            if status.torch_import_error or status.installer_error:
                self.log_box.setPlainText(
                    "\n".join(x for x in (status.torch_import_error, status.installer_error) if x)
                )
        elif is_incremental:
            self.log_box.setPlaceholderText("点击「一键补装缺失依赖」将仅补装缺失小包，不会重新下载或覆盖 PyTorch...")
        else:
            self.log_box.setPlaceholderText("点击「一键国内源安装」后将在此显示暂存安装、校验与切换进度...")
        self.viewLayout.addWidget(self.log_box)

        self.target_label = CaptionLabel(f"独立安装路径：{status.target_dir}", self)
        self.viewLayout.addWidget(self.target_label)

        action_row = QHBoxLayout()
        btn_label = "一键补装缺失依赖" if is_incremental else "一键国内源安装"
        if status.error_kind == ERROR_CORRUPTED_TORCH:
            btn_label = "隔离修复并校验"
        self.install_btn = PrimaryPushButton(FluentIcon.DOWNLOAD, btn_label, self)
        self.install_btn.setEnabled(not is_blocked)
        self.install_btn.clicked.connect(self._start_install)

        self.stop_btn = PushButton(FluentIcon.CANCEL, "取消安装", self)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._cancel_install)

        self.open_log_btn = PushButton(FluentIcon.DOCUMENT, "打开日志", self)
        self.open_log_btn.clicked.connect(self._open_log)

        action_row.addWidget(self.install_btn)
        action_row.addWidget(self.stop_btn)
        action_row.addWidget(self.open_log_btn)
        action_row.addStretch()
        self.viewLayout.addLayout(action_row)

        self.yesButton.setText("关闭")
        self.cancelButton.setText("暂不安装（跳过）")
        self.widget.setMinimumWidth(650)

    def _build_title(self, status: AIRuntimeStatus) -> str:
        if status.error_kind == ERROR_PACKAGING_MISSING_MODULE:
            return "检测到程序内置模块缺失（无需重装 PyTorch）"
        if status.error_kind == ERROR_ABI_MISMATCH:
            return "检测到外置 AI 环境 Python 版本不匹配"
        if status.error_kind == ERROR_INSTALLER_UNAVAILABLE:
            return "未找到可用的依赖安装器"
        if status.error_kind == ERROR_DLL_OR_PERMISSION:
            return "检测到 PyTorch 动态库加载或权限异常"
        if status.error_kind == ERROR_CORRUPTED_TORCH:
            return "检测到 PyTorch 环境文件残缺或损坏"
        if self._plan.mode == "incremental_aux":
            return "检测到少量 AI 辅助依赖缺失"
        return "检测到 AI 深度推理环境尚未就绪"

    def _build_description(self, status: AIRuntimeStatus) -> str:
        gpu_desc = (
            f"已检测到显卡：{status.gpu_name}（驱动 {status.driver_version}）"
            if status.gpu_name
            else "未检测到 NVIDIA 独立显卡，推荐安装轻量 CPU 版 PyTorch"
        )
        lines = [gpu_desc]
        if status.diagnostic_hint:
            lines.append(f"诊断建议：{status.diagnostic_hint}")
        if status.missing_builtin_modules:
            lines.append(f"缺失内置模块：{'、'.join(status.missing_builtin_modules)}")
        if status.missing_packages:
            lines.append(f"缺失依赖：{'、'.join(status.missing_packages)}")
        if status.broken_packages:
            lines.append(f"异常/损坏依赖：{'、'.join(status.broken_packages)}")
        if status.cascading_packages:
            lines.append(f"连带受影响（待核心修复后自动恢复）：{'、'.join(status.cascading_packages)}")
        if status.torch_import_error:
            lines.append(f"详情：{status.torch_import_error}")
        if not status.installer_available and status.installer_error:
            lines.append(f"安装器状态：{status.installer_error}")
        lines.append(f"执行计划：{self._plan.summary}")
        lines.append("提示：视差版 3D、左右眼合并与视频裁切无需此环境，可直接跳过使用。")
        return "\n".join(lines)

    def _start_install(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        cuda_tag = self.cuda_combo.currentData() or "cpu"
        mirror_key = self.mirror_combo.currentData() or "nju"

        self.install_btn.setEnabled(False)
        self.cuda_combo.setEnabled(False)
        self.mirror_combo.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.start()
        self.log_box.clear()
        self.log_box.appendPlainText(f"准备执行：{self._plan.summary}")

        self._cleaned_up = False
        self._pending_result = None
        self._close_after_finish = False
        self._pending_done_result = None
        self._worker = AIRuntimeInstallerWorker(
            cuda_tag=cuda_tag,
            mirror_key=mirror_key,
            target_dir=self._status.target_dir,
            status=self._status,
            parent=self,
        )
        self._worker.log_line.connect(self._append_log)
        self._worker.finished_signal.connect(self._on_result)
        self._worker.finished.connect(self._on_thread_finished)
        self._worker.start()

    def _cancel_install(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.stop_btn.setEnabled(False)
            self._append_log("正在中止安装并清理暂存目录（保留原有环境）...")
            self._worker.stop()

    def _open_log(self) -> None:
        target = self._log_file_path
        if not target and self._worker is not None:
            target = self._worker.log_file_path
        if not target or not os.path.exists(target):
            target = get_ai_install_logs_dir()
            os.makedirs(target, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(target))

    def _append_log(self, text: str) -> None:
        if not self._cleaned_up:
            self.log_box.appendPlainText(text)

    def _on_result(self, ok: bool, message: str) -> None:
        """仅缓存业务结果；关闭弹窗、允许重试或重启必须等待 QThread.finished 确认线程真正退出。"""
        if self._cleaned_up:
            return
        self._pending_result = (ok, message)
        if self._worker is not None and self._worker.log_file_path:
            self._log_file_path = self._worker.log_file_path
        if not self._close_after_finish:
            self._append_log(f"\n[{'成功' if ok else '提示'}] {message}")
            if self._worker is not None and self._worker.isRunning():
                self.stop_btn.setEnabled(False)
                self._append_log("正在等待后台清理与锁释放完成...")

    def _on_finished(self, ok: bool, message: str) -> None:
        """兼容入口：记录业务结果；若线程已退出则立即收口，否则等待 QThread.finished。"""
        self._on_result(ok, message)
        if self._worker is None or not self._worker.isRunning():
            self._on_thread_finished()

    def _on_thread_finished(self) -> None:
        """仅在 QThread.finished（run() 及 finally 清理/锁释放/日志关闭全部完成）后执行收口。"""
        if self._cleaned_up:
            return
        result = self._pending_result
        self._pending_result = None
        worker = self._worker

        self.progress_bar.stop()
        self.progress_bar.setVisible(False)
        self.stop_btn.setEnabled(False)
        if worker is not None and worker.log_file_path:
            self._log_file_path = worker.log_file_path

        ok = bool(result[0]) if result is not None else False
        if self._close_after_finish:
            if ok:
                self.install_succeeded = True
                self.requires_restart = bool(worker is not None and worker.needs_restart)
            pending = self._pending_done_result
            self._pending_done_result = None
            self._close_after_finish = False
            self._disconnect_worker()
            if pending is not None:
                super().done(pending)
            else:
                super().close()
            return

        if result is None:
            self._append_log("\n[提示] 后台安装线程已退出，未收到明确结果，请查看日志后重试。")

        is_blocked = self._plan.mode == "blocked" or not self._status.installer_available
        if not ok and not is_blocked:
            self.install_btn.setText("重试安装")
            self.install_btn.setEnabled(True)
            self.cuda_combo.setEnabled(self._plan.mode != "incremental_aux")
            self.mirror_combo.setEnabled(True)
        else:
            self.install_btn.setEnabled(False)
        self.yesButton.setEnabled(True)
        self.cancelButton.setEnabled(True)

        if self._log_file_path:
            self._append_log(f"安装日志已保存：{self._log_file_path}")

        if ok:
            self.install_succeeded = True
            self.requires_restart = bool(worker is not None and worker.needs_restart)
            if self.requires_restart:
                self.target_label.setText(f"新隔离安装路径（待重启生效）：{worker.actual_install_dir}")
                self.yesButton.setText("立即重启 Bare3D")
                try:
                    self.yesButton.clicked.disconnect()
                except (TypeError, RuntimeError):
                    pass
                self.yesButton.clicked.connect(self._restart_app)
            else:
                self.yesButton.setText("完成并进入软件")

    def _restart_app(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._request_cancel_and_defer_close(done_result=None)
            return
        self._disconnect_worker()
        if getattr(sys, "frozen", False) or "__compiled__" in globals():
            subprocess.Popen([sys.executable, *sys.argv[1:]])
        else:
            subprocess.Popen([sys.executable, *sys.argv])
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def _disconnect_worker(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        if self._worker is not None:
            if self._worker.log_file_path:
                self._log_file_path = self._worker.log_file_path
            for sig, slot in (
                (self._worker.log_line, self._append_log),
                (self._worker.finished_signal, self._on_result),
                (self._worker.finished, self._on_thread_finished),
            ):
                try:
                    sig.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass

    def _request_cancel_and_defer_close(self, done_result: Optional[int] = None) -> None:
        self._close_after_finish = True
        self._pending_done_result = done_result
        self.install_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.yesButton.setEnabled(False)
        self.cancelButton.setEnabled(False)
        self._append_log("正在取消安装并等待后台任务安全退出，请稍候...")
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop()

    def _cleanup(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            # 绝不强行销毁仍在运行的 QThread；先请求停止并保持连接直至退出
            self._worker.stop()
            return
        self._disconnect_worker()

    def done(self, r: int) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._request_cancel_and_defer_close(done_result=r)
            return
        self._disconnect_worker()
        super().done(r)

    def closeEvent(self, e) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._request_cancel_and_defer_close(done_result=None)
            e.ignore()
            return
        self._disconnect_worker()
        super().closeEvent(e)
