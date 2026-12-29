"""首次启动 / 缺失 AI 依赖时的原生 Fluent 环境检测与国内源一键安装弹窗。"""

from __future__ import annotations

import subprocess
import sys
from typing import Optional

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
    MIRROR_PROFILES,
)

CUDA_TAG_OPTIONS = [
    ("cu126", "NVIDIA CUDA 12.6（驱动 ≥ 560 · 推荐）"),
    ("cu124", "NVIDIA CUDA 12.4（驱动 ≥ 550 · 稳定）"),
    ("cu121", "NVIDIA CUDA 12.1（驱动 ≥ 530 · 兼容性佳）"),
    ("cu118", "NVIDIA CUDA 11.8（驱动 ≥ 520 · 老驱动兼容）"),
    ("cpu", "仅 CPU 运行（无 NVIDIA 显卡 · 体积最小约 200MB）"),
]


class AIRuntimeSetupDialog(MessageBoxBase):
    """原生 Fluent AI 环境引导安装对话框（支持自动显卡匹配与国内镜像源）。"""

    def __init__(self, status: AIRuntimeStatus, parent=None) -> None:
        super().__init__(parent)
        self._status = status
        self._worker: Optional[AIRuntimeInstallerWorker] = None
        self._cleaned_up = False
        self.install_succeeded = False

        self.titleLabel = SubtitleLabel("检测到 AI 深度推理环境尚未就绪", self)
        self.viewLayout.addWidget(self.titleLabel)

        gpu_desc = (
            f"已检测到显卡：{status.gpu_name}（驱动 {status.driver_version}）"
            if status.gpu_name
            else "未检测到 NVIDIA 独立显卡，推荐安装轻量 CPU 版 PyTorch"
        )
        missing_str = "、".join(status.missing_packages) if status.missing_packages else "无"
        err_line = f"\n导入诊断：{status.torch_import_error}" if status.torch_import_error else ""
        self.desc_label = BodyLabel(
            f"{gpu_desc}\n当前缺失或加载异常的依赖：{missing_str}{err_line}\n"
            "提示：视差版 3D、左右眼合并与视频裁切无需此环境，可直接跳过使用。",
            self,
        )
        self.desc_label.setWordWrap(True)
        self.viewLayout.addWidget(self.desc_label)

        # PyTorch 版本选择
        cuda_row = QHBoxLayout()
        cuda_row.addWidget(BodyLabel("计算后端:", self))
        self.cuda_combo = ComboBox(self)
        for tag, label in CUDA_TAG_OPTIONS:
            self.cuda_combo.addItem(label, userData=tag)
        rec_idx = self.cuda_combo.findData(status.recommended_cuda_tag)
        self.cuda_combo.setCurrentIndex(rec_idx if rec_idx >= 0 else len(CUDA_TAG_OPTIONS) - 1)
        cuda_row.addWidget(self.cuda_combo, 1)
        self.viewLayout.addLayout(cuda_row)

        # 国内镜像源选择
        mirror_row = QHBoxLayout()
        mirror_row.addWidget(BodyLabel("下载镜像:", self))
        self.mirror_combo = ComboBox(self)
        for key, info in MIRROR_PROFILES.items():
            self.mirror_combo.addItem(info["label"], userData=key)
        mirror_row.addWidget(self.mirror_combo, 1)
        self.viewLayout.addLayout(mirror_row)

        self.progress_bar = IndeterminateProgressBar(self)
        self.progress_bar.setVisible(False)
        self.viewLayout.addWidget(self.progress_bar)

        self.log_box = PlainTextEdit(self)
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(160)
        self.log_box.setPlaceholderText("点击「一键安装」后将在此显示国内源实时下载与安装进度...")
        self.viewLayout.addWidget(self.log_box)

        self.target_label = CaptionLabel(f"独立安装路径：{status.target_dir}", self)
        self.viewLayout.addWidget(self.target_label)

        action_row = QHBoxLayout()
        self.install_btn = PrimaryPushButton(FluentIcon.DOWNLOAD, "一键国内源安装", self)
        self.install_btn.clicked.connect(self._start_install)
        self.stop_btn = PushButton(FluentIcon.CANCEL, "取消安装", self)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._cancel_install)
        action_row.addWidget(self.install_btn)
        action_row.addWidget(self.stop_btn)
        action_row.addStretch()
        self.viewLayout.addLayout(action_row)

        self.yesButton.setText("关闭")
        self.cancelButton.setText("暂不安装")
        self.widget.setMinimumWidth(620)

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
        self.log_box.appendPlainText(f"准备安装 PyTorch ({cuda_tag}) 与深度推理依赖...")

        self._worker = AIRuntimeInstallerWorker(
            cuda_tag=cuda_tag,
            mirror_key=mirror_key,
            target_dir=self._status.target_dir,
            parent=self,
        )
        self._worker.log_line.connect(self._append_log)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()

    def _cancel_install(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.stop_btn.setEnabled(False)
            self._append_log("正在中止安装进程...")
            self._worker.stop()

    def _append_log(self, text: str) -> None:
        if not self._cleaned_up:
            self.log_box.appendPlainText(text)

    def _on_finished(self, ok: bool, message: str) -> None:
        if self._cleaned_up:
            return
        self.progress_bar.stop()
        self.progress_bar.setVisible(False)
        self.stop_btn.setEnabled(False)
        self.install_btn.setEnabled(not ok)
        self.cuda_combo.setEnabled(not ok)
        self.mirror_combo.setEnabled(not ok)
        self._append_log(f"\n[{'成功' if ok else '提示'}] {message}")
        if ok:
            self.install_succeeded = True
            if self._worker is not None and self._worker.needs_restart:
                self.target_label.setText(f"新隔离安装路径：{self._worker.actual_install_dir}")
                self.yesButton.setText("立即重启 Bare3D")
                try:
                    self.yesButton.clicked.disconnect()
                except (TypeError, RuntimeError):
                    pass
                self.yesButton.clicked.connect(self._restart_app)
            else:
                self.yesButton.setText("完成并进入软件")

    def _restart_app(self) -> None:
        self._cleanup()
        if getattr(sys, "frozen", False) or "__compiled__" in globals():
            subprocess.Popen([sys.executable, *sys.argv[1:]])
        else:
            subprocess.Popen([sys.executable, *sys.argv])
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def _cleanup(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        if self._worker is not None:
            try:
                self._worker.log_line.disconnect(self._append_log)
            except (TypeError, RuntimeError):
                pass
            try:
                self._worker.finished_signal.disconnect(self._on_finished)
            except (TypeError, RuntimeError):
                pass
            if self._worker.isRunning():
                self._worker.stop()
                self._worker.wait(2500)

    def done(self, r: int) -> None:
        self._cleanup()
        super().done(r)

    def closeEvent(self, e) -> None:
        self._cleanup()
        super().closeEvent(e)
