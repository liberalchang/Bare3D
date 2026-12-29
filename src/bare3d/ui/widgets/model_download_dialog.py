"""深度估计模型一键下载弹窗（基于 PySide6-Fluent-Widgets-Liber）。"""

from __future__ import annotations

import os
import time
import urllib.request
from typing import Dict, List, Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QHBoxLayout
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ComboBox,
    FluentIcon,
    LineEdit,
    MessageBoxBase,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SubtitleLabel,
)

# 预置主流开源深度模型（Apache-2.0，HuggingFace 官方仓库）
DEPTH_MODEL_CATALOG: List[Dict[str, str]] = [
    {
        "repo_id": "depth-anything/Video-Depth-Anything-Small",
        "filename": "video_depth_anything_vits.pth",
        "label": "[VDA 时序] video_depth_anything_vits（约 111 MB · 视频防闪烁推荐主力）",
    },
    {
        "repo_id": "depth-anything/Depth-Anything-V2-Small",
        "filename": "depth_anything_v2_vits.pth",
        "label": "[DA-V2] depth_anything_v2_vits（约 95 MB · 轻量高速单帧深度）",
    },
]

DEFAULT_HF_ENDPOINT = "https://huggingface.co"


class ModelDownloadWorker(QThread):
    """流式下载模型权重，支持进度、下载速度、自定义镜像端点与安全取消。"""

    progress_changed = Signal(int, str)  # percent (0..100), status text
    finished_signal = Signal(bool, str)

    def __init__(
        self,
        model_info: Dict[str, str],
        models_dir: str,
        endpoint: str = DEFAULT_HF_ENDPOINT,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_info = model_info
        self.models_dir = models_dir
        self.endpoint = (endpoint or DEFAULT_HF_ENDPOINT).strip().rstrip("/")
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _download_from(self, url: str, part_path: str) -> None:
        req = urllib.request.Request(url, headers={"User-Agent": "Bare3D/2.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            t0 = time.monotonic()
            last_emit = 0.0
            with open(part_path, "wb") as f:
                while not self._cancelled:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if now - last_emit >= 0.15 or (total > 0 and downloaded >= total):
                        last_emit = now
                        elapsed = max(0.01, now - t0)
                        speed_mb = (downloaded / (1024 * 1024)) / elapsed
                        done_mb = downloaded / (1024 * 1024)
                        if total > 0:
                            tot_mb = total / (1024 * 1024)
                            pct = min(99, int(downloaded * 100 / total))
                            self.progress_changed.emit(
                                pct, f"已下载 {done_mb:.1f} / {tot_mb:.1f} MB ({speed_mb:.1f} MB/s)"
                            )
                        else:
                            self.progress_changed.emit(0, f"已下载 {done_mb:.1f} MB ({speed_mb:.1f} MB/s)")

    def run(self) -> None:
        os.makedirs(self.models_dir, exist_ok=True)
        repo_id = self.model_info["repo_id"]
        filename = self.model_info["filename"]
        final_path = os.path.join(self.models_dir, filename)
        part_path = final_path + ".part"

        endpoints = [self.endpoint]
        if self.endpoint != DEFAULT_HF_ENDPOINT:
            endpoints.append(DEFAULT_HF_ENDPOINT)

        last_err = ""
        for idx, base in enumerate(endpoints):
            if self._cancelled:
                break
            url = f"{base}/{repo_id}/resolve/main/{filename}"
            self.progress_changed.emit(0, f"正在连接 {base} ...")
            try:
                self._download_from(url, part_path)
                if self._cancelled:
                    break
                if os.path.exists(final_path):
                    os.remove(final_path)
                os.replace(part_path, final_path)
                self.progress_changed.emit(100, f"下载完成：{filename}")
                self.finished_signal.emit(True, f"模型已保存至 {final_path}")
                return
            except Exception as exc:
                last_err = str(exc)
                if os.path.exists(part_path):
                    try:
                        os.remove(part_path)
                    except OSError:
                        pass
                if idx + 1 < len(endpoints) and not self._cancelled:
                    self.progress_changed.emit(0, "当前端点连接失败，正在切换官方源重试...")

        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        if self._cancelled:
            self.finished_signal.emit(False, "已取消下载")
        else:
            self.finished_signal.emit(False, f"模型下载失败：{last_err}")


class ModelDownloadDialog(MessageBoxBase):
    """原生 Fluent 深度模型一键下载对话框。"""

    def __init__(self, models_dir: str, parent=None) -> None:
        super().__init__(parent)
        self.models_dir = models_dir
        self._worker: Optional[ModelDownloadWorker] = None
        self._cleaned_up = False
        self.downloaded_any = False

        self.titleLabel = SubtitleLabel("下载 AI 深度估计模型", self)
        self.viewLayout.addWidget(self.titleLabel)

        self.dir_label = CaptionLabel(f"保存目录：{models_dir}", self)
        self.viewLayout.addWidget(self.dir_label)

        row1 = QHBoxLayout()
        row1.addWidget(BodyLabel("选择模型:", self))
        self.model_combo = ComboBox(self)
        for item in DEPTH_MODEL_CATALOG:
            exists = os.path.isfile(os.path.join(models_dir, item["filename"]))
            suffix = "（已下载）" if exists else ""
            self.model_combo.addItem(f"{item['label']}{suffix}")
        row1.addWidget(self.model_combo, 1)
        self.viewLayout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(BodyLabel("下载端点:", self))
        self.endpoint_edit = LineEdit(self)
        self.endpoint_edit.setText(os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT))
        self.endpoint_edit.setPlaceholderText("默认 https://huggingface.co，国内网络可改为镜像端点")
        row2.addWidget(self.endpoint_edit, 1)
        self.viewLayout.addLayout(row2)

        self.progress_bar = ProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.viewLayout.addWidget(self.progress_bar)

        self.status_label = CaptionLabel("选择模型后点击「开始下载」，完成后自动刷新模型列表。", self)
        self.viewLayout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        self.download_btn = PrimaryPushButton(FluentIcon.DOWNLOAD, "开始下载", self)
        self.download_btn.clicked.connect(self._start_download)
        self.cancel_dl_btn = PushButton(FluentIcon.CANCEL, "取消下载", self)
        self.cancel_dl_btn.setEnabled(False)
        self.cancel_dl_btn.clicked.connect(self._cancel_download)
        btn_row.addWidget(self.download_btn)
        btn_row.addWidget(self.cancel_dl_btn)
        btn_row.addStretch()
        self.viewLayout.addLayout(btn_row)

        self.yesButton.setText("关闭")
        self.cancelButton.hide()
        self.widget.setMinimumWidth(600)

    def _start_download(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        idx = self.model_combo.currentIndex()
        info = DEPTH_MODEL_CATALOG[idx] if 0 <= idx < len(DEPTH_MODEL_CATALOG) else DEPTH_MODEL_CATALOG[0]
        endpoint = self.endpoint_edit.text().strip() or DEFAULT_HF_ENDPOINT

        self.download_btn.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.endpoint_edit.setEnabled(False)
        self.cancel_dl_btn.setEnabled(True)
        self.progress_bar.setValue(0)

        self._worker = ModelDownloadWorker(info, self.models_dir, endpoint=endpoint, parent=self)
        self._worker.progress_changed.connect(self._on_progress)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()

    def _cancel_download(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.cancel_dl_btn.setEnabled(False)
            self.status_label.setText("正在取消下载...")
            self._worker.cancel()

    def _on_progress(self, pct: int, text: str) -> None:
        if not self._cleaned_up:
            self.progress_bar.setValue(pct)
            self.status_label.setText(text)

    def _on_finished(self, ok: bool, msg: str) -> None:
        if self._cleaned_up:
            return
        self.download_btn.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.endpoint_edit.setEnabled(True)
        self.cancel_dl_btn.setEnabled(False)
        self.status_label.setText(msg)
        if ok:
            self.downloaded_any = True
            self.progress_bar.setValue(100)
            self._refresh_combo_labels()

    def _refresh_combo_labels(self) -> None:
        cur = self.model_combo.currentIndex()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for item in DEPTH_MODEL_CATALOG:
            exists = os.path.isfile(os.path.join(self.models_dir, item["filename"]))
            suffix = "（已下载）" if exists else ""
            self.model_combo.addItem(f"{item['label']}{suffix}")
        self.model_combo.setCurrentIndex(max(0, cur))
        self.model_combo.blockSignals(False)

    def _cleanup(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        if self._worker is not None:
            try:
                self._worker.progress_changed.disconnect(self._on_progress)
            except (TypeError, RuntimeError):
                pass
            try:
                self._worker.finished_signal.disconnect(self._on_finished)
            except (TypeError, RuntimeError):
                pass
            if self._worker.isRunning():
                self._worker.cancel()
                self._worker.wait(2500)

    def done(self, r: int) -> None:
        self._cleanup()
        super().done(r)

    def closeEvent(self, e) -> None:
        self._cleanup()
        super().closeEvent(e)
