"""Bare3D 原生 Fluent 在线更新弹窗（版本日志、镜像加速前缀、下载进度与静默升级重启）。"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QHBoxLayout
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    FluentIcon,
    LineEdit,
    MessageBoxBase,
    PlainTextEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SubtitleLabel,
)

from bare3d import __version__
from bare3d.config import ConfigManager
from bare3d.core.updater import (
    ReleaseInfo,
    UpdateDownloadWorker,
    launch_silent_inno_installer,
)


class UpdateDialog(MessageBoxBase):
    """发现新版本时的原生 Fluent 在线升级对话框。"""

    def __init__(self, release: ReleaseInfo, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.release = release
        self.config_manager = config_manager
        self._worker: Optional[UpdateDownloadWorker] = None
        self._downloaded_path: str = ""
        self._cleaned_up = False

        self.titleLabel = SubtitleLabel(f"发现新版本：{release.tag_name}", self)
        self.viewLayout.addWidget(self.titleLabel)

        size_str = f" · 安装包约 {release.asset_size / (1024 * 1024):.1f} MB" if release.asset_size > 0 else ""
        self.meta_label = BodyLabel(
            f"当前版本：v{__version__}  →  最新版本：{release.tag_name}{size_str}\n"
            "升级仅覆盖主程序，已下载的 AI 依赖与模型权重将自动保留。",
            self,
        )
        self.meta_label.setWordWrap(True)
        self.viewLayout.addWidget(self.meta_label)

        self.notes_box = PlainTextEdit(self)
        self.notes_box.setReadOnly(True)
        self.notes_box.setMaximumHeight(160)
        self.notes_box.setPlainText(release.notes or "暂无更新说明。")
        self.viewLayout.addWidget(self.notes_box)

        mirror_row = QHBoxLayout()
        mirror_row.addWidget(BodyLabel("加速前缀:", self))
        self.mirror_edit = LineEdit(self)
        self.mirror_edit.setText(self.config_manager.config.update_mirror_prefix)
        self.mirror_edit.setPlaceholderText("留空直连 GitHub；可填镜像前缀（如 https://镜像域名/）")
        mirror_row.addWidget(self.mirror_edit, 1)
        self.viewLayout.addLayout(mirror_row)

        self.progress_bar = ProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.viewLayout.addWidget(self.progress_bar)

        self.status_label = CaptionLabel(
            f"目标安装包：{release.asset_name or '未检测到 .exe 安装包（可点击打开发布页手动下载）'}",
            self,
        )
        self.viewLayout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        self.download_btn = PrimaryPushButton(FluentIcon.DOWNLOAD, "立即下载并升级", self)
        self.download_btn.setEnabled(bool(release.download_url))
        self.download_btn.clicked.connect(self._on_download_or_install)
        self.cancel_dl_btn = PushButton(FluentIcon.CANCEL, "取消下载", self)
        self.cancel_dl_btn.setEnabled(False)
        self.cancel_dl_btn.clicked.connect(self._cancel_download)
        self.open_page_btn = PushButton(FluentIcon.LINK, "打开发布页", self)
        self.open_page_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.release.html_url)))
        btn_row.addWidget(self.download_btn)
        btn_row.addWidget(self.cancel_dl_btn)
        btn_row.addWidget(self.open_page_btn)
        btn_row.addStretch()
        self.viewLayout.addLayout(btn_row)

        self.yesButton.setText("稍后再说")
        self.cancelButton.hide()
        self.widget.setMinimumWidth(620)

    def _on_download_or_install(self) -> None:
        if self._downloaded_path:
            self._launch_install_and_quit()
            return
        if self._worker is not None and self._worker.isRunning():
            return

        mirror = self.mirror_edit.text().strip()
        self.config_manager.config.update_mirror_prefix = mirror
        self.config_manager.save()

        self.download_btn.setEnabled(False)
        self.mirror_edit.setEnabled(False)
        self.cancel_dl_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        self._worker = UpdateDownloadWorker(self.release, mirror_prefix=mirror, parent=self)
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

    def _on_finished(self, ok: bool, payload: str) -> None:
        if self._cleaned_up:
            return
        self.cancel_dl_btn.setEnabled(False)
        if ok:
            self._downloaded_path = payload
            self.progress_bar.setValue(100)
            self.status_label.setText("安装包已就绪，正在启动静默覆盖升级并自动重启...")
            self.download_btn.setText("立即静默升级并重启")
            self.download_btn.setEnabled(True)
            self._launch_install_and_quit()
        else:
            self.download_btn.setEnabled(True)
            self.mirror_edit.setEnabled(True)
            self.status_label.setText(payload)

    def _launch_install_and_quit(self) -> None:
        try:
            if launch_silent_inno_installer(self._downloaded_path):
                self.accept()
                app = QApplication.instance()
                if app is not None:
                    app.quit()
            else:
                self.status_label.setText("启动安装程序失败，请手动运行已下载的安装包")
        except Exception as exc:
            self.status_label.setText(f"启动静默升级失败：{exc}")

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
