"""系统设置与硬件加速配置页（采用 Fluent SettingCardGroup 标准设置区域，独立硬件检测板块）。"""

from __future__ import annotations

import multiprocessing
import os
from typing import Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QSizePolicy, QWidget
from fluentkit import (
    BodyLabel,
    ComboBox,
    ExpandLayout,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBoxBase,
    PrimaryPushSettingCard,
    PushButton,
    PushSettingCard,
    ScrollArea,
    SettingCard,
    SettingCardGroup,
    SpinBox,
    SubtitleLabel,
    SwitchButton,
    Theme,
    TitleLabel,
    setTheme,
)

from fluentkit.components.widgets.switch_button import IndicatorPosition

from bare3d import __version__
from bare3d.config import ConfigManager
from bare3d.core import GpuDiagnosticsWorker, HardwareCheckWorker, HardwareReport
from bare3d.core.updater import DEFAULT_GITHUB_REPO, UpdateCheckWorker
from bare3d.ui.dialog_utils import native_dialog_parent
from bare3d.ui.widgets import GpuInfoDialog
from bare3d.ui.widgets.update_dialog import UpdateDialog

PARALLAX_HW_LABELS = {
    "cpu": "CPU (libx264 · 兼容性最佳)",
    "nvidia": "NVIDIA GPU (h264_nvenc)",
    "amd": "AMD GPU (h264_amf)",
    "qsv": "Intel Quick Sync (h264_qsv)",
}


class _MultilinePushCardMixin:
    """让 PushSettingCard / PrimaryPushSettingCard 支持副标题自动换行与高度自适应。"""

    def _enable_multiline_content(self) -> None:
        self.contentLabel.setWordWrap(True)
        self.contentLabel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.vBoxLayout.removeWidget(self.contentLabel)
        self.vBoxLayout.addWidget(self.contentLabel)
        # 让中间文本区占满图标与右侧按钮之间的可用宽度
        self.hBoxLayout.setStretch(2, 1)
        self.hBoxLayout.setStretch(4, 0)
        self._adjust_card_height()

    def setContent(self, content: str) -> None:
        super().setContent(content)
        self.setToolTip(content or "")
        self._adjust_card_height()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._adjust_card_height()

    def _adjust_card_height(self) -> None:
        if not self.contentLabel.isVisible():
            target_h = 50
        else:
            btn_w = self.button.sizeHint().width() if hasattr(self, "button") else 120
            avail_w = max(240, self.width() - btn_w - 96)
            title_h = self.titleLabel.sizeHint().height()
            content_h = self.contentLabel.heightForWidth(avail_w)
            target_h = max(70, title_h + content_h + 26)
        if self.height() != target_h:
            self.setFixedHeight(target_h)
            parent = self.parentWidget()
            if parent is not None and hasattr(parent, "adjustSize"):
                parent.adjustSize()


class WrapPushSettingCard(_MultilinePushCardMixin, PushSettingCard):
    """支持多行自动换行的 PushSettingCard。"""

    def __init__(self, text: str, icon, title: str, content: str = None, parent=None) -> None:
        super().__init__(text, icon, title, content, parent)
        self._enable_multiline_content()


class WrapPrimaryPushSettingCard(_MultilinePushCardMixin, PrimaryPushSettingCard):
    """支持多行自动换行的 PrimaryPushSettingCard。"""

    def __init__(self, text: str, icon, title: str, content: str = None, parent=None) -> None:
        super().__init__(text, icon, title, content, parent)
        self._enable_multiline_content()


class ComboSettingCard(SettingCard):
    """带右侧 Fluent ComboBox 的标准 SettingCard。"""

    def __init__(self, icon, title: str, content: str = "", min_width: int = 240, parent=None) -> None:
        super().__init__(icon, title, content, parent)
        self.comboBox = ComboBox(self)
        self.comboBox.setMinimumWidth(min_width)
        self.hBoxLayout.addWidget(self.comboBox, 0, Qt.AlignRight)
        self.hBoxLayout.addSpacing(16)


class SwitchSettingRowCard(SettingCard):
    """带右侧 Fluent SwitchButton 的标准 SettingCard。"""

    checkedChanged = Signal(bool)

    def __init__(self, icon, title: str, content: str = "", parent=None) -> None:
        super().__init__(icon, title, content, parent)
        self.switchButton = SwitchButton("关闭", self, IndicatorPosition.RIGHT)
        self.switchButton.setOnText("启用")
        self.switchButton.setOffText("关闭")
        self.switchButton.checkedChanged.connect(self.checkedChanged.emit)
        self.hBoxLayout.addWidget(self.switchButton, 0, Qt.AlignRight)
        self.hBoxLayout.addSpacing(16)

    def isChecked(self) -> bool:
        return self.switchButton.isChecked()

    def setChecked(self, is_checked: bool) -> None:
        self.switchButton.setChecked(is_checked)


class SpinSettingCard(SettingCard):
    """带右侧 Fluent SpinBox 的标准 SettingCard。"""

    valueChanged = Signal(int)

    def __init__(
        self,
        icon,
        title: str,
        content: str = "",
        minimum: int = 1,
        maximum: int = 16,
        suffix: str = "",
        parent=None,
    ) -> None:
        super().__init__(icon, title, content, parent)
        self.spinBox = SpinBox(self)
        self.spinBox.setRange(minimum, maximum)
        if suffix:
            self.spinBox.setSuffix(suffix)
        self.spinBox.setMinimumWidth(140)
        self.spinBox.valueChanged.connect(self.valueChanged.emit)
        self.hBoxLayout.addWidget(self.spinBox, 0, Qt.AlignRight)
        self.hBoxLayout.addSpacing(16)

    def value(self) -> int:
        return self.spinBox.value()

    def setValue(self, value: int) -> None:
        self.spinBox.setValue(value)


class FolderActionSettingCard(SettingCard):
    """带「更改目录」和「打开目录」双按钮的标准 SettingCard。"""

    chooseClicked = Signal()
    openClicked = Signal()

    def __init__(self, icon, title: str, content: str = "", parent=None) -> None:
        super().__init__(icon, title, content, parent)
        self.chooseButton = PushButton(FluentIcon.FOLDER, "更改目录", self)
        self.openButton = PushButton(FluentIcon.LINK, "打开目录", self)
        self.chooseButton.clicked.connect(self.chooseClicked.emit)
        self.openButton.clicked.connect(self.openClicked.emit)

        self.hBoxLayout.addWidget(self.chooseButton, 0, Qt.AlignRight)
        self.hBoxLayout.addSpacing(8)
        self.hBoxLayout.addWidget(self.openButton, 0, Qt.AlignRight)
        self.hBoxLayout.addSpacing(16)


class UpdateSourceDialog(MessageBoxBase):
    """配置 GitHub 仓库与下载加速前缀的原生 Fluent 弹窗。"""

    def __init__(self, repo: str, mirror_prefix: str, parent=None) -> None:
        super().__init__(parent)
        self.titleLabel = SubtitleLabel("配置在线更新源", self)
        self.viewLayout.addWidget(self.titleLabel)

        self.viewLayout.addWidget(BodyLabel("GitHub 仓库 (owner/repo):", self))
        self.repo_edit = LineEdit(self)
        self.repo_edit.setText(repo or DEFAULT_GITHUB_REPO)
        self.repo_edit.setPlaceholderText(DEFAULT_GITHUB_REPO)
        self.viewLayout.addWidget(self.repo_edit)

        self.viewLayout.addWidget(BodyLabel("安装包下载加速前缀（可选，留空直连 GitHub）:", self))
        self.mirror_edit = LineEdit(self)
        self.mirror_edit.setText(mirror_prefix)
        self.mirror_edit.setPlaceholderText("例如 https://你的镜像域名/")
        self.viewLayout.addWidget(self.mirror_edit)

        self.yesButton.setText("保存")
        self.cancelButton.setText("取消")
        self.widget.setMinimumWidth(460)

    def values(self) -> tuple[str, str]:
        repo = self.repo_edit.text().strip() or DEFAULT_GITHUB_REPO
        mirror = self.mirror_edit.text().strip()
        return repo, mirror


class SettingsView(ScrollArea):
    """使用 Fluent SettingCardGroup 与 ExpandLayout 构建的系统设置页。"""

    log_emitted = Signal(str)
    hardware_report_ready = Signal(object)  # HardwareReport
    parallax_accel_changed = Signal(str)
    models_dir_changed = Signal()

    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("settingsView")
        self.config_manager = config_manager
        self.hw_worker: Optional[HardwareCheckWorker] = None
        self.diag_worker: Optional[GpuDiagnosticsWorker] = None
        self.update_worker: Optional[UpdateCheckWorker] = None
        self._ffmpeg_path: str = ""
        self._models_dir: str = ""
        self._loading_config: bool = False
        self._hw_options_ready: bool = False

        self._init_ui()
        self._load_from_config()
        self.enableTransparentBackground()

    def _init_ui(self) -> None:
        self.scrollWidget = QWidget(self)
        self.expandLayout = ExpandLayout(self.scrollWidget)
        self.expandLayout.setSpacing(28)
        self.expandLayout.setContentsMargins(36, 20, 36, 36)

        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidget(self.scrollWidget)
        self.setWidgetResizable(True)

        self.titleLabel = TitleLabel("系统设置与硬件配置", self.scrollWidget)
        self.expandLayout.addWidget(self.titleLabel)

        # ==================== 板块 1：硬件检测与优化（独立板块） ====================
        self.hwDetectGroup = SettingCardGroup("硬件检测与优化", self.scrollWidget)

        self.optimizeHwCard = WrapPrimaryPushSettingCard(
            "一键检测并应用",
            FluentIcon.IOT,
            "一键检测并应用主机最优配置",
            "点击自动探测当前主机 GPU、FFmpeg 与 PyTorch CUDA，并应用推荐加速方案",
            self.hwDetectGroup,
        )
        self.optimizeHwCard.clicked.connect(lambda: self.trigger_hardware_scan(auto_apply=True))

        self.scanHwCard = WrapPushSettingCard(
            "仅扫描硬件",
            FluentIcon.SEARCH,
            "刷新主机硬件能力列表",
            "重新检测可用编码器、解码加速与 CUDA 设备，不覆盖当前手动选项",
            self.hwDetectGroup,
        )
        self.scanHwCard.clicked.connect(lambda: self.trigger_hardware_scan(auto_apply=False))

        self.gpuDiagCard = PushSettingCard(
            "查看诊断报告",
            FluentIcon.INFO,
            "GPU 与 FFmpeg 兼容性诊断",
            "后台采集显卡型号、h264_nvenc / amf / qsv 编码器及 PyTorch CUDA 详情",
            self.hwDetectGroup,
        )
        self.gpuDiagCard.clicked.connect(self._show_gpu_diagnostics)

        self.hwDetectGroup.addSettingCards([
            self.optimizeHwCard,
            self.scanHwCard,
            self.gpuDiagCard,
        ])
        self.expandLayout.addWidget(self.hwDetectGroup)

        # ==================== 板块 2：各引擎硬件加速配置 ====================
        self.accelGroup = SettingCardGroup("各引擎硬件加速", self.scrollWidget)

        self.parallaxAccelCard = ComboSettingCard(
            FluentIcon.VIDEO,
            "视差版视频编码加速",
            "控制视差版合成输出时使用的 H.264 硬件编码器",
            min_width=250,
            parent=self.accelGroup,
        )
        self.parallax_accel_combo = self.parallaxAccelCard.comboBox
        self.parallax_accel_combo.addItem(PARALLAX_HW_LABELS["cpu"], userData="cpu")
        self.parallax_accel_combo.currentIndexChanged.connect(self._on_parallax_accel_changed)

        self.ffmpegAccelCard = ComboSettingCard(
            FluentIcon.SPEED_HIGH,
            "FFmpeg 通用解码与滤镜加速",
            "用于视频抽帧、转码及滤镜管线的硬件加速后端",
            min_width=250,
            parent=self.accelGroup,
        )
        self.ffmpeg_accel_combo = self.ffmpegAccelCard.comboBox
        self.ffmpeg_accel_combo.addItem("cpu", userData="cpu")
        self.ffmpeg_accel_combo.currentIndexChanged.connect(self._save_config)

        self.depthAccelCard = ComboSettingCard(
            FluentIcon.ROBOT,
            "深度图 AI 推理设备",
            "指定 MiDaS / DPT 深度估计模型运行的计算设备",
            min_width=280,
            parent=self.accelGroup,
        )
        self.depth_accel_combo = self.depthAccelCard.comboBox
        self.depth_accel_combo.addItem("cpu (CPU 推理)", userData="cpu")
        self.depth_accel_combo.currentIndexChanged.connect(self._save_config)

        self.stereoAccelCard = ComboSettingCard(
            FluentIcon.VIEW,
            "立体视图生成加速",
            "控制左右眼视差图像重投影与空洞填充的加速后端",
            min_width=250,
            parent=self.accelGroup,
        )
        self.stereo_accel_combo = self.stereoAccelCard.comboBox
        self.stereo_accel_combo.addItem("cpu (CPU 向量化)", userData="cpu")
        self.stereo_accel_combo.addItem("cuda (OpenCV CUDA)", userData="cuda")
        self.stereo_accel_combo.addItem("opencl (OpenCL)", userData="opencl")
        self.stereo_accel_combo.currentIndexChanged.connect(self._save_config)

        self.parallelSwitchCard = SwitchSettingRowCard(
            FluentIcon.DEVELOPER_TOOLS,
            "立体视图多线程并行",
            "使用 CPU 渲染左右眼立体帧时开启多线程加速",
            parent=self.accelGroup,
        )
        self.parallel_switch = self.parallelSwitchCard.switchButton

        self.workersSpinCard = SpinSettingCard(
            FluentIcon.ALIGNMENT,
            "立体视图并行工作线程数",
            f"当前主机逻辑核心数：{max(1, multiprocessing.cpu_count())}，建议保留 1~2 核心保证系统流畅",
            minimum=1,
            maximum=max(1, multiprocessing.cpu_count()),
            suffix=" 线程",
            parent=self.accelGroup,
        )
        self.workers_spin = self.workersSpinCard.spinBox

        self.parallel_switch.checkedChanged.connect(self.workers_spin.setEnabled)
        self.parallel_switch.checkedChanged.connect(self._save_config)
        self.workers_spin.valueChanged.connect(self._save_config)

        self.accelGroup.addSettingCards([
            self.parallaxAccelCard,
            self.ffmpegAccelCard,
            self.depthAccelCard,
            self.stereoAccelCard,
            self.parallelSwitchCard,
            self.workersSpinCard,
        ])
        self.expandLayout.addWidget(self.accelGroup)

        # ==================== 板块 3：路径与模型目录 ====================
        self.pathGroup = SettingCardGroup("路径与模型目录", self.scrollWidget)

        self.ffmpegPathCard = WrapPushSettingCard(
            "选择文件",
            FluentIcon.APPLICATION,
            "FFmpeg 可执行文件",
            "未配置（已加入系统 PATH 时会自动识别）",
            self.pathGroup,
        )
        self.ffmpegPathCard.clicked.connect(self._browse_ffmpeg)

        self.modelsDirCard = FolderActionSettingCard(
            FluentIcon.FOLDER,
            "深度模型存放目录",
            "用户可写模型目录（.pt/.pth 与 stereo/ 子目录；打包版自动兼读随包预置模型）",
            self.pathGroup,
        )
        self.modelsDirCard.chooseClicked.connect(self._browse_models_dir)
        self.modelsDirCard.openClicked.connect(self._open_models_dir)

        self.pathGroup.addSettingCards([
            self.ffmpegPathCard,
            self.modelsDirCard,
        ])
        self.expandLayout.addWidget(self.pathGroup)

        # ==================== 板块 4：个性化外观 ====================
        self.appearanceGroup = SettingCardGroup("个性化外观", self.scrollWidget)

        self.themeCard = ComboSettingCard(
            FluentIcon.BRUSH,
            "Fluent 主题模式",
            "切换应用界面的浅色、深色或跟随 Windows 系统主题",
            min_width=220,
            parent=self.appearanceGroup,
        )
        self.theme_combo = self.themeCard.comboBox
        self.theme_combo.addItem("跟随系统", userData="auto")
        self.theme_combo.addItem("浅色模式 (Light)", userData="light")
        self.theme_combo.addItem("深色模式 (Dark)", userData="dark")
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)

        self.appearanceGroup.addSettingCard(self.themeCard)
        self.expandLayout.addWidget(self.appearanceGroup)

        # ==================== 板块 5：软件更新 ==================== 
        self.updateGroup = SettingCardGroup("软件更新", self.scrollWidget)

        self.checkUpdateCard = WrapPrimaryPushSettingCard(
            "检查更新",
            FluentIcon.UPDATE,
            f"当前版本 v{__version__}",
            "通过 GitHub Releases 检查最新版本并支持一键静默覆盖升级",
            self.updateGroup,
        )
        self.checkUpdateCard.clicked.connect(lambda: self.trigger_update_check(silent=False))

        self.autoUpdateCard = SwitchSettingRowCard(
            FluentIcon.SYNC,
            "启动时自动检查更新",
            "启动 Bare3D 时在后台静默检查是否有新版本可用",
            self.updateGroup,
        )
        self.auto_update_switch = self.autoUpdateCard.switchButton
        self.auto_update_switch.checkedChanged.connect(lambda _: self._save_config())

        self.updateSourceCard = WrapPushSettingCard(
            "配置更新源",
            FluentIcon.GLOBE,
            "GitHub 仓库与下载加速前缀",
            "",
            self.updateGroup,
        )
        self.updateSourceCard.clicked.connect(self._edit_update_source)

        self.updateGroup.addSettingCards([
            self.checkUpdateCard,
            self.autoUpdateCard,
            self.updateSourceCard,
        ])
        self.expandLayout.addWidget(self.updateGroup)

    def _load_from_config(self) -> None:
        self._loading_config = True
        try:
            cfg = self.config_manager.config
            self._ffmpeg_path = cfg.ffmpeg_path
            self._models_dir = cfg.models_dir

            self.ffmpegPathCard.setContent(
                cfg.ffmpeg_path if cfg.ffmpeg_path else "未配置（已加入系统 PATH 时会自动识别）"
            )
            self.modelsDirCard.setContent(cfg.models_dir if cfg.models_dir else "默认 models 目录")

            # 预先填充已保存的硬件选项，避免硬件扫描完成前下拉框退回 cpu
            self.parallax_accel_combo.blockSignals(True)
            if cfg.parallax_hw_accel and self.parallax_accel_combo.findData(cfg.parallax_hw_accel) < 0:
                self.parallax_accel_combo.addItem(
                    PARALLAX_HW_LABELS.get(cfg.parallax_hw_accel, cfg.parallax_hw_accel),
                    userData=cfg.parallax_hw_accel,
                )
            self._set_combo_by_data(self.parallax_accel_combo, cfg.parallax_hw_accel)
            self.parallax_accel_combo.blockSignals(False)

            self.ffmpeg_accel_combo.blockSignals(True)
            if cfg.ffmpeg_hw_accel and self.ffmpeg_accel_combo.findData(cfg.ffmpeg_hw_accel) < 0:
                self.ffmpeg_accel_combo.addItem(cfg.ffmpeg_hw_accel, userData=cfg.ffmpeg_hw_accel)
            self._set_combo_by_data(self.ffmpeg_accel_combo, cfg.ffmpeg_hw_accel)
            self.ffmpeg_accel_combo.blockSignals(False)

            self.depth_accel_combo.blockSignals(True)
            if cfg.depth_hw_accel and self.depth_accel_combo.findData(cfg.depth_hw_accel) < 0:
                label = "cuda (CUDA GPU 推理)" if cfg.depth_hw_accel == "cuda" else cfg.depth_hw_accel
                self.depth_accel_combo.addItem(label, userData=cfg.depth_hw_accel)
            self._set_combo_by_data(self.depth_accel_combo, cfg.depth_hw_accel)
            self.depth_accel_combo.blockSignals(False)

            self.parallel_switch.blockSignals(True)
            self.parallel_switch.setChecked(cfg.stereo_parallel)
            self.parallel_switch.blockSignals(False)

            self.workers_spin.blockSignals(True)
            self.workers_spin.setValue(cfg.stereo_workers)
            self.workers_spin.setEnabled(cfg.stereo_parallel)
            self.workers_spin.blockSignals(False)

            self.stereo_accel_combo.blockSignals(True)
            idx = self.stereo_accel_combo.findData(cfg.stereo_hw_accel)
            self.stereo_accel_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.stereo_accel_combo.blockSignals(False)

            self.theme_combo.blockSignals(True)
            t_idx = self.theme_combo.findData(cfg.theme_mode)
            self.theme_combo.setCurrentIndex(t_idx if t_idx >= 0 else 0)
            self.theme_combo.blockSignals(False)

            self.auto_update_switch.blockSignals(True)
            self.auto_update_switch.setChecked(cfg.auto_check_update)
            self.auto_update_switch.blockSignals(False)
            self._refresh_update_source_summary()
        finally:
            self._loading_config = False

    def _refresh_update_source_summary(self) -> None:
        cfg = self.config_manager.config
        repo = cfg.update_repo.strip() or DEFAULT_GITHUB_REPO
        mirror = cfg.update_mirror_prefix.strip()
        mirror_text = mirror if mirror else "未配置（直连 GitHub）"
        self.updateSourceCard.setContent(f"仓库：{repo}  ·  加速前缀：{mirror_text}")

    def _on_parallax_accel_changed(self) -> None:
        self._save_config()
        val = self.parallax_accel_combo.currentData() or "cpu"
        self.parallax_accel_changed.emit(val)

    def _save_config(self) -> None:
        if self._loading_config:
            return
        cfg = self.config_manager.config
        cfg.ffmpeg_path = self._ffmpeg_path.strip()
        if self._hw_options_ready:
            cfg.parallax_hw_accel = self.parallax_accel_combo.currentData() or "cpu"
            cfg.ffmpeg_hw_accel = self.ffmpeg_accel_combo.currentData() or "cpu"
            cfg.depth_hw_accel = self.depth_accel_combo.currentData() or "cpu"
        cfg.stereo_hw_accel = self.stereo_accel_combo.currentData() or "cpu"
        cfg.stereo_parallel = self.parallel_switch.isChecked()
        cfg.stereo_workers = self.workers_spin.value()
        cfg.models_dir = self._models_dir.strip()
        cfg.theme_mode = self.theme_combo.currentData() or "auto"
        cfg.auto_check_update = self.auto_update_switch.isChecked()
        self.config_manager.save()

    def _browse_ffmpeg(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            native_dialog_parent(self), "选择 FFmpeg 可执行文件", "", "可执行文件 (ffmpeg.exe ffmpeg);;所有文件 (*)"
        )
        if not path:
            return
        self._ffmpeg_path = path
        self.ffmpegPathCard.setContent(path)
        self._save_config()
        self.log_emitted.emit(f"[设置] 已更新 FFmpeg 路径: {path}")
        self.trigger_hardware_scan(auto_apply=False)

    def _browse_models_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(native_dialog_parent(self), "选择深度模型存放目录")
        if not folder:
            return
        self._models_dir = folder
        self.modelsDirCard.setContent(folder)
        self._save_config()
        self.models_dir_changed.emit()

    def _open_models_dir(self) -> None:
        d = self._models_dir.strip() or self.config_manager.config.models_dir
        os.makedirs(d, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    def _on_theme_changed(self) -> None:
        mode = self.theme_combo.currentData() or "auto"
        if mode == "light":
            setTheme(Theme.LIGHT)
        elif mode == "dark":
            setTheme(Theme.DARK)
        else:
            setTheme(Theme.AUTO)
        self._save_config()

    def stop_if_running(self) -> None:
        for worker in (self.hw_worker, self.diag_worker, self.update_worker):
            if worker is not None and worker.isRunning():
                worker.wait(2000)

    def trigger_hardware_scan(self, auto_apply: bool = False) -> None:
        if self.hw_worker is not None and self.hw_worker.isRunning():
            return
        self._hw_auto_apply = auto_apply
        self.scanHwCard.button.setEnabled(False)
        self.optimizeHwCard.button.setEnabled(False)
        self.optimizeHwCard.setContent(
            "正在后台检测主机 GPU、FFmpeg 与 CUDA 环境..."
            if not auto_apply
            else "正在检测并计算当前主机最优硬件配置..."
        )

        self.hw_worker = HardwareCheckWorker(
            self.config_manager.config.ffmpeg_path,
            auto_apply=auto_apply,
            parent=self,
        )
        self.hw_worker.log_message.connect(self.log_emitted, Qt.ConnectionType.QueuedConnection)
        self.hw_worker.report_ready.connect(self._on_hardware_report_queued, Qt.ConnectionType.QueuedConnection)
        self.hw_worker.start()

    def _on_hardware_report_queued(self, report: HardwareReport) -> None:
        self._on_hardware_report(report, getattr(self, "_hw_auto_apply", False))

    def _set_combo_by_data(self, combo: ComboBox, value: str) -> None:
        idx = combo.findData(value)
        combo.setCurrentIndex(idx if idx >= 0 else 0)

    def _on_hardware_report(self, report: HardwareReport, auto_apply: bool) -> None:
        self._hw_options_ready = True
        self.scanHwCard.button.setEnabled(True)
        self.optimizeHwCard.button.setEnabled(True)
        cfg = self.config_manager.config

        # 更新视差编码下拉框
        self.parallax_accel_combo.blockSignals(True)
        self.parallax_accel_combo.clear()
        for enc in report.ffmpeg_encoders:
            self.parallax_accel_combo.addItem(PARALLAX_HW_LABELS.get(enc, enc), userData=enc)
        self._set_combo_by_data(
            self.parallax_accel_combo,
            report.optimal.parallax_hw_accel if auto_apply else cfg.parallax_hw_accel,
        )
        self.parallax_accel_combo.blockSignals(False)

        # 更新 FFmpeg 硬件解码下拉框
        self.ffmpeg_accel_combo.blockSignals(True)
        self.ffmpeg_accel_combo.clear()
        for acc in report.ffmpeg_hwaccels:
            self.ffmpeg_accel_combo.addItem(acc, userData=acc)
        self._set_combo_by_data(
            self.ffmpeg_accel_combo,
            report.optimal.ffmpeg_hw_accel if auto_apply else cfg.ffmpeg_hw_accel,
        )
        self.ffmpeg_accel_combo.blockSignals(False)

        # 更新深度图 AI 推理设备下拉框
        self.depth_accel_combo.blockSignals(True)
        self.depth_accel_combo.clear()
        self.depth_accel_combo.addItem("cpu (CPU 推理)", userData="cpu")
        if report.torch_cuda_available:
            self.depth_accel_combo.addItem(f"cuda ({report.cuda_device_name})", userData="cuda")
        target_depth = report.optimal.depth_hw_accel if auto_apply else cfg.depth_hw_accel
        self._set_combo_by_data(self.depth_accel_combo, target_depth)
        self.depth_accel_combo.blockSignals(False)

        # 若为一键最优模式，同时应用立体视图加速与推荐线程数
        if auto_apply:
            self.stereo_accel_combo.blockSignals(True)
            self._set_combo_by_data(self.stereo_accel_combo, report.optimal.stereo_hw_accel)
            self.stereo_accel_combo.blockSignals(False)

            self.parallel_switch.blockSignals(True)
            self.parallel_switch.setChecked(report.optimal.stereo_parallel)
            self.parallel_switch.blockSignals(False)

            self.workers_spin.blockSignals(True)
            self.workers_spin.setValue(report.optimal.stereo_workers)
            self.workers_spin.setEnabled(report.optimal.stereo_parallel)
            self.workers_spin.blockSignals(False)

        self._save_config()

        gpu_text = ", ".join(report.host_gpus) if report.host_gpus else "未检测到独显"
        cuda_text = report.cuda_device_name if report.torch_cuda_available else "不可用"
        enc_text = ", ".join(enc.upper() for enc in report.ffmpeg_encoders)
        self.optimizeHwCard.setContent(f"推荐最优：{report.optimal.summary}")
        self.scanHwCard.setContent(
            f"本机 GPU：{gpu_text}\n"
            f"PyTorch CUDA：{cuda_text}  ·  FFmpeg 编码器：{enc_text}"
        )
        self.hwDetectGroup.adjustSize()
        self.expandLayout.update()
        self.hardware_report_ready.emit(report)
        self.parallax_accel_changed.emit(cfg.parallax_hw_accel)

        if auto_apply:
            InfoBar.success(
                "已应用主机最优配置",
                report.optimal.summary,
                parent=self,
                duration=4500,
                position=InfoBarPosition.TOP,
            )

    def _show_gpu_diagnostics(self) -> None:
        ffmpeg_path = self.config_manager.config.ffmpeg_path
        if not ffmpeg_path or not os.path.exists(ffmpeg_path):
            InfoBar.warning("未配置 FFmpeg", "请先在「路径与模型目录」中选择有效的 ffmpeg.exe", parent=self, position=InfoBarPosition.TOP)
            return
        if self.diag_worker is not None and self.diag_worker.isRunning():
            return

        self.gpuDiagCard.button.setEnabled(False)
        self.gpuDiagCard.button.setText("正在采集诊断...")
        self.diag_worker = GpuDiagnosticsWorker(ffmpeg_path, self)
        self.diag_worker.diagnostics_ready.connect(self._on_diagnostics_ready)
        self.diag_worker.start()

    def _on_diagnostics_ready(self, diagnostics: dict) -> None:
        self.gpuDiagCard.button.setEnabled(True)
        self.gpuDiagCard.button.setText("查看诊断报告")
        dlg = GpuInfoDialog(diagnostics, parent=self.window())
        dlg.exec()

    def _edit_update_source(self) -> None:
        cfg = self.config_manager.config
        dlg = UpdateSourceDialog(cfg.update_repo, cfg.update_mirror_prefix, parent=self.window())
        if dlg.exec():
            repo, mirror = dlg.values()
            cfg.update_repo = repo
            cfg.update_mirror_prefix = mirror
            self.config_manager.save()
            self._refresh_update_source_summary()
            self.log_emitted.emit(f"[更新] 已保存更新源配置：{repo}（加速前缀：{mirror or '无'}）")

    def trigger_update_check(self, silent: bool = False) -> None:
        if self.update_worker is not None and self.update_worker.isRunning():
            return
        self._update_silent = silent
        cfg = self.config_manager.config
        repo = cfg.update_repo.strip() or DEFAULT_GITHUB_REPO
        if not silent:
            self.checkUpdateCard.button.setEnabled(False)
            self.checkUpdateCard.button.setText("检查中...")
            self.checkUpdateCard.setContent(f"正在查询 {repo} 的最新发布版本...")

        self.update_worker = UpdateCheckWorker(repo=repo, silent=silent, parent=self)
        self.update_worker.check_finished.connect(self._on_update_checked_queued, Qt.ConnectionType.QueuedConnection)
        self.update_worker.start()

    def _on_update_checked_queued(self, has_update: bool, release_info, message: str) -> None:
        self._on_update_checked(has_update, release_info, message, getattr(self, "_update_silent", False))

    def _on_update_checked(self, has_update: bool, release_info, message: str, silent: bool) -> None:
        self.checkUpdateCard.button.setEnabled(True)
        self.checkUpdateCard.button.setText("检查更新")
        self.log_emitted.emit(f"[更新] {message}")

        if has_update and release_info is not None:
            self.checkUpdateCard.setContent(f"发现新版本：{release_info.tag_name}（点击检查更新可随时升级）")
            dlg = UpdateDialog(release_info, self.config_manager, parent=self.window())
            dlg.exec()
            self._refresh_update_source_summary()
            return

        self.checkUpdateCard.setContent(message)
        if not silent:
            if "失败" in message or "暂未发布" in message:
                InfoBar.warning("检查更新", message, parent=self, duration=4500, position=InfoBarPosition.TOP)
            else:
                InfoBar.success("已是最新版本", message, parent=self, duration=3500, position=InfoBarPosition.TOP)
