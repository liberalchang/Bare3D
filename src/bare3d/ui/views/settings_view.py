"""系统设置与硬件加速配置页。"""

from __future__ import annotations

import multiprocessing
import os
from typing import Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    SpinBox,
    SubtitleLabel,
    SwitchButton,
    Theme,
    TitleLabel,
    setTheme,
)

from bare3d.config import ConfigManager
from bare3d.core import HardwareCheckWorker, HardwareReport, collect_gpu_diagnostics
from bare3d.ui.widgets import GpuInfoDialog


class SettingsView(ScrollArea):
    """集中管理 FFmpeg、硬件加速、模型目录与 Fluent 主题外观。"""

    log_emitted = Signal(str)
    hardware_report_ready = Signal(object)  # HardwareReport
    models_dir_changed = Signal()

    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("settingsView")
        self.config_manager = config_manager
        self.hw_worker: Optional[HardwareCheckWorker] = None

        self._init_ui()
        self._load_from_config()
        self.enableTransparentBackground()

    def _init_ui(self) -> None:
        container = QWidget(self)
        self.setWidget(container)
        self.setWidgetResizable(True)

        root = QVBoxLayout(container)
        root.setContentsMargins(32, 24, 32, 28)
        root.setSpacing(16)

        root.addWidget(TitleLabel("系统设置与硬件配置", container))
        root.addWidget(CaptionLabel("配置 FFmpeg 路径、GPU 硬件加速、深度模型目录及界面主题，修改会自动保存。", container))

        # 卡片 1：FFmpeg 与硬件探测
        ffmpeg_card = CardWidget(container)
        ff_layout = QVBoxLayout(ffmpeg_card)
        ff_layout.setContentsMargins(20, 16, 20, 16)
        ff_layout.setSpacing(12)
        ff_layout.addWidget(SubtitleLabel("FFmpeg 与硬件探测", ffmpeg_card))

        ff_grid = QGridLayout()
        ff_grid.setHorizontalSpacing(16)
        ff_grid.setVerticalSpacing(12)

        ff_grid.addWidget(BodyLabel("FFmpeg 路径:", ffmpeg_card), 0, 0)
        ff_row = QHBoxLayout()
        self.ffmpeg_edit = LineEdit(ffmpeg_card)
        self.ffmpeg_edit.setPlaceholderText("请选择 ffmpeg.exe（已加入系统 PATH 时会自动识别）")
        browse_ff_btn = PushButton(FluentIcon.FOLDER, "浏览", ffmpeg_card)
        browse_ff_btn.clicked.connect(self._browse_ffmpeg)
        ff_row.addWidget(self.ffmpeg_edit, 1)
        ff_row.addWidget(browse_ff_btn)
        ff_grid.addLayout(ff_row, 0, 1)

        ff_grid.addWidget(BodyLabel("硬件探测与诊断:", ffmpeg_card), 1, 0)
        diag_row = QHBoxLayout()
        self.scan_hw_btn = PrimaryPushButton(FluentIcon.SEARCH, "扫描硬件加速", ffmpeg_card)
        self.gpu_diag_btn = PushButton(FluentIcon.INFO, "查看 GPU/FFmpeg 诊断", ffmpeg_card)
        self.scan_hw_btn.clicked.connect(self.trigger_hardware_scan)
        self.gpu_diag_btn.clicked.connect(self._show_gpu_diagnostics)
        diag_row.addWidget(self.scan_hw_btn)
        diag_row.addWidget(self.gpu_diag_btn)
        diag_row.addStretch()
        ff_grid.addLayout(diag_row, 1, 1)

        ff_grid.addWidget(BodyLabel("探测状态:", ffmpeg_card), 2, 0)
        self.hw_summary_label = CaptionLabel("尚未扫描，点击「扫描硬件加速」自动检测可用设备", ffmpeg_card)
        ff_grid.addWidget(self.hw_summary_label, 2, 1)

        ff_layout.addLayout(ff_grid)
        root.addWidget(ffmpeg_card)

        # 卡片 2：硬件加速分配
        accel_card = CardWidget(container)
        ac_layout = QVBoxLayout(accel_card)
        ac_layout.setContentsMargins(20, 16, 20, 16)
        ac_layout.setSpacing(12)
        ac_layout.addWidget(SubtitleLabel("各引擎硬件加速配置", accel_card))

        ac_grid = QGridLayout()
        ac_grid.setHorizontalSpacing(16)
        ac_grid.setVerticalSpacing(12)

        ac_grid.addWidget(BodyLabel("FFmpeg 通用解码/滤镜加速:", accel_card), 0, 0)
        self.ffmpeg_accel_combo = ComboBox(accel_card)
        self.ffmpeg_accel_combo.setMinimumWidth(240)
        self.ffmpeg_accel_combo.addItem("cpu", userData="cpu")
        self.ffmpeg_accel_combo.currentIndexChanged.connect(self._save_config)
        ac_grid.addWidget(self.ffmpeg_accel_combo, 0, 1, alignment=Qt.AlignLeft)

        ac_grid.addWidget(BodyLabel("深度图 AI 推理设备:", accel_card), 1, 0)
        self.depth_accel_combo = ComboBox(accel_card)
        self.depth_accel_combo.setMinimumWidth(240)
        self.depth_accel_combo.addItem("cpu (CPU 推理)", userData="cpu")
        self.depth_accel_combo.currentIndexChanged.connect(self._save_config)
        ac_grid.addWidget(self.depth_accel_combo, 1, 1, alignment=Qt.AlignLeft)

        ac_grid.addWidget(BodyLabel("立体视图生成加速:", accel_card), 2, 0)
        self.stereo_accel_combo = ComboBox(accel_card)
        self.stereo_accel_combo.setMinimumWidth(240)
        self.stereo_accel_combo.addItem("cpu (CPU 向量化)", userData="cpu")
        self.stereo_accel_combo.addItem("cuda (OpenCV CUDA)", userData="cuda")
        self.stereo_accel_combo.addItem("opencl (OpenCL)", userData="opencl")
        self.stereo_accel_combo.currentIndexChanged.connect(self._save_config)
        ac_grid.addWidget(self.stereo_accel_combo, 2, 1, alignment=Qt.AlignLeft)

        ac_grid.addWidget(BodyLabel("立体视图多线程并行:", accel_card), 3, 0)
        par_row = QHBoxLayout()
        self.parallel_switch = SwitchButton(accel_card)
        self.parallel_switch.setOnText("启用")
        self.parallel_switch.setOffText("关闭")
        self.workers_spin = SpinBox(accel_card)
        self.workers_spin.setRange(1, max(1, multiprocessing.cpu_count()))
        self.workers_spin.setSuffix(" 线程")
        self.parallel_switch.checkedChanged.connect(self.workers_spin.setEnabled)
        self.parallel_switch.checkedChanged.connect(self._save_config)
        self.workers_spin.valueChanged.connect(self._save_config)
        par_row.addWidget(self.parallel_switch)
        par_row.addSpacing(12)
        par_row.addWidget(BodyLabel("工作线程:", accel_card))
        par_row.addWidget(self.workers_spin)
        par_row.addStretch()
        ac_grid.addLayout(par_row, 3, 1)

        ac_layout.addLayout(ac_grid)
        root.addWidget(accel_card)

        # 卡片 3：模型目录与外观主题
        misc_card = CardWidget(container)
        misc_layout = QVBoxLayout(misc_card)
        misc_layout.setContentsMargins(20, 16, 20, 16)
        misc_layout.setSpacing(12)
        misc_layout.addWidget(SubtitleLabel("模型目录与界面主题", misc_card))

        mgrid = QGridLayout()
        mgrid.setHorizontalSpacing(16)
        mgrid.setVerticalSpacing(12)

        mgrid.addWidget(BodyLabel("深度模型目录:", misc_card), 0, 0)
        model_row = QHBoxLayout()
        self.models_dir_edit = LineEdit(misc_card)
        self.models_dir_edit.setReadOnly(True)
        choose_model_btn = PushButton(FluentIcon.FOLDER, "更改目录", misc_card)
        open_model_btn = PushButton(FluentIcon.LINK, "打开目录", misc_card)
        choose_model_btn.clicked.connect(self._browse_models_dir)
        open_model_btn.clicked.connect(self._open_models_dir)
        model_row.addWidget(self.models_dir_edit, 1)
        model_row.addWidget(choose_model_btn)
        model_row.addWidget(open_model_btn)
        mgrid.addLayout(model_row, 0, 1)

        mgrid.addWidget(BodyLabel("Fluent 主题模式:", misc_card), 1, 0)
        self.theme_combo = ComboBox(misc_card)
        self.theme_combo.setMinimumWidth(240)
        self.theme_combo.addItem("跟随系统", userData="auto")
        self.theme_combo.addItem("浅色模式 (Light)", userData="light")
        self.theme_combo.addItem("深色模式 (Dark)", userData="dark")
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        mgrid.addWidget(self.theme_combo, 1, 1, alignment=Qt.AlignLeft)

        misc_layout.addLayout(mgrid)
        root.addWidget(misc_card)
        root.addStretch()

    def _load_from_config(self) -> None:
        cfg = self.config_manager.config
        self.ffmpeg_edit.setText(cfg.ffmpeg_path)
        self.models_dir_edit.setText(cfg.models_dir)
        self.parallel_switch.setChecked(cfg.stereo_parallel)
        self.workers_spin.setValue(cfg.stereo_workers)
        self.workers_spin.setEnabled(cfg.stereo_parallel)

        idx = self.stereo_accel_combo.findData(cfg.stereo_hw_accel)
        self.stereo_accel_combo.setCurrentIndex(idx if idx >= 0 else 0)

        t_idx = self.theme_combo.findData(cfg.theme_mode)
        self.theme_combo.setCurrentIndex(t_idx if t_idx >= 0 else 0)

    def _save_config(self) -> None:
        cfg = self.config_manager.config
        cfg.ffmpeg_path = self.ffmpeg_edit.text().strip()
        cfg.ffmpeg_hw_accel = self.ffmpeg_accel_combo.currentData() or "cpu"
        cfg.depth_hw_accel = self.depth_accel_combo.currentData() or "cpu"
        cfg.stereo_hw_accel = self.stereo_accel_combo.currentData() or "cpu"
        cfg.stereo_parallel = self.parallel_switch.isChecked()
        cfg.stereo_workers = self.workers_spin.value()
        cfg.models_dir = self.models_dir_edit.text().strip()
        cfg.theme_mode = self.theme_combo.currentData() or "auto"
        self.config_manager.save()

    def _browse_ffmpeg(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 FFmpeg 可执行文件", "", "可执行文件 (ffmpeg.exe ffmpeg);;所有文件 (*)"
        )
        if not path:
            return
        self.ffmpeg_edit.setText(path)
        self._save_config()
        self.log_emitted.emit(f"[设置] 已更新 FFmpeg 路径: {path}")
        self.trigger_hardware_scan()

    def _browse_models_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择深度模型存放目录")
        if not folder:
            return
        self.models_dir_edit.setText(folder)
        self._save_config()
        self.models_dir_changed.emit()

    def _open_models_dir(self) -> None:
        d = self.models_dir_edit.text().strip() or self.config_manager.config.models_dir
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

    def trigger_hardware_scan(self) -> None:
        self._save_config()
        if self.hw_worker is not None and self.hw_worker.isRunning():
            return
        self.scan_hw_btn.setEnabled(False)
        self.hw_summary_label.setText("正在探测 FFmpeg 编码器与 GPU 环境...")

        self.hw_worker = HardwareCheckWorker(self.config_manager.config.ffmpeg_path, self)
        self.hw_worker.log_message.connect(self.log_emitted.emit)
        self.hw_worker.report_ready.connect(self._on_hardware_report)
        self.hw_worker.start()

    def _on_hardware_report(self, report: HardwareReport) -> None:
        self.scan_hw_btn.setEnabled(True)
        cfg = self.config_manager.config

        # 更新 FFmpeg 硬件解码下拉框
        self.ffmpeg_accel_combo.blockSignals(True)
        self.ffmpeg_accel_combo.clear()
        for acc in report.ffmpeg_hwaccels:
            self.ffmpeg_accel_combo.addItem(acc, userData=acc)
        idx = self.ffmpeg_accel_combo.findData(cfg.ffmpeg_hw_accel)
        self.ffmpeg_accel_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.ffmpeg_accel_combo.blockSignals(False)

        # 更新深度图 AI 推理设备下拉框
        self.depth_accel_combo.blockSignals(True)
        self.depth_accel_combo.clear()
        self.depth_accel_combo.addItem("cpu (CPU 推理)", userData="cpu")
        if report.torch_cuda_available:
            self.depth_accel_combo.addItem(f"cuda ({report.cuda_device_name})", userData="cuda")
        d_idx = self.depth_accel_combo.findData(cfg.depth_hw_accel)
        if d_idx < 0 and report.torch_cuda_available:
            d_idx = 1
        self.depth_accel_combo.setCurrentIndex(d_idx if d_idx >= 0 else 0)
        self.depth_accel_combo.blockSignals(False)

        self._save_config()

        enc_text = ", ".join(report.ffmpeg_encoders)
        cuda_text = report.cuda_device_name if report.torch_cuda_available else "不可用"
        self.hw_summary_label.setText(
            f"FFmpeg: {'就绪' if report.ffmpeg_valid else '未配置'}  ·  编码器: {enc_text}  ·  PyTorch CUDA: {cuda_text}"
        )
        self.hardware_report_ready.emit(report)

    def _show_gpu_diagnostics(self) -> None:
        ffmpeg_path = self.config_manager.config.ffmpeg_path
        if not ffmpeg_path or not os.path.exists(ffmpeg_path):
            InfoBar.warning("未配置 FFmpeg", "请先选择有效的 ffmpeg.exe 路径", parent=self, position=InfoBarPosition.TOP)
            return
        diagnostics = collect_gpu_diagnostics(ffmpeg_path)
        dlg = GpuInfoDialog(diagnostics, parent=self.window())
        dlg.exec()
