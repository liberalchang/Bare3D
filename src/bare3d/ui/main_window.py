"""Bare3D 主窗口：基于 PySide6-Fluent-Kit 的 FluentWindow 统一架构。"""

from __future__ import annotations

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QCursor
from PySide6.QtWidgets import QApplication
from fluentkit import FluentIcon, FluentWindow, MessageBox, NavigationItemPosition

from bare3d import __app_name__, __version__
from bare3d.config import ConfigManager
from bare3d.core import HardwareReport
from bare3d.core.ai_env_manager import cleanup_stale_slots
from bare3d.resources import get_app_icon
from bare3d.ui.widgets.ai_env_dialog import AIRuntimeSetupDialog
from bare3d.ui.views import (
    CropView,
    DepthView,
    LogView,
    MergeView,
    ParallaxView,
    SettingsView,
)


class AIRuntimeCheckWorker(QThread):
    """后台校验 AI 推理运行时，避免启动时在 UI 线程导入 torch 阻塞界面。"""

    status_ready = Signal(object)

    def run(self) -> None:
        from bare3d.core.ai_env_manager import check_ai_runtime_status

        try:
            status = check_ai_runtime_status()
        except Exception:
            status = None
        self.status_ready.emit(status)


class Bare3DMainWindow(FluentWindow):
    """统一整合视差版、深度图版、左右眼合并、视频裁切、日志与设置的 Fluent 主窗口。"""

    def __init__(self, config_manager: ConfigManager) -> None:
        super().__init__()
        self.config_manager = config_manager
        self._ai_status_worker = None

        self._init_window()
        self._init_views()
        self._connect_signals()

        # 窗口显示后串行执行启动检测（先检查 AI 运行时再启动硬件扫描，避免并发导入 torch），并延迟静默检查更新
        QTimer.singleShot(450, self._check_ai_runtime_on_startup)
        QTimer.singleShot(2500, self._auto_check_update_on_startup)

    def _init_window(self) -> None:
        self.setWindowTitle(f"{__app_name__} v{__version__} · 裸眼 3D 视频工作室")
        self.setWindowIcon(get_app_icon())
        self.resize(1120, 760)
        self.setMinimumSize(920, 640)
        self._center_on_screen()

    def _center_on_screen(self) -> None:
        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        w = min(self.width(), geo.width())
        h = min(self.height(), geo.height())
        if w != self.width() or h != self.height():
            self.resize(w, h)
        self.move(geo.x() + (geo.width() - w) // 2, geo.y() + (geo.height() - h) // 2)

    def _init_views(self) -> None:
        self.parallax_view = ParallaxView(self.config_manager, self)
        self.depth_view = DepthView(self.config_manager, self)
        self.merge_view = MergeView(self.config_manager, self)
        self.crop_view = CropView(self.config_manager, self)
        self.log_view = LogView(self)
        self.settings_view = SettingsView(self.config_manager, self)

        # 主功能导航区
        self.addSubInterface(self.parallax_view, FluentIcon.MOVIE, "视差版 3D")
        self.addSubInterface(self.depth_view, FluentIcon.ROBOT, "深度图版 3D")
        self.addSubInterface(self.merge_view, FluentIcon.ALIGNMENT, "左右眼合并")
        self.addSubInterface(self.crop_view, FluentIcon.CUT, "视频裁切")

        # 底部系统导航区
        self.addSubInterface(
            self.log_view,
            FluentIcon.COMMAND_PROMPT,
            "运行日志",
            NavigationItemPosition.BOTTOM,
        )
        self.addSubInterface(
            self.settings_view,
            FluentIcon.SETTING,
            "系统设置",
            NavigationItemPosition.BOTTOM,
        )

    def _connect_signals(self) -> None:
        for view in (
            self.parallax_view,
            self.depth_view,
            self.merge_view,
            self.crop_view,
            self.settings_view,
        ):
            view.log_emitted.connect(self.log_view.append_log)

        self.settings_view.hardware_report_ready.connect(self._on_hardware_report)
        self.settings_view.parallax_accel_changed.connect(self._sync_parallax_accel)
        self.settings_view.models_dir_changed.connect(self.depth_view.refresh_models)
        self.depth_view.stereo_videos_ready.connect(self.merge_view.prefill_stereo_videos)

    def _check_ai_runtime_on_startup(self) -> None:
        if QApplication.activeModalWidget() is not None:
            QTimer.singleShot(800, self._check_ai_runtime_on_startup)
            return
        if self._ai_status_worker is not None and self._ai_status_worker.isRunning():
            return
        worker = AIRuntimeCheckWorker(self)
        worker.status_ready.connect(self._on_ai_runtime_status_checked, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self._on_ai_status_worker_finished)
        self._ai_status_worker = worker
        worker.start()

    def _on_ai_status_worker_finished(self) -> None:
        self._ai_status_worker = None

    def _on_ai_runtime_status_checked(self, status) -> None:
        if status is None:
            self.settings_view.trigger_hardware_scan(auto_apply=False)
            return
        if status.is_ready:
            # 仅在当前活动环境已验证健康时安全清理历史旧槽位与过期暂存目录
            cleanup_stale_slots(status.target_dir)
            self.settings_view.trigger_hardware_scan(auto_apply=False)
            return
        detail = status.diagnostic_hint or f"缺失或异常依赖: {', '.join(status.missing_packages + status.broken_packages)}"
        self.log_view.append_log(
            f"[环境检测] 状态={status.error_kind} | {detail}（推荐后端: {status.recommended_cuda_tag}）"
        )
        dlg = AIRuntimeSetupDialog(status, self)
        dlg.exec()
        if dlg.install_succeeded and dlg.requires_restart:
            self.log_view.append_log("[环境检测] 新 AI 推理环境已安装并验证通过，请重启 Bare3D 后生效。")
            self.settings_view.trigger_hardware_scan(auto_apply=False)
        elif dlg.install_succeeded:
            self.settings_view.trigger_hardware_scan(auto_apply=True)
            self.depth_view.refresh_models()
        else:
            self.settings_view.trigger_hardware_scan(auto_apply=False)

    def _auto_check_update_on_startup(self) -> None:
        if self.config_manager.config.auto_check_update:
            self.settings_view.trigger_update_check(silent=True)

    def _on_hardware_report(self, report: HardwareReport) -> None:
        self.parallax_view.update_available_encoders(report.ffmpeg_encoders)

    def _sync_parallax_accel(self, accel: str) -> None:
        idx = self.parallax_view.hw_combo.findData(accel)
        if idx >= 0:
            self.parallax_view.hw_combo.setCurrentIndex(idx)

    def _has_running_tasks(self) -> bool:
        return any(
            v.is_running()
            for v in (self.parallax_view, self.depth_view, self.merge_view, self.crop_view)
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._has_running_tasks():
            box = MessageBox(
                "确认退出",
                "当前仍有视频处理任务正在运行，退出将立即终止所有任务，确定退出吗？",
                self,
            )
            if not box.exec():
                event.ignore()
                return
            for v in (self.parallax_view, self.depth_view, self.merge_view, self.crop_view):
                v.stop_if_running()
        self.settings_view.stop_if_running()
        if self._ai_status_worker is not None and self._ai_status_worker.isRunning():
            self._ai_status_worker.wait(3000)
        event.accept()
