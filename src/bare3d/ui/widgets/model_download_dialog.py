"""深度估计模型一键下载弹窗（基于 PySide6-Fluent-Kit）。"""

from __future__ import annotations

import os
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QHBoxLayout
from fluentkit import (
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

from bare3d.config import resolve_writable_models_dir

# 预置主流开源深度模型（均已验证官方下载直链可达）
DEPTH_MODEL_CATALOG: List[Dict[str, str]] = [
    {
        "source_type": "hf",
        "repo_id": "depth-anything/Video-Depth-Anything-Small",
        "filename": "video_depth_anything_vits.pth",
        "size_label": "约 111 MB",
        "label": "[VDA 时序] video_depth_anything_vits（约 111 MB · 推荐主力）",
        "desc": "视频时序防闪烁，速度最快、显存占用低（约 2–4 GB），日常长视频首选。来源：HuggingFace (Apache-2.0)",
    },
    {
        "source_type": "hf",
        "repo_id": "depth-anything/Video-Depth-Anything-Base",
        "filename": "video_depth_anything_vitb.pth",
        "size_label": "约 437 MB",
        "label": "[VDA 时序] video_depth_anything_vitb（约 437 MB · 进阶时序）",
        "desc": "比 Small 层次更细腻、动态场景更稳定，兼顾速度与画质（推荐 6–8 GB 显存）。来源：HuggingFace (CC-BY-NC-4.0)",
    },
    {
        "source_type": "hf",
        "repo_id": "depth-anything/Video-Depth-Anything-Large",
        "filename": "video_depth_anything_vitl.pth",
        "size_label": "约 1.43 GB",
        "label": "[VDA 时序] video_depth_anything_vitl（约 1.43 GB · 旗舰画质）",
        "desc": "远近层次与跨帧边缘一致性最强，耗时与显存占用较高（推荐 10 GB+ 显存）。来源：HuggingFace (CC-BY-NC-4.0)",
    },
    {
        "source_type": "hf",
        "repo_id": "depth-anything/Depth-Anything-V2-Small",
        "filename": "depth_anything_v2_vits.pth",
        "size_label": "约 95 MB",
        "label": "[DA-V2] depth_anything_v2_vits（约 95 MB · 轻量高速）",
        "desc": "体积最小、单帧推理极快（低显存友好），适合快速预览；长视频建议开启 EMA 防闪烁。来源：HuggingFace (Apache-2.0)",
    },
    {
        "source_type": "hf",
        "repo_id": "depth-anything/Depth-Anything-V2-Base",
        "filename": "depth_anything_v2_vitb.pth",
        "size_label": "约 372 MB",
        "label": "[DA-V2] depth_anything_v2_vitb（约 372 MB · 均衡细节）",
        "desc": "细节明显优于 Small，适合人物与风景特写（推荐 6 GB+ 显存）。来源：HuggingFace (CC-BY-NC-4.0)",
    },
    {
        "source_type": "hf",
        "repo_id": "depth-anything/Depth-Anything-V2-Large",
        "filename": "depth_anything_v2_vitl.pth",
        "size_label": "约 1.25 GB",
        "label": "[DA-V2] depth_anything_v2_vitl（约 1.25 GB · 高精度）",
        "desc": "单帧锐利度与复杂纹理还原极强（推荐 8–12 GB 显存）。来源：HuggingFace (CC-BY-NC-4.0)",
    },
    {
        "source_type": "direct_url",
        "url": "https://github.com/isl-org/MiDaS/releases/download/v3_1/dpt_swin2_base_384.pt",
        "filename": "dpt_swin2_base_384.pt",
        "size_label": "约 416 MB",
        "label": "[MiDaS] dpt_swin2_base_384（约 416 MB · 通用均衡）",
        "desc": "MiDaS v3.1 Swin2 Base 模型，通用场景兼容性好、显存与速度适中。来源：GitHub Releases (MIT)",
    },
    {
        "source_type": "direct_url",
        "url": "https://github.com/isl-org/MiDaS/releases/download/v3_1/dpt_swin2_large_384.pt",
        "filename": "dpt_swin2_large_384.pt",
        "size_label": "约 840 MB",
        "label": "[MiDaS] dpt_swin2_large_384（约 840 MB · 经典主力）",
        "desc": "MiDaS v3.1 经典主力，远近过渡自然、立体感强（推荐 6–8 GB 显存）。来源：GitHub Releases (MIT)",
    },
    {
        "source_type": "direct_url",
        "url": "https://github.com/isl-org/MiDaS/releases/download/v3_1/dpt_beit_large_512.pt",
        "filename": "dpt_beit_large_512.pt",
        "size_label": "约 1.47 GB",
        "label": "[MiDaS] dpt_beit_large_512（约 1.47 GB · 高分辨率）",
        "desc": "MiDaS v3.1 最高分辨率（512×512），细节精细但较慢、显存占用高（推荐 10 GB+ 显存）。来源：GitHub Releases (MIT)",
    },
]

# 立体合成引擎（neural_mlbw）使用的 iw3 官方 MLBW 权重，体积约 1 MB，内置于应用内一键下载
STEREO_MODEL_CATALOG: List[Dict[str, str]] = [
    {
        "source_type": "direct_url",
        "subdir": "stereo",
        "url": "https://github.com/nagadomi/nunif/releases/download/0.0.0/iw3_mlbw_l2_d1_20250627.pth",
        "filename": "iw3_mlbw_l2_d1_20250627.pth",
        "size_label": "约 0.9 MB",
        "label": "[立体合成] iw3 MLBW d1（约 0.9 MB · 窄视差 ≤4，推荐）",
        "desc": "iw3 mlbw_l2 神经立体合成模型（divergence ≤ 4），下载后在深度图版选择「神经立体合成」引擎即可启用。来源：GitHub Releases (MIT)",
    },
    {
        "source_type": "direct_url",
        "subdir": "stereo",
        "url": "https://github.com/nagadomi/nunif/releases/download/0.0.0/iw3_mlbw_l2_d2_20250627.pth",
        "filename": "iw3_mlbw_l2_d2_20250627.pth",
        "size_label": "约 0.9 MB",
        "label": "[立体合成] iw3 MLBW d2（约 0.9 MB · 中等视差 ≤7）",
        "desc": "iw3 mlbw_l2 神经立体合成模型（4 < divergence ≤ 7），适合较强视差参数。来源：GitHub Releases (MIT)",
    },
    {
        "source_type": "direct_url",
        "subdir": "stereo",
        "url": "https://github.com/nagadomi/nunif/releases/download/0.0.0/iw3_mlbw_l2_d3_20250627.pth",
        "filename": "iw3_mlbw_l2_d3_20250627.pth",
        "size_label": "约 0.9 MB",
        "label": "[立体合成] iw3 MLBW d3（约 0.9 MB · 大视差 >7）",
        "desc": "iw3 mlbw_l2 神经立体合成模型（divergence > 7），适合大视差参数。来源：GitHub Releases (MIT)",
    },
]

MODEL_CATALOG: List[Dict[str, str]] = DEPTH_MODEL_CATALOG + STEREO_MODEL_CATALOG

DEFAULT_HF_ENDPOINT = "https://huggingface.co"

MODEL_STATUS_MISSING = "missing"
MODEL_STATUS_DOWNLOADED = "downloaded"
MODEL_STATUS_BUNDLED = "bundled"


class ModelDownloadWorker(QThread):
    """流式下载模型权重，支持进度、下载速度、HF 镜像端点回退与直链下载。"""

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

    def _build_candidate_urls(self) -> List[Tuple[str, str]]:
        source_type = self.model_info.get("source_type", "hf")
        filename = self.model_info["filename"]
        if source_type == "direct_url" and self.model_info.get("url"):
            return [("GitHub Releases", self.model_info["url"])]
        repo_id = self.model_info["repo_id"]
        urls: List[Tuple[str, str]] = [(self.endpoint, f"{self.endpoint}/{repo_id}/resolve/main/{filename}")]
        if self.endpoint != DEFAULT_HF_ENDPOINT:
            urls.append((DEFAULT_HF_ENDPOINT, f"{DEFAULT_HF_ENDPOINT}/{repo_id}/resolve/main/{filename}"))
        return urls

    def run(self) -> None:
        filename = self.model_info["filename"]
        subdir = self.model_info.get("subdir", "")
        target_dir = os.path.join(self.models_dir, subdir) if subdir else self.models_dir
        try:
            os.makedirs(target_dir, exist_ok=True)
        except OSError as exc:
            self.finished_signal.emit(False, f"无法写入模型目录 {target_dir}：{exc}")
            return

        final_path = os.path.join(target_dir, filename)
        part_path = final_path + ".part"
        candidates = self._build_candidate_urls()

        last_err = ""
        for idx, (label, url) in enumerate(candidates):
            if self._cancelled:
                break
            self.progress_changed.emit(0, f"正在连接 {label} ...")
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
                if idx + 1 < len(candidates) and not self._cancelled:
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

    def __init__(
        self,
        models_dir: str,
        parent=None,
        search_dirs: Optional[List[str]] = None,
    ) -> None:
        super().__init__(parent)
        self.configured_models_dir = models_dir
        self.models_dir = resolve_writable_models_dir(models_dir)
        self._redirected_from_readonly = (
            os.path.normcase(os.path.abspath(self.models_dir))
            != os.path.normcase(os.path.abspath(models_dir))
        )
        all_dirs: List[str] = []
        seen: set[str] = set()
        for raw in [self.models_dir, models_dir, *(search_dirs or [])]:
            if not raw:
                continue
            norm = os.path.normcase(os.path.abspath(raw))
            if norm not in seen:
                seen.add(norm)
                all_dirs.append(raw)
        self._search_dirs = all_dirs

        self._worker: Optional[ModelDownloadWorker] = None
        self._cleaned_up = False
        self.downloaded_any = False

        self.titleLabel = SubtitleLabel("下载 AI 模型（深度估计 / 立体合成）", self)
        self.viewLayout.addWidget(self.titleLabel)

        if self._redirected_from_readonly:
            dir_text = f"保存目录：{self.models_dir}（原目录只读，已自动切换至用户可写目录）"
        else:
            dir_text = f"保存目录：{self.models_dir}"
        self.dir_label = CaptionLabel(dir_text, self)
        self.dir_label.setWordWrap(True)
        self.viewLayout.addWidget(self.dir_label)

        row1 = QHBoxLayout()
        row1.addWidget(BodyLabel("选择模型:", self))
        self.model_combo = ComboBox(self)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        row1.addWidget(self.model_combo, 1)
        self.viewLayout.addLayout(row1)

        self.model_desc_label = CaptionLabel("", self)
        self.model_desc_label.setWordWrap(True)
        self.viewLayout.addWidget(self.model_desc_label)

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

        self.status_label = CaptionLabel("选择模型后点击下载按钮，完成后会自动刷新模型列表。", self)
        self.status_label.setWordWrap(True)
        self.viewLayout.addWidget(self.status_label)

        self.stereo_note_label = CaptionLabel(
            "说明：列表末尾的「立体合成」模型为 iw3 官方 MLBW 权重（存入 models/stereo/），下载后在深度图版选择「神经立体合成」引擎即可启用；未放置时自动使用 GPU 高质量重映射。",
            self,
        )
        self.stereo_note_label.setWordWrap(True)
        self.viewLayout.addWidget(self.stereo_note_label)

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
        self.widget.setMinimumWidth(640)

        self._populate_combo(select_first_missing=True)

    def _model_status(self, filename: str, subdir: str = "") -> str:
        def _path(base: str) -> str:
            return os.path.join(base, subdir, filename) if subdir else os.path.join(base, filename)

        if os.path.isfile(_path(self.models_dir)):
            return MODEL_STATUS_DOWNLOADED
        for directory in self._search_dirs:
            if os.path.isfile(_path(directory)):
                return MODEL_STATUS_BUNDLED
        return MODEL_STATUS_MISSING

    def _populate_combo(self, select_first_missing: bool = False, keep_index: int = 0) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        first_missing = -1
        for idx, item in enumerate(MODEL_CATALOG):
            status = self._model_status(item["filename"], item.get("subdir", ""))
            if status == MODEL_STATUS_DOWNLOADED:
                suffix = "（已下载）"
            elif status == MODEL_STATUS_BUNDLED:
                suffix = "（随包内置）"
            else:
                suffix = "（未下载）"
                if first_missing < 0:
                    first_missing = idx
            self.model_combo.addItem(f"{item['label']}{suffix}")

        if select_first_missing and first_missing >= 0:
            target_idx = first_missing
        else:
            target_idx = max(0, min(keep_index, len(MODEL_CATALOG) - 1))
        self.model_combo.setCurrentIndex(target_idx)
        self.model_combo.blockSignals(False)
        self._on_model_changed(target_idx)

    def _on_model_changed(self, index: int) -> None:
        if not (0 <= index < len(MODEL_CATALOG)):
            return
        info = MODEL_CATALOG[index]
        self.model_desc_label.setText(info.get("desc", ""))

        is_hf = info.get("source_type", "hf") == "hf"
        self.endpoint_edit.setEnabled(is_hf)
        if not is_hf:
            self.endpoint_edit.setToolTip("MiDaS / iw3 权重使用 GitHub Releases 直链下载，不使用 HF 镜像端点")
        else:
            self.endpoint_edit.setToolTip("支持填写 HuggingFace 镜像端点，失败时自动回退官方源")

        status = self._model_status(info["filename"], info.get("subdir", ""))
        if status == MODEL_STATUS_DOWNLOADED:
            self.download_btn.setText("重新下载")
        elif status == MODEL_STATUS_BUNDLED:
            self.download_btn.setText("下载到用户目录")
        else:
            self.download_btn.setText("开始下载")

    def _start_download(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        idx = self.model_combo.currentIndex()
        info = MODEL_CATALOG[idx] if 0 <= idx < len(MODEL_CATALOG) else MODEL_CATALOG[0]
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
        self.cancel_dl_btn.setEnabled(False)
        self.status_label.setText(msg)
        cur = self.model_combo.currentIndex()
        if ok:
            self.downloaded_any = True
            self.progress_bar.setValue(100)
            self._populate_combo(select_first_missing=False, keep_index=cur)
        else:
            self._on_model_changed(cur)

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
