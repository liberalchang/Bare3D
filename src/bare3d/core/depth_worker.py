"""多引擎 AI 深度估计模块（支持 MiDaS v3.1、Depth Anything V2、Video Depth Anything / oVDA 时序引擎与 TorchScript）。"""

from __future__ import annotations

import gc
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
from PySide6.QtCore import QThread, Signal

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int], None]
CancelCheck = Callable[[], bool]

NO_MODEL_PLACEHOLDER = "未找到模型（请将 .pt/.pth 放入 models 目录）"

FAMILY_MIDAS = "midas"
FAMILY_DEPTH_ANYTHING_V2 = "depth_anything_v2"
FAMILY_VIDEO_DEPTH_ANYTHING = "video_depth_anything"
FAMILY_TORCHSCRIPT = "torchscript"

_VDA_WEIGHT_INIT_LOCK = threading.RLock()


def _construct_vda_model(cls, cfg: dict, mod_name: str):
    """构建 VDA 网络时跳过随机权重初始化：随后加载的完整 checkpoint 会覆盖全部参数。"""
    dino_cls = None
    orig_init = None
    if mod_name.startswith("video_depth_anything"):
        try:
            import video_depth_anything.dinov2 as dino_mod

            dino_cls = getattr(dino_mod, "DinoVisionTransformer", None)
            orig_init = getattr(dino_cls, "init_weights", None) if dino_cls is not None else None
        except Exception:
            dino_cls = None
    if dino_cls is None or orig_init is None:
        return cls(**cfg)
    with _VDA_WEIGHT_INIT_LOCK:
        dino_cls.init_weights = lambda self: None
        try:
            return cls(**cfg)
        finally:
            dino_cls.init_weights = orig_init


def detect_model_family(model_name: str) -> str:
    """根据模型文件名自动识别所属深度引擎家族。"""
    low = model_name.lower()
    if "video_depth_anything" in low or "ovda" in low or "vda_" in low or low.startswith("vda"):
        return FAMILY_VIDEO_DEPTH_ANYTHING
    if "depth_anything" in low or "depth-anything" in low or "dav2" in low:
        return FAMILY_DEPTH_ANYTHING_V2
    if any(k in low for k in ("dpt_", "midas_", "openvino_midas")):
        return FAMILY_MIDAS
    return FAMILY_TORCHSCRIPT


def infer_da_encoder(model_name: str) -> str:
    """从 Depth Anything V2 / VDA 文件名推断编码器规格（vits / vitb / vitl / vitg）。"""
    low = model_name.lower()
    for enc in ("vitg", "vitl", "vitb", "vits"):
        if enc in low:
            return enc
    if "large" in low:
        return "vitl"
    if "base" in low:
        return "vitb"
    return "vits"


MODEL_DESCRIPTIONS: dict[str, str] = {
    "video_depth_anything_vits": "默认推荐主力：视频时序防闪烁，速度最快、显存占用低（约 2–4 GB），日常长视频首选。",
    "video_depth_anything_vitb": "进阶视频时序模型：比 Small 层次更细腻、动态场景更稳，推荐 6–8 GB 显存。",
    "video_depth_anything_vitl": "旗舰视频时序模型：远近层次与边缘一致性最强，耗时与显存较高，推荐 10 GB+ 显存。",
    "depth_anything_v2_vits": "轻量高速单帧深度：体积最小、推理极快（低显存友好），适合短片预览；复杂镜头依赖 EMA 防闪烁。",
    "depth_anything_v2_vitb": "均衡单帧深度：细节明显优于 Small，适合人物与风景特写，推荐 6 GB+ 显存。",
    "depth_anything_v2_vitl": "高精度单帧深度：静态画面与复杂纹理锐利度极高，推荐 8–12 GB 显存。",
    "dpt_swin2_base_384": "MiDaS 均衡模型：通用场景兼容性好，显存与速度适中，适合对比调试。",
    "dpt_swin2_large_384": "MiDaS 经典主力：远近过渡自然、立体感强，显存需求约 6–8 GB。",
    "dpt_beit_large_512": "MiDaS 最高分辨率模型（512×512）：细节精细但推理较慢、显存占用高（推荐 10 GB+）。",
}


def describe_model(model_name: str) -> str:
    """返回深度估计模型的简明推荐说明（优先精确匹配，其次按家族与规格兜底）。"""
    clean = (model_name or "").strip()
    if not clean:
        return "请先下载或将深度估计模型权重（.pt / .pth）放入模型目录。"
    key = os.path.splitext(clean)[0].lower()
    if key in MODEL_DESCRIPTIONS:
        return MODEL_DESCRIPTIONS[key]

    fam = detect_model_family(key)
    enc = infer_da_encoder(key)
    size_note = {
        "vits": "轻量高速、低显存友好",
        "vitb": "均衡画质与速度（推荐 6–8 GB 显存）",
        "vitl": "高精度大模型（推荐 8–12 GB 显存）",
        "vitg": "超大规模模型（需高显存 GPU）",
    }.get(enc, "")
    if fam == FAMILY_VIDEO_DEPTH_ANYTHING:
        return f"视频时序深度模型（VDA/oVDA）：原生跨帧一致性强、防闪烁表现好 · {size_note}。"
    if fam == FAMILY_DEPTH_ANYTHING_V2:
        return f"单帧高精度深度模型（DA-V2）：锐利度高，建议配合 EMA 防闪烁使用 · {size_note}。"
    if fam == FAMILY_MIDAS:
        return "MiDaS 通用单帧深度模型：立体过渡自然，建议配合 EMA 防闪烁与时序平滑使用。"
    return "自定义 TorchScript / PyTorch 深度模型：请确保输入输出格式与推理管线兼容。"


def _is_packaged() -> bool:
    return bool(getattr(sys, "frozen", False) or "__compiled__" in globals())


def _get_app_root_dir() -> Path:
    """返回应用根目录：打包版为可执行文件所在目录，源码运行时为仓库根目录。"""
    if _is_packaged():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def _collect_search_dirs(models_dir: str, extra_dirs: Optional[List[str]] = None) -> List[str]:
    dirs: List[str] = []
    seen: set[str] = set()
    for raw in [models_dir, *(extra_dirs or [])]:
        if not raw:
            continue
        norm = os.path.normcase(os.path.abspath(raw))
        if norm not in seen:
            seen.add(norm)
            dirs.append(raw)
    return dirs


def resolve_model_file(
    models_dir: str, model_type: str, extra_dirs: Optional[List[str]] = None
) -> Optional[str]:
    """在主目录与附加只读目录中按优先级解析模型权重文件。"""
    stems = ["depth_anything_v2"] if model_type == "Depth-Anything-V2" else [model_type]
    for directory in _collect_search_dirs(models_dir, extra_dirs):
        if not os.path.isdir(directory):
            continue
        for stem in stems:
            for ext in (".pt", ".pth"):
                p = os.path.join(directory, f"{stem}{ext}")
                if os.path.isfile(p):
                    return p
    return None


def scan_local_models(models_dir: str, extra_dirs: Optional[List[str]] = None) -> List[str]:
    """扫描主模型目录与附加目录中的 .pt / .pth 模型文件，去重后按推荐顺序返回。"""
    found: List[str] = []
    for directory in _collect_search_dirs(models_dir, extra_dirs):
        if not os.path.isdir(directory):
            continue
        try:
            entries = sorted(os.listdir(directory))
        except OSError:
            continue
        for name in entries:
            full = os.path.join(directory, name)
            if os.path.isfile(full) and name.lower().endswith((".pt", ".pth")):
                stem = os.path.splitext(name)[0]
                if stem not in found:
                    found.append(stem)

    # 排序优先级：VDA/oVDA（视频时序模型） > Depth Anything V2 > MiDaS Swin2 > 其余模型
    def _priority(stem: str) -> tuple[int, str]:
        fam = detect_model_family(stem)
        if fam == FAMILY_VIDEO_DEPTH_ANYTHING:
            return (0, stem)
        if fam == FAMILY_DEPTH_ANYTHING_V2:
            return (1, stem)
        if stem == "dpt_swin2_large_384":
            return (2, stem)
        if fam == FAMILY_MIDAS:
            return (3, stem)
        return (4, stem)

    found.sort(key=_priority)
    return found


class DepthEstimator:
    """无 UI 依赖的可插拔深度学习深度图生成器。

    自动按模型名称路由到对应引擎：
    - Video Depth Anything / oVDA（视频时序深度引擎）
    - Depth Anything V2（高精度单帧深度引擎，支持本地 depth_anything_v2 源码或 TorchScript）
    - MiDaS v3.1（内置 midas/ 推理源码，全面兼容 timm 1.x 与 CUDA FP16）
    - 通用 TorchScript / nn.Module 兜底
    """

    def __init__(
        self,
        models_dir: str,
        model_type: str,
        hardware_accel: str = "cpu",
        extra_models_dirs: Optional[List[str]] = None,
    ) -> None:
        self.models_dir = models_dir
        self.extra_models_dirs = list(extra_models_dirs or [])
        self.model_type = model_type
        self.hardware_accel = hardware_accel.lower()
        self.family = detect_model_family(model_type)
        self.model = None
        self.transform = None
        self.device = None
        self.backend_mode: str = "unknown"  # midas | da_v2 | vda_stream | torch_generic
        self._da_input_size: int = 518

    def _resolve_model_path(self) -> Optional[str]:
        return resolve_model_file(self.models_dir, self.model_type, extra_dirs=self.extra_models_dirs)

    def _ensure_project_on_path(self) -> Path:
        project_root = _get_app_root_dir()
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        return project_root

    def _try_load_vda(self, model_path: str, device, log: Optional[LogCallback]) -> bool:
        """加载视频时序深度模型（Video Depth Anything / oVDA）。"""
        import torch

        self._ensure_project_on_path()
        encoder = infer_da_encoder(self.model_type)

        # 1. 尝试本地 video_depth_anything / ovda 源码包
        for mod_name, cls_name in (
            ("video_depth_anything.video_depth_stream", "VideoDepthAnything"),
            ("video_depth_anything.video_depth", "VideoDepthAnything"),
            ("ovda.model", "OnlineVideoDepthAnything"),
        ):
            try:
                module = __import__(mod_name, fromlist=[cls_name])
                cls = getattr(module, cls_name)
                model_configs = {
                    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
                    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
                    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
                }
                cfg = model_configs.get(encoder, model_configs["vits"])
                model = _construct_vda_model(cls, cfg, mod_name)
                state = torch.load(model_path, map_location="cpu", weights_only=False)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                missing, _ = model.load_state_dict(state, strict=False)
                if missing and log:
                    log(f"警告: {self.model_type} 权重缺少 {len(missing)} 个参数，可能影响推理效果")
                self.model = model.to(device).eval()
                self.backend_mode = "vda_stream"
                if log:
                    log(f"已通过视频时序引擎 ({mod_name}) 加载模型: {self.model_type} ({encoder})")
                return True
            except ImportError as exc:
                if log:
                    log(f"导入推理源码包 {mod_name} 失败: {exc}")
                continue
            except Exception as exc:
                if log:
                    log(f"尝试通过 {mod_name} 加载 {self.model_type} 失败: {exc}")

        return False

    def _try_load_depth_anything_v2(self, model_path: str, device, log: Optional[LogCallback]) -> bool:
        """加载 Depth Anything V2 模型（支持本地 depth_anything_v2 包或 TorchScript）。"""
        import torch

        self._ensure_project_on_path()
        encoder = infer_da_encoder(self.model_type)
        model_configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
            "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
        }

        try:
            from depth_anything_v2.dpt import DepthAnythingV2

            cfg = model_configs.get(encoder, model_configs["vits"])
            model = DepthAnythingV2(**cfg)
            state = torch.load(model_path, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=True)
            self.model = model.to(device).eval()
            self.backend_mode = "da_v2"
            if log:
                log(f"已通过 Depth Anything V2 加载模型: {self.model_type} ({encoder})")
            return True
        except ImportError:
            if log:
                log("未检测到 depth_anything_v2 源码包，尝试 TorchScript / 通用 PyTorch 方式加载...")
        except Exception as exc:
            if log:
                log(f"Depth Anything V2 原生加载器失败 ({exc})，尝试通用加载...")

        return False

    def _try_load_midas(self, model_path: str, device, log: Optional[LogCallback]) -> bool:
        """加载 MiDaS v3.1 模型。"""
        project_root = self._ensure_project_on_path()
        if not (project_root / "midas").exists():
            return False

        try:
            from midas.model_loader import load_model as midas_load_model

            self.model, self.transform, net_w, net_h = midas_load_model(
                device=device,
                model_path=model_path,
                model_type=self.model_type,
                optimize=False,
            )
            self.backend_mode = "midas"
            self.model.eval()
            if log:
                log(f"已通过 MiDaS 加载模型: {self.model_type} (输入尺寸 {net_w}x{net_h})")
            return True
        except Exception as exc:
            if log:
                log(f"MiDaS 加载器不可用 ({exc})，尝试通用 PyTorch 加载...")
            return False

    def load_model(self, log: Optional[LogCallback] = None) -> bool:
        try:
            import torch
        except ImportError as exc:
            if log:
                log(f"缺少深度图推理依赖（需安装 torch / torchvision / opencv-python）: {exc}")
            return False

        self.device = torch.device(
            "cuda" if ("cuda" in self.hardware_accel and torch.cuda.is_available()) else "cpu"
        )
        if log:
            log(
                f"深度模型推理设备: {self.device} (CUDA 可用: {torch.cuda.is_available()}) · "
                f"识别引擎: {self.family}"
            )

        model_path = self._resolve_model_path()
        if not model_path:
            if log:
                log(f"未找到模型权重文件: {self.model_type}（目录: {self.models_dir}）")
            return False

        # 按识别到的模型家族优先调用对应加载器
        if self.family == FAMILY_VIDEO_DEPTH_ANYTHING:
            if self._try_load_vda(model_path, self.device, log):
                return True
        elif self.family == FAMILY_DEPTH_ANYTHING_V2:
            if self._try_load_depth_anything_v2(model_path, self.device, log):
                return True
        elif self.family == FAMILY_MIDAS:
            if self._try_load_midas(model_path, self.device, log):
                return True

        # 通用兜底：TorchScript 或完整 nn.Module
        try:
            try:
                loaded = torch.jit.load(model_path, map_location=self.device)
            except Exception:
                loaded = torch.load(model_path, map_location=self.device, weights_only=False)

            if not isinstance(loaded, torch.nn.Module):
                if log:
                    if self.family == FAMILY_VIDEO_DEPTH_ANYTHING:
                        log(
                            "该文件为 Video Depth Anything / oVDA 权重字典，请将对应推理源码目录放入项目根目录，"
                            "或导出为 TorchScript (.pt) 后使用。"
                        )
                    elif self.family == FAMILY_DEPTH_ANYTHING_V2:
                        log(
                            "该文件为 Depth Anything V2 权重字典，请将 depth_anything_v2/ 目录放入项目根目录，"
                            "或导出为 TorchScript (.pt) 后使用。"
                        )
                    else:
                        log("模型文件仅包含 state_dict 而非完整网络结构，请确认对应推理包已就绪。")
                return False

            self.model = loaded.to(self.device)
            self.model.eval()

            from PIL import Image
            from torchvision import transforms

            input_sz = self._da_input_size if self.family in (FAMILY_DEPTH_ANYTHING_V2, FAMILY_VIDEO_DEPTH_ANYTHING) else 384
            self.transform = transforms.Compose(
                [
                    transforms.Lambda(lambda arr: Image.fromarray(arr)),
                    transforms.Resize((input_sz, input_sz)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            self.backend_mode = "torch_generic"
            if log:
                log(f"已通过通用 PyTorch / TorchScript 加载模型: {os.path.basename(model_path)} (输入 {input_sz}x{input_sz})")
            return True
        except Exception as exc:
            if log:
                log(f"加载深度模型失败: {exc}\n{traceback.format_exc()}")
            return False

    def release(self, log: Optional[LogCallback] = None) -> None:
        """显式释放深度模型权重与 CUDA 显存缓存，避免后续阶段内存/显存峰值叠加。"""
        self.model = None
        self.transform = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if log:
            log("已释放深度模型与 GPU 显存缓存")

    def infer_frame(self, img_bgr: np.ndarray) -> np.ndarray:
        import cv2
        import torch

        h, w = img_bgr.shape[:2]
        use_cuda_amp = self.device is not None and self.device.type == "cuda"

        # 1. Video Depth Anything / oVDA 流式单帧推理接口（需输入 RGB）
        if self.backend_mode == "vda_stream":
            img_rgb_vda = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            with torch.inference_mode():
                if hasattr(self.model, "infer_video_depth_one"):
                    depth = self.model.infer_video_depth_one(
                        img_rgb_vda, input_size=self._da_input_size, device=str(self.device), fp32=not use_cuda_amp
                    )
                    depth = np.asarray(depth, dtype=np.float32)
                    if depth.shape[:2] != (h, w):
                        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
                    return depth

        # 2. Depth Anything V2 原生推理接口
        if self.backend_mode == "da_v2" and hasattr(self.model, "infer_image"):
            with torch.inference_mode():
                if use_cuda_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        depth = self.model.infer_image(img_bgr, input_size=self._da_input_size)
                else:
                    depth = self.model.infer_image(img_bgr, input_size=self._da_input_size)
            depth = np.asarray(depth, dtype=np.float32)
            if depth.shape[:2] != (h, w):
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
            return depth

        # 3. MiDaS / 通用 PyTorch 推理
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if self.backend_mode == "midas":
            img_input = img_rgb.astype(np.float32) / 255.0
            sample = self.transform({"image": img_input})["image"]
            input_batch = torch.from_numpy(sample) if isinstance(sample, np.ndarray) else sample
        else:
            input_batch = self.transform(img_rgb)

        if input_batch.ndim == 3:
            input_batch = input_batch.unsqueeze(0)

        param = next(self.model.parameters())
        use_amp = param.device.type == "cuda"
        input_batch = input_batch.to(device=param.device, dtype=param.dtype, non_blocking=use_amp)

        with torch.inference_mode():
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = self.model(input_batch)
            else:
                pred = self.model(input_batch)
            if isinstance(pred, dict):
                pred = pred.get("out", next(iter(pred.values())))
            elif isinstance(pred, (list, tuple)):
                pred = pred[-1]
            pred = pred.squeeze()
            depth = pred.float().cpu().numpy()

        del input_batch, pred
        if depth.shape[:2] != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
        return depth

    def run_directory(
        self,
        frames_dir: str,
        depth_dir: str,
        log: Optional[LogCallback] = None,
        progress: Optional[ProgressCallback] = None,
        is_cancelled: Optional[CancelCheck] = None,
    ) -> bool:
        try:
            import cv2
            import torch
        except ImportError as exc:
            if log:
                log(f"缺少深度图推理依赖: {exc}")
            return False

        os.makedirs(depth_dir, exist_ok=True)
        frame_files = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".png")))
        total = len(frame_files)
        if total == 0:
            if log:
                log("未找到待处理的帧图像")
            return False

        if not self.load_model(log=log):
            return False

        use_cuda = self.device is not None and self.device.type == "cuda"
        if log:
            mode_note = "（CUDA FP16 混合精度）" if use_cuda else "（CPU）"
            log(f"开始逐帧生成深度图，共 {total} 帧 {mode_note}...")

        try:
            for idx, filename in enumerate(frame_files):
                if is_cancelled and is_cancelled():
                    if log:
                        log("用户已取消深度图生成")
                    return False

                img = cv2.imread(os.path.join(frames_dir, filename))
                if img is None:
                    continue

                depth_map = self.infer_frame(img)
                depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                out_name = f"{os.path.splitext(filename)[0]}_depth.png"
                cv2.imwrite(os.path.join(depth_dir, out_name), depth_norm)

                if use_cuda and (idx + 1) % 100 == 0:
                    torch.cuda.empty_cache()

                pct = int((idx + 1) / total * 100)
                if progress:
                    progress(pct)
                if log and ((idx + 1) % 20 == 0 or (idx + 1) == total):
                    log(f"深度图进度: {idx + 1}/{total} 帧 ({pct}%)")

            return True
        finally:
            self.release(log=log)


class DepthMapWorker(QThread):
    """独立深度图生成后台线程。"""

    progress_updated = Signal(int)
    log_message = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(
        self,
        frames_dir: str,
        depth_dir: str,
        models_dir: str,
        model_type: str,
        hardware_accel: str = "cpu",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.frames_dir = frames_dir
        self.depth_dir = depth_dir
        self.estimator = DepthEstimator(models_dir, model_type, hardware_accel)
        self._cancelled = False

    def stop(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        ok = self.estimator.run_directory(
            frames_dir=self.frames_dir,
            depth_dir=self.depth_dir,
            log=self.log_message.emit,
            progress=self.progress_updated.emit,
            is_cancelled=lambda: self._cancelled,
        )
        self.finished_signal.emit(ok, "深度图生成完成" if ok else "深度图生成失败或已取消")
