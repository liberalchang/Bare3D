"""Bare3D 双轨打包脚本（Nuitka 核心编译 + Inno Setup 6 安装包生成）。

支持两种构建模式：
1. --mode lite（基础轻量版）：
   - Nuitka 仅编译 bare3d 核心与 Qt/OpenCV/NumPy，排除重型 PyTorch 包
   - 保留完整 stdlib（含 unittest/asyncio/xml.etree/ctypes.util/logging/cProfile/profile 等）
     与完整 PIL 子模块，确保后续外置 ai_deps 中的 torch/torchvision/timm 等可被正常导入
   - 内置同版本官方 Python 3.13 嵌入式运行时（含 pip）至 dist/python/，未安装 Python 的机器也能安装 AI 依赖
   - 写入 ai_mode.json="lite"，用户首次启动先本地校验，仅在缺失或损坏时安全暂存安装
2. --mode full（离线全量版，约 2.6-3.2 GB）：
   - Nuitka 同样只编译核心代码（避免编译 PyTorch 耗时半小时）
   - 自动将当前环境的 torch/torchvision/timm/einops/easydict 及运行时辅助依赖拷贝至输出目录 ai_deps/
   - Inno Setup 6 自动开启 DiskSpanning 分卷打包（突破 2 GB 单文件上限）

用法示例：
    python scripts/build_nuitka.py --mode lite
    python scripts/build_nuitka.py --mode full
    python scripts/build_nuitka.py --mode lite --skip-iscc
    python scripts/build_nuitka.py --mode lite --ffmpeg-dir D:\\libercode\\Bare3D\\ffmpeg-6.1.1-full_build\\bin
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
BUILD_ROOT = PROJECT_ROOT / "build_dist"
APP_ICON_ICO = SRC_DIR / "bare3d" / "resources" / "bare3d.ico"
INSTALLER_ISS = PROJECT_ROOT / "installer" / "bare3d.iss"
INSTALLER_OUT = PROJECT_ROOT / "release_installers"

# Nuitka 排除编译的重型 AI 包（lite 模式不打包，full 模式以原生目录拷贝至 ai_deps/）
# 注意：绝不能排除 unittest！torch / timm / torch._inductor 运行时强依赖 unittest。
NUITKA_EXCLUDE_MODULES = [
    "torch",
    "torchvision",
    "torchaudio",
    "timm",
    "einops",
    "easydict",
    "safetensors",
    "huggingface_hub",
    "scipy",
    "matplotlib",
    "pytest",
    "tkinter",
    # 深度推理源码包运行时从安装根目录加载，避免被 Nuitka 编译成命名空间包存根后子模块无法导入
    "video_depth_anything",
    "depth_anything_v2",
    "midas",
]

# 外置 ai_deps（torch/torchvision/timm/einops/easydict/huggingface_hub/safetensors/yaml 及深度推理源码）
# 在打包后的 Lite/Full EXE 中运行所需的完整标准库与内置 PIL 包（必须随主程序编译打包）
NUITKA_INCLUDE_PACKAGES = [
    "PIL",
    "unittest",
    "asyncio",
    "xml",
    "logging",
    "ctypes",
    "concurrent",
    "email",
    "html",
    "http",
    "multiprocessing",
    "urllib",
]

NUITKA_INCLUDE_MODULES = [
    "_asyncio",
    "_overlapped",
    "_elementtree",
    "cProfile",
    "profile",
    "pstats",
    "ctypes.util",
    "ctypes.wintypes",
    "xml.etree.ElementTree",
    "xml.etree.ElementPath",
    "calendar",
    "colorsys",
    "configparser",
    "csv",
    "decimal",
    "difflib",
    "dis",
    "fractions",
    "getpass",
    "gettext",
    "gzip",
    "hmac",
    "ipaddress",
    "mimetypes",
    "modulefinder",
    "nturl2path",
    "numbers",
    "pickletools",
    "pprint",
    "quopri",
    "runpy",
    "secrets",
    "shlex",
    "statistics",
    "tarfile",
    "timeit",
    "uuid",
    "zipfile",
]

# full 离线版需从当前 site-packages 复制到 ai_deps/ 的顶层包（按需存在即拷贝）
# 不包含已由 Nuitka 内置编译的 numpy / cv2 / PySide6 / fluentkit / framelesskit / PIL
FULL_MODE_SITE_PACKAGES = [
    "torch",
    "torchgen",
    "functorch",
    "torchvision",
    "timm",
    "einops",
    "easydict",
    "safetensors",
    "huggingface_hub",
    "hf_xet",
    "filelock",
    "fsspec",
    "jinja2",
    "markupsafe",
    "mpmath",
    "networkx",
    "sympy",
    "setuptools",
    "typing_extensions",
    "packaging",
    "yaml",
    "tqdm",
    "click",
    "colorama",
    "anyio",
    "h11",
    "httpcore",
    "httpcore2",
    "httpx",
    "httpx2",
    "sniffio",
    "truststore",
    "requests",
    "urllib3",
    "certifi",
    "charset_normalizer",
    "idna",
    "nvidia",
    "triton",
]

# 需随程序目录一起拷贝的深度推理纯源码目录（无需 Nuitka 编译）
INFERENCE_SOURCE_DIRS = [
    "video_depth_anything",
    "depth_anything_v2",
    "midas",
]


def read_app_version() -> str:
    sys.path.insert(0, str(SRC_DIR))
    from bare3d import __version__

    return __version__


def find_iscc() -> Optional[str]:
    found = shutil.which("ISCC.exe") or shutil.which("ISCC")
    if found:
        return found
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        r"C:\Program Files\Inno Setup 6\ISCC.exe",
    ]
    if local_app_data:
        candidates.append(os.path.join(local_app_data, "Programs", "Inno Setup 6", "ISCC.exe"))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None


def find_ffmpeg_bin_dir(explicit_dir: Optional[str] = None) -> Optional[Path]:
    if explicit_dir:
        cand = Path(explicit_dir)
        if (cand / "ffmpeg.exe").is_file():
            return cand
        if (cand / "bin" / "ffmpeg.exe").is_file():
            return cand / "bin"
        return None
    for item in PROJECT_ROOT.iterdir():
        if item.is_dir() and item.name.lower().startswith("ffmpeg"):
            bin_dir = item / "bin"
            if (bin_dir / "ffmpeg.exe").is_file():
                return bin_dir
    return None


def get_site_packages_dir(python_exe: str) -> Path:
    res = subprocess.run(
        [python_exe, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(res.stdout.strip())


def copy_tree_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".git"),
    )


def copy_full_ai_deps(python_exe: str, dist_dir: Path) -> None:
    site_dir = get_site_packages_dir(python_exe)
    ai_deps_dir = dist_dir / "ai_deps"
    ai_deps_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Full 模式] 正在从 {site_dir} 拷贝 AI 运行时依赖至 {ai_deps_dir} ...")

    copied = 0
    for pkg in FULL_MODE_SITE_PACKAGES:
        pkg_dir = site_dir / pkg
        pkg_py = site_dir / f"{pkg}.py"
        if pkg_dir.is_dir():
            copy_tree_clean(pkg_dir, ai_deps_dir / pkg)
            copied += 1
        elif pkg_py.is_file():
            shutil.copy2(pkg_py, ai_deps_dir / pkg_py.name)
            copied += 1
        # 同步拷贝 dist-info 元数据以便 importlib.metadata 与 RECORD 校验正常识别
        norm_prefix = pkg.replace("-", "_")
        for meta in site_dir.glob("*.dist-info"):
            if not meta.is_dir():
                continue
            dist_name = meta.name[:-10].split("-", 1)[0].replace("-", "_").lower()
            if dist_name == norm_prefix.lower() or (pkg == "yaml" and dist_name == "pyyaml"):
                copy_tree_clean(meta, ai_deps_dir / meta.name)

    print(f"[Full 模式] 已拷贝 {copied} 个 AI 依赖包至 ai_deps/")


def build_nuitka_command(python_exe: str, out_dir: Path) -> List[str]:
    cmd: List[str] = [
        python_exe,
        "-m",
        "nuitka",
        "--standalone",
        "--windows-console-mode=disable",
        "--enable-plugin=pyside6",
        "--include-package=bare3d",
        "--include-package=fluentkit",
        "--include-package=framelesskit",
        "--include-package-data=bare3d",
        "--include-package-data=fluentkit",
        "--include-package-data=framelesskit",
        f"--output-dir={out_dir}",
        "--output-filename=Bare3D.exe",
        "--assume-yes-for-downloads",
    ]
    if APP_ICON_ICO.is_file():
        cmd.append(f"--windows-icon-from-ico={APP_ICON_ICO}")
        cmd.append(f"--include-data-files={APP_ICON_ICO}=bare3d/resources/bare3d.ico")

    for pkg in NUITKA_INCLUDE_PACKAGES:
        cmd.append(f"--include-package={pkg}")

    for mod in NUITKA_INCLUDE_MODULES:
        cmd.append(f"--include-module={mod}")

    for mod in NUITKA_EXCLUDE_MODULES:
        cmd.append(f"--nofollow-import-to={mod}")

    cmd.append(str(PROJECT_ROOT / "run.py"))
    return cmd


def run_nuitka_build(python_exe: str, mode: str, clean: bool, build_root: Optional[Path] = None) -> Path:
    if importlib.util.find_spec("nuitka") is None:
        raise RuntimeError(
            "当前 Python 环境未安装 nuitka，请先执行：\n"
            f"  {python_exe} -m pip install nuitka ordered-set zstandard -i https://mirrors.aliyun.com/pypi/simple/"
        )

    effective_root = build_root or BUILD_ROOT
    out_dir = effective_root / f"Bare3D-{mode}"
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_nuitka_command(python_exe, out_dir)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")

    print(f"[Nuitka] 开始构建 ({mode} 模式，含外置 AI 依赖所需 stdlib 与完整 PIL)...")
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, check=True)

    dist_dir = out_dir / "run.dist"
    if not dist_dir.is_dir():
        raise RuntimeError(f"未找到 Nuitka 输出目录: {dist_dir}")
    return dist_dir


def _download_file(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Bare3D-Build/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as f:
        shutil.copyfileobj(resp, f)


def ensure_bundled_python_runtime(python_exe: str) -> Path:
    """准备与构建 Python 同版本的官方嵌入式运行时（含 pip），缓存于 build_dist/。"""
    cache_root = BUILD_ROOT / "_python_runtime_cache"
    version = subprocess.run(
        [python_exe, "-c", "import platform; print(platform.python_version())"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().splitlines()[-1]
    major, minor = version.split(".")[:2]
    runtime_name = f"python-{version}-embed-amd64"
    runtime_dir = cache_root / runtime_name
    py_exe = runtime_dir / "python.exe"

    def _runtime_ready() -> bool:
        if not py_exe.is_file():
            return False
        try:
            probe = subprocess.run(
                [str(py_exe), "-c", "import pip, ssl, json"],
                capture_output=True,
                timeout=30,
            )
            return probe.returncode == 0
        except Exception:
            return False

    if _runtime_ready():
        return runtime_dir

    cache_root.mkdir(parents=True, exist_ok=True)
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir, ignore_errors=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    zip_path = cache_root / f"{runtime_name}.zip"
    url = f"https://www.python.org/ftp/python/{version}/{runtime_name}.zip"
    if not zip_path.is_file():
        print(f"[Python 运行时] 下载 {url}")
        _download_file(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(runtime_dir)

    pth = runtime_dir / f"python{major}{minor}._pth"
    if pth.is_file():
        lines = [
            line
            for line in pth.read_text(encoding="utf-8").splitlines()
            if line.strip() not in ("import site", "#import site", "Lib\\site-packages", "Lib/site-packages")
        ]
        out_lines: List[str] = []
        for line in lines:
            out_lines.append(line)
            if line.strip() == ".":
                out_lines.append("Lib\\site-packages")
        out_lines.append("import site")
        pth.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    get_pip = cache_root / "get-pip.py"
    if not get_pip.is_file():
        print("[Python 运行时] 下载 get-pip.py")
        _download_file("https://bootstrap.pypa.io/get-pip.py", get_pip)
    print("[Python 运行时] 为内置 Python 引导安装 pip ...")
    res = subprocess.run(
        [str(py_exe), str(get_pip), "--no-warn-script-location"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0 or not _runtime_ready():
        raise RuntimeError(f"内置 Python pip 引导失败: {res.stdout}\n{res.stderr}")
    return runtime_dir


def bundle_python_runtime(python_exe: str, dist_dir: Path) -> None:
    src = ensure_bundled_python_runtime(python_exe)
    dst = dist_dir / "python"
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    print(f"[资源] 已内置 Python {src.name} 运行时: {dst}")


def assemble_runtime_assets(
    dist_dir: Path,
    python_exe: str,
    mode: str,
    include_ffmpeg: bool,
    ffmpeg_dir: Optional[str] = None,
) -> None:
    # 1. 写入构建模式标记，供软件启动时识别 lite / full 与 Python ABI
    py_abi = f"py{sys.version_info.major}{sys.version_info.minor}"
    try:
        res = subprocess.run(
            [python_exe, "-c", "import sys; print(f'py{sys.version_info.major}{sys.version_info.minor}')"],
            capture_output=True,
            text=True,
            check=True,
        )
        if res.stdout.strip():
            py_abi = res.stdout.strip().splitlines()[-1]
    except Exception:
        pass
    marker = dist_dir / "ai_mode.json"
    marker.write_text(
        json.dumps(
            {
                "mode": mode,
                "python_abi": py_abi,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. 拷贝深度推理源码包（video_depth_anything / depth_anything_v2 / midas）
    for folder_name in INFERENCE_SOURCE_DIRS:
        src_folder = PROJECT_ROOT / folder_name
        if src_folder.is_dir():
            copy_tree_clean(src_folder, dist_dir / folder_name)
            print(f"[资源] 已拷贝推理包: {folder_name}")

    # 3. 创建空模型目录结构（包含 models/stereo/ 占位说明）
    stereo_dir = dist_dir / "models" / "stereo"
    stereo_dir.mkdir(parents=True, exist_ok=True)
    readme_stereo = stereo_dir / "README.txt"
    readme_stereo.write_text(
        "将开源神经立体合成模型（如 iw3_mlbw_l2_d1_20250627.pth）放置在此目录即可在深度图版自动启用。\n"
        "也可在程序内「下载模型」弹窗中选择「立体合成」条目一键下载（约 1 MB）。\n",
        encoding="utf-8",
    )

    # 4. 拷贝 FFmpeg（确保视差/裁剪/合并开箱即用）
    if include_ffmpeg:
        ff_bin = find_ffmpeg_bin_dir(ffmpeg_dir)
        if ff_bin is not None:
            dst_ff = dist_dir / "ffmpeg" / "bin"
            dst_ff.mkdir(parents=True, exist_ok=True)
            for exe_name in ("ffmpeg.exe", "ffprobe.exe"):
                src_exe = ff_bin / exe_name
                if src_exe.is_file():
                    shutil.copy2(src_exe, dst_ff / exe_name)
            print(f"[资源] 已内置 FFmpeg: {dst_ff}")
        else:
            print("[提示] 未找到 ffmpeg-*/bin/ffmpeg.exe，跳过内置 FFmpeg")

    # 5. 内置同版本 Python 运行时（含 pip），确保 Lite 安装版在未安装 Python 的机器上也能安装 AI 依赖
    try:
        bundle_python_runtime(python_exe, dist_dir)
    except Exception as exc:
        print(f"[警告] 内置 Python 运行时准备失败（Lite 安装 AI 依赖仍可依赖系统 Python {sys.version_info.major}.{sys.version_info.minor}）: {exc}")

    # 6. full 离线版额外拷贝 AI 运行时依赖至 ai_deps/
    if mode == "full":
        copy_full_ai_deps(python_exe, dist_dir)


def run_inno_setup(
    dist_dir: Path,
    mode: str,
    version: str,
    installer_out: Optional[Path] = None,
) -> Optional[Path]:
    if not INSTALLER_ISS.is_file():
        raise FileNotFoundError(f"未找到 Inno Setup 脚本: {INSTALLER_ISS}")

    iscc = find_iscc()
    if not iscc:
        print(
            "\n[提示] 未检测到 Inno Setup 6 (ISCC.exe)，已跳过安装包生成。\n"
            "  安装 Inno Setup 6 后重新运行即可：winget install JRSoftware.InnoSetup\n"
            f"  当前可直接运行便携目录：{dist_dir / 'Bare3D.exe'}"
        )
        return None

    out_dir = installer_out or INSTALLER_OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        iscc,
        f"/DBuildMode={mode}",
        f"/DAppVersion={version}",
        f"/DSourceDir={dist_dir.resolve()}",
        f"/DOutputDir={out_dir.resolve()}",
    ]
    if APP_ICON_ICO.is_file():
        cmd.append(f"/DAppIconPath={APP_ICON_ICO}")
    cmd.append(str(INSTALLER_ISS))
    print(f"[Inno Setup 6] 正在打包安装程序 ({mode} 模式)...")
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Bare3D 双轨打包脚本（Nuitka + Inno Setup 6）")
    parser.add_argument(
        "--mode",
        choices=("lite", "full"),
        default="lite",
        help="lite=基础轻量版（首次启动国内源自动装 AI 依赖）；full=全量离线版（内置 PyTorch 分卷打包）",
    )
    parser.add_argument("--python-exe", default=sys.executable, help="用于构建的 Python 解释器路径")
    parser.add_argument("--no-ffmpeg", action="store_true", help="不内置 ffmpeg.exe 与 ffprobe.exe")
    parser.add_argument("--ffmpeg-dir", default="", help="显式指定 ffmpeg bin 目录（只读拷贝）")
    parser.add_argument("--output-dir", default="", help="自定义 Nuitka 构建输出根目录")
    parser.add_argument("--installer-out", default="", help="自定义 Inno Setup 安装包输出目录")
    parser.add_argument("--skip-iscc", action="store_true", help="仅生成 Nuitka 便携目录，不调用 Inno Setup 6")
    parser.add_argument("--clean", action="store_true", help="构建前清空旧的构建目录")
    args = parser.parse_args()

    version = read_app_version()
    print(f"=== Bare3D v{version} 构建启动 | 模式: {args.mode} ===")

    build_root = Path(args.output_dir).resolve() if args.output_dir else None
    installer_out = Path(args.installer_out).resolve() if args.installer_out else None

    dist_dir = run_nuitka_build(args.python_exe, args.mode, args.clean, build_root=build_root)
    assemble_runtime_assets(
        dist_dir=dist_dir,
        python_exe=args.python_exe,
        mode=args.mode,
        include_ffmpeg=not args.no_ffmpeg,
        ffmpeg_dir=args.ffmpeg_dir or None,
    )

    if not args.skip_iscc:
        out = run_inno_setup(dist_dir, args.mode, version, installer_out=installer_out)
        if out is not None:
            print(f"\n[完成] Inno Setup 6 安装包已输出至: {out}")
    else:
        print(f"\n[完成] Nuitka 便携目录已生成: {dist_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
