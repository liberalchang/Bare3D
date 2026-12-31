# Bare3D · 裸眼 3D 视频工作室

统一整合**视差版（时间偏移批量转换）**与**深度图版（AI 深度估计 + 立体视图合成）**的 Windows 桌面裸眼 3D 视频制作工具。

界面基于 [`PySide6-Fluent-Kit`](https://github.com/liberalchang/PySide6-Fluent-Kit) 构建，采用原生 Fluent Design 卡片式布局与多线程异步流水线架构。

## 核心功能

- **视差版 3D（快速批量转换）**
  - 支持单文件与整文件夹批量导入，实时显示单文件 FFmpeg 帧级进度
  - 自定义时间偏移（内置短片 `30ms` / 电视剧 `20ms` 快捷预设）
  - 可选中间黑色分隔线与线宽调节、底部标记水印（内置默认水印 / 自定义图片 / 缩放与实时预览）
  - 支持 `CPU (libx264) / NVIDIA NVENC / AMD AMF / Intel QSV` 编码加速，4K 宽幅自动切换 HEVC，硬件编码失败自动回退 CPU
- **深度图版 3D（AI 景深立体转换）**
  - **三线程异步零落盘流式管线**：解码 → AI 深度估计与时序稳定 → GPU/多核立体视差合成 → FFmpeg 编码直出，无需海量临时帧磁盘空间
  - 支持 **Video-Depth-Anything**、**Depth-Anything-V2** 与 **MiDaS** 系列模型，内置**模型下载弹窗**一键下载权重
  - 支持 **iw3 MLBW 神经立体合成**（约 1 MB 官方权重，可在下载弹窗中一键下载至 `models/stereo/`），未放置时自动回退 GPU 高质量重映射
  - 支持**单帧立体预览弹窗**实时调节视差强度、汇聚平面、边缘膨胀与空洞修补
  - 硬件编码失败自动无缝回退 CPU（无需重载深度模型），取消任务自动清理未完成输出文件
- **左右眼视频合并**：将任意左眼与右眼视频水平拼接为并排 3D 视频，支持自定义黑线分隔。
- **视频比例裁切**：基于 `ffprobe` 自动识别分辨率与旋转矩阵，支持 5 种裁切方式与常用比例预设。
- **硬件一键优化与诊断**：后台非阻塞探测本机 GPU、FFmpeg 编解码器与 PyTorch CUDA 状态，支持一键应用最优硬件配置与多标签诊断报告。
- **在线检查更新与静默升级**：基于 GitHub Releases API（触发 403 匿名限流时自动切换网页免限流兜底），支持自定义下载加速前缀、流式进度条弹窗与 Inno Setup 6 静默覆盖升级并自动重启。

## 项目架构

```text
Bare3D/
├── run.py                          # 根目录快捷启动脚本
├── pyproject.toml                  # 项目元数据与依赖声明
├── requirements.txt                # Python 依赖清单
├── installer/
│   └── bare3d.iss                  # Inno Setup 6 安装与静默升级脚本
├── scripts/
│   └── build_nuitka.py             # Nuitka + Inno Setup 6 双模式打包脚本
├── tests/
│   └── test_core.py                # 核心管线、硬件、AI 环境与更新器回归测试
├── video_depth_anything/           # Video-Depth-Anything 模型推理代码
├── depth_anything_v2/              # Depth-Anything-V2 模型推理代码
├── midas/                          # MiDaS / DPT 模型推理代码
└── src/bare3d/
    ├── app.py                      # 应用入口、Win32 任务栏图标与 Fluent 主题初始化
    ├── config/
    │   └── app_config.py           # 全局配置模型与 JSON 持久化
    ├── resources/
    │   ├── bare3d.ico              # 多尺寸 Windows 应用图标
    │   └── icons.py                # 内置图标、默认水印与任务栏图标设置
    ├── core/
    │   ├── ai_env_manager.py       # 外置 AI 依赖挂载、驱动检测与国内源安装器
    │   ├── updater.py              # GitHub Releases 更新检查、下载与静默升级引擎
    │   ├── hardware.py             # FFmpeg / CUDA / GPU 硬件探测与最优配置计算
    │   ├── ffmpeg_service.py       # 统一 FFmpeg/FFprobe 服务、合并与裁切线程
    │   ├── parallax_worker.py      # 视差版批量转换引擎
    │   ├── depth_worker.py         # AI 深度图估计引擎
    │   ├── temporal_depth.py       # 时序深度稳定与切镜检测
    │   ├── stereo_worker.py        # GPU/CPU 立体视图合成引擎
    │   ├── depth_pipeline.py       # 三线程零落盘深度管线编排器
    │   ├── crop_calculator.py      # 视频裁切参数纯函数计算
    │   └── subprocess_utils.py     # Windows 隐藏控制台与安全进程树终止
    └── ui/
        ├── main_window.py          # FluentWindow 主窗口、居中显示与启动后台检测
        ├── widgets/                # AI 环境安装、模型下载、单帧预览、更新、GPU 诊断、水印预览弹窗
        └── views/                  # 视差 / 深度图 / 合并 / 裁切 / 日志 / 设置页面
```

## 源码部署与启动

### 1. 环境要求

- **操作系统**：Windows 10 / 11（64 位）
- **Python**：3.10 ～ 3.13（推荐 3.12 或 3.13）
- **FFmpeg**：将 `ffmpeg.exe` / `ffprobe.exe` 加入系统 `PATH`，或在软件「系统设置」中手动指定路径（若项目根目录存在 `ffmpeg*/bin/ffmpeg.exe` 也会自动识别）
- **显卡（可选）**：NVIDIA 独显（驱动 ≥ 520 可启用 PyTorch CUDA 与 NVENC 硬件加速）

### 2. 克隆仓库并安装依赖

```powershell
git clone https://github.com/liberalchang/Bare3D.git
cd Bare3D

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1) 安装核心 UI 与基础依赖（视差版 3D、左右眼合并、视频裁切即可直接运行）
pip install PySide6 PySide6-Fluent-Kit numpy Pillow opencv-python

# 2) 如需使用深度图版 3D，按本机 NVIDIA 驱动安装对应 CUDA 版 PyTorch（勿混用 --extra-index-url 以防拉取 CPU 版）
# 驱动 >= 560 推荐 cu126；无 NVIDIA 显卡可直接 pip install torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3) 安装深度模型推理辅助依赖（timm 使用 --no-deps 避免覆盖已装的 CUDA 版 torch）
pip install huggingface-hub pyyaml safetensors einops easydict
pip install --no-deps timm
```

### 3. 启动与运行测试

```powershell
# 启动桌面应用
.\.venv\Scripts\python.exe run.py

# 运行核心单元测试
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 运行整体功能自检（不含耗时视频合成），输出 JSON 报告
.\.venv\Scripts\python.exe run.py --self-test build_dist\self_test_source.json
```

完整测试范围、用例标准与准出条件见 [`docs/测试文档与标准.md`](docs/测试文档与标准.md)。安装版同样支持 `Bare3D.exe --self-test <report.json>`。

## 编译打包与发布

项目内置 `scripts/build_nuitka.py`，采用 **Nuitka 独立编译 + Inno Setup 6 安装向导** 方案，支持轻量版与离线全量版两种模式。

### 1. 打包前置准备

1. 在项目虚拟环境中安装 Nuitka：
   ```powershell
   .\.venv\Scripts\python.exe -m pip install nuitka
   ```
2. 安装 **Inno Setup 6**（脚本会自动在 `PATH` 及 `C:\Program Files (x86)\Inno Setup 6\ISCC.exe` 中查找编译器）。
3. 如需将 FFmpeg 一并打入安装包，在项目根目录放置解压后的 `ffmpeg-*/bin/`（包含 `ffmpeg.exe` 与 `ffprobe.exe`），打包脚本会自动识别并拷贝。

### 2. 构建命令与模式对比

| 模式 | 命令 | 典型体积 | 说明 |
| :--- | :--- | :--- | :--- |
| **轻量版 (`lite`)** | `.\.venv\Scripts\python.exe scripts/build_nuitka.py --mode lite` | ~100–300 MB | 不打包 PyTorch，但内置同版本 Python 3.13 运行时（含 pip）；用户首次启动自动检测本机显卡驱动，通过国内镜像源将匹配版 PyTorch 安装至独立目录，无需本机预装 Python |
| **离线全量版 (`full`)** | `.\.venv\Scripts\python.exe scripts/build_nuitka.py --mode full` | ~2.6–3.2 GB | 自动将当前环境的 `torch` 与推理依赖拷贝至 `ai_deps/`，并开启 Inno Setup `DiskSpanning=yes` 分卷打包，开箱即用 |
| **仅 Nuitka 编译** | `.\.venv\Scripts\python.exe scripts/build_nuitka.py --mode lite --skip-iscc` | — | 仅生成绿色版目录 `build_dist/<mode>/Bare3D.dist/`，跳过 Inno Setup 打包 |

打包产物输出位置：
- **绿色版目录**：`build_dist/Bare3D-<mode>/run.dist/Bare3D.exe`
- **安装包文件**：`release_installers/Bare3D-<版本号>-<mode>-setup.exe`（`full` 模式同时生成分卷 `.bin` 文件）
- **隔离构建选项**：可通过 `--ffmpeg-dir`、`--output-dir`、`--installer-out` 指定独立输出路径，避免覆盖已有发布包

### 3. 发布到 GitHub Releases（对接在线更新）

1. 递增版本号：同步更新 `pyproject.toml` 中的 `version` 与 `src/bare3d/__init__.py` 中的 `__version__`。
2. 执行 `build_nuitka.py` 生成新版安装包，保留默认命名规则 `Bare3D-<版本号>-lite-setup.exe` / `Bare3D-<版本号>-full-setup.exe`（客户端在线更新会按当前安装模式自动匹配）。
3. 推送代码并通过 GitHub CLI（或网页端 Releases）发布：
   ```powershell
   gh release create v2.0.3 "release_installers\Bare3D-2.0.3-lite-setup.exe" `
     --repo liberalchang/Bare3D `
     --target main `
     --title "Bare3D v2.0.3" `
     --notes "发布说明..."
   ```

## 使用说明

### 1. 首次启动与 AI 深度推理环境

- **轻量版首次启动**时会自动检测 AI 深度推理依赖（`torch`、`torchvision`、`timm`、`einops`、`easydict`）：
  - 若环境健康，启动零安装、零下载。
  - 若仅使用**视差版 3D**、**左右眼合并**或**视频裁切**，可直接点击 **「暂不安装（跳过）」**。
  - 若仅缺少小包（例如 `einops` / `easydict` / `timm`）且 `torch` 与 `torchvision` 正常，安装器仅增量补装缺失小包，不会重新下载或覆盖 PyTorch。
  - 若检测到程序内置模块缺失、Python ABI 错配或无可用安装器，会直接提示准确诊断原因和处理方式，不会陷入重装 PyTorch 循环。
  - 首次安装或修复损坏环境时，会先在独立暂存目录安装并通过完整性与导入验证，再原子切换指针文件；若旧环境正在被加载或锁定，会提示重启 Bare3D 后生效。安装日志持久化脱敏保存至 `%LOCALAPPDATA%\Bare3D\logs\`。
- 首次进入软件后，建议在左下角 **「系统设置」** 点击 **「一键检测并应用主机最优配置」**，自动匹配本机最优的编码器、深度推理设备与立体合成后端。

### 2. 视差版 3D（批量快速转换）

1. 切换到左侧 **「视差版 3D」**，点击添加单个视频或整个文件夹。
2. 选择时间偏移（短片推荐 `30ms`，电视剧/长镜头推荐 `20ms`），按需开启中间黑线分隔与底部水印（可点击预览确认效果）。
3. 选择编码硬件加速（默认同步系统设置中的最优编码器），点击 **「开始批量转换」**，完成后可直接点击 **「打开输出目录」** 查看结果。

### 3. 深度图版 3D（AI 景深立体转换）

1. 切换到左侧 **「深度图版 3D」**，若模型列表为空，点击 **「下载模型」** 一键下载官方开源权重（推荐 `Video-Depth-Anything-Small` 用于视频时序稳定，或 `Depth-Anything-V2-Small`）。
2. 选择输入视频与模型，可先点击 **「单帧预览」** 实时拖动并调整视差强度、汇聚平面与空洞修补参数。
3. 根据观看设备选择预设（手机平板 / 显示器电视 / 影院 VR），点击 **「开始转换」**；流水线会直接流式编码输出并排 3D 视频，转换期间可随时安全取消。

### 4. 左右眼合并与视频裁切

- **左右眼合并**：分别选择左眼视频与右眼视频，设置是否添加中间黑线分隔，一键水平拼接为并排 3D 视频。
- **视频裁切**：载入视频后自动读取原始分辨率与旋转方向，选择目标比例（如 `16:9`、`9:16`、`1:1` 或自定义比例）与裁切区域，点击开始裁切。

### 5. 在线检查更新

- 软件默认在启动 2.5 秒后于后台静默检查更新，也可随时在 **「系统设置 → 软件更新」** 中点击 **「检查更新」**。
- 在 **「配置更新源」** 中可自定义 GitHub 仓库及下载加速前缀（如个人镜像前缀，留空直连 GitHub；镜像失败会自动回退直连）。
- 发现新版本后点击 **「立即下载并升级」**，下载完成后会自动以 `/SILENT /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS` 静默覆盖主程序并自动重启。

### 6. 用户数据与目录说明

打包版的用户配置与下载资源统一存放在 Windows 标准本地数据目录，覆盖升级或卸载重装主程序时不会丢失：

- **配置文件**：`%LOCALAPPDATA%\Bare3D\config.json`
- **外置 AI 依赖**（轻量版）：`%LOCALAPPDATA%\Bare3D\ai_deps\`
- **AI 环境安装日志**（脱敏持久化）：`%LOCALAPPDATA%\Bare3D\logs\`
- **AI 深度模型权重**：`%LOCALAPPDATA%\Bare3D\models\`（若程序安装目录自带 `models/` 权重则优先读取安装目录）

## 致谢与参考开源项目

Bare3D 的实现离不开以下优秀开源项目与社区的贡献，在此致以诚挚感谢：

- **[PySide6-Fluent-Kit](https://github.com/liberalchang/PySide6-Fluent-Kit)**：基于 PySide6 的现代化 Windows Fluent Design 组件库，为本项目提供全部原生桌面 UI 控件与主题系统。
- **[Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything)**：字节跳动开源的超长视频时序一致深度估计模型（Small 权重采用 Apache-2.0 协议），大幅提升裸眼 3D 视频的帧间稳定性。
- **[Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)**：高精度单目深度估计基础模型（Small 权重采用 Apache-2.0 协议），提供细腻的前景与背景层次分离效果。
- **[iw3 / nunif](https://github.com/nagadomi/nunif)**：提供了 MLBW 神经立体合成模型权重与网络结构（MIT 协议），`src/bare3d/core/mlbw_model.py` 移植了其最小推理实现。
- **[MiDaS](https://github.com/isl-org/MiDaS)**：Intel ISL 开源的经典单目深度估计框架（MIT 协议），兼容多款 DPT / Swin2 / BEiT 权重。
- **核心底层生态**：同时感谢 **FFmpeg**（音视频编解码与硬件加速管线）、**PyTorch / Torchvision**、**timm**、**OpenCV**、**PySide6**、**Nuitka**（Python 原生编译打包）以及 **Inno Setup 6**（Windows 安装向导与静默覆盖升级）等开源项目。

## 开源协议

本项目采用 **GPL-3.0-or-later** 协议开源。使用各深度估计模型权重时，请同时遵守对应上游项目的许可协议。
