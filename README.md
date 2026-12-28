# Bare3D · 裸眼 3D 视频工作室

统一整合**视差版（时间偏移批量转换）**与**深度图版（AI 深度估计 + 立体视图合成）**的桌面裸眼 3D 视频制作工具。

UI 全面基于 [`PySide6-Fluent-Widgets-Liber`](https://github.com/liberalchang/PyQt-Fluent-Widgets) 重构，采用现代化 Fluent Design 卡片式布局与模块化分层架构。

## 核心功能

- **视差版 3D（快速批量转换）**
  - 支持单文件与整文件夹批量导入，队列自由增删管理
  - 自定义时间偏移（内置短片 `30ms` / 电视剧 `20ms` 快捷预设）
  - 可选中间黑色分隔线与线宽调节
  - 可选底部标记水印（内置默认水印 + 自定义图片 + 缩放与预览弹窗）
  - 支持 `CPU / NVIDIA NVENC / AMD AMF / Intel QSV` 编码加速，硬件失败自动回退 CPU
- **深度图版 3D（AI 景深立体转换）**
  - 一键串联完整流水线：`清理临时目录 → FFmpeg 抽帧 → AI 深度图估计 → 左右眼视差重映射 → 左右眼视频合成 → 可选自动合并并排 3D`
  - 自动探测输入视频原始帧率，支持扫描本地 `models/` 目录下的 MiDaS / Depth-Anything-V2 权重
  - 内置手机平板、显示器电视、影院 VR 三档观看设备视差预设与精细强度滑块
  - 支持 PyTorch CUDA、OpenCV CUDA 及多线程并行加速
- **左右眼视频合并**：独立将任意左眼与右眼视频水平拼接为并排 3D 视频，支持自定义黑线分隔。
- **视频比例裁切**：基于 `ffprobe` 自动识别分辨率与旋转角，支持 5 种裁切方式、常用比例预设与自定义比例实时预览。
- **运行日志与硬件诊断**：统一实时日志控制台、自动硬件探测、GPU / FFmpeg 兼容性多标签诊断弹窗与配置本地持久化。

## 项目架构

```text
Bare3D/
├── run.py                          # 根目录快捷启动脚本
├── pyproject.toml                  # 项目元数据与依赖声明
├── requirements.txt                # 依赖清单
├── scripts/
│   └── init_github_repo.ps1        # 一键建库并推送至 GitHub（严格校验忽略 原始代码/）
└── src/bare3d/
    ├── app.py                      # 应用入口与 Fluent 主题初始化
    ├── config/
    │   └── app_config.py           # 全局配置模型与 JSON 持久化
    ├── resources/
    │   └── icons.py                # 内置 SVG 图标与默认水印 PNG
    ├── core/
    │   ├── subprocess_utils.py     # Windows 隐藏窗口与安全进程终止
    │   ├── hardware.py             # FFmpeg / CUDA / OpenCV 硬件探测与诊断
    │   ├── ffmpeg_service.py       # 统一 FFmpeg/FFprobe 服务与合并/裁切线程
    │   ├── parallax_worker.py      # 视差版批量转换引擎
    │   ├── depth_worker.py         # 深度图 AI 估计引擎
    │   ├── stereo_worker.py        # 左右眼立体视图生成引擎
    │   ├── depth_pipeline.py       # 深度图全流程编排器
    │   └── crop_calculator.py      # 视频裁切参数纯函数计算
    └── ui/
        ├── main_window.py          # FluentWindow 主窗口与导航
        ├── widgets/                # GPU 诊断弹窗、水印预览弹窗
        └── views/                  # 视差 / 深度图 / 合并 / 裁切 / 日志 / 设置页面
```

## 快速开始

### 1. 安装依赖

建议使用 Python 3.10+ 虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 安装核心 UI 依赖（视差版、合并、裁切即可直接运行）
pip install PySide6 PySide6-Fluent-Widgets-Liber numpy Pillow

# 如需使用深度图版，再安装 OpenCV 与 PyTorch（CUDA 版请按本机驱动安装）
pip install opencv-python torch torchvision
```

### 2. 启动软件

```powershell
python run.py
```

首次启动后，可在左下角 **「系统设置」** 中指定 `ffmpeg.exe` 路径（若已加入系统 `PATH` 会自动识别），并点击 **「扫描硬件加速」**。深度图版需将 `.pt` / `.pth` 模型权重放入项目根目录的 `models/` 文件夹。

### 3. 创建并推送 GitHub 仓库（不提交 `原始代码/`）

`.gitignore` 已严格排除 `原始代码/` 目录、模型权重与临时产物。可直接运行内置脚本完成初始化与推送：

```powershell
.\scripts\init_github_repo.ps1 -RepoName "Bare3D" -Visibility "public"
```
