"""Bare3D 在线更新引擎（基于 GitHub Releases API + 可选镜像加速 + Inno Setup 6 静默覆盖升级）。"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QThread, Signal

from bare3d import __version__

from .ai_env_manager import detect_build_mode

DEFAULT_GITHUB_REPO = "liberalchang/Bare3D"


@dataclass
class ReleaseInfo:
    """远端 GitHub Release 版本元数据。"""

    version: str
    tag_name: str
    title: str
    notes: str
    html_url: str
    asset_name: str = ""
    download_url: str = ""
    asset_size: int = 0
    published_at: str = ""


def parse_version(version_str: str) -> Tuple[int, ...]:
    """将语义化版本字符串（如 v2.1.0 / 2.1.0-beta.1）解析为可比较的整数元组。"""
    cleaned = (version_str or "").strip().lstrip("vV")
    core = re.split(r"[-+]", cleaned, maxsplit=1)[0]
    nums = [int(p) for p in re.findall(r"\d+", core)]
    return tuple(nums) if nums else (0,)


def is_newer_version(remote_version: str, local_version: str = __version__) -> bool:
    """判断远端版本是否严格高于本地版本。"""
    r = parse_version(remote_version)
    l = parse_version(local_version)
    max_len = max(len(r), len(l))
    r_pad = r + (0,) * (max_len - len(r))
    l_pad = l + (0,) * (max_len - len(l))
    return r_pad > l_pad


def apply_mirror_prefix(url: str, mirror_prefix: str = "") -> str:
    """为 GitHub 下载链接应用用户自定义的镜像/加速前缀。"""
    prefix = (mirror_prefix or "").strip()
    if not prefix or not url:
        return url
    if "{url}" in prefix:
        return prefix.replace("{url}", url)
    return f"{prefix.rstrip('/')}/{url.lstrip('/')}"


def select_release_asset(assets: List[Dict[str, Any]], build_mode: str = "lite") -> Optional[Dict[str, Any]]:
    """从 Release 附件列表中按当前打包模式（lite/full）挑选最匹配的 Inno Setup 安装包。"""
    exe_assets = [
        a for a in assets if str(a.get("name", "")).lower().endswith(".exe") and a.get("browser_download_url")
    ]
    if not exe_assets:
        return None

    prefer_mode = "full" if build_mode == "full" else "lite"
    # 1. 精准匹配当前模式安装包（如 Bare3D-2.1.0-lite-setup.exe）
    for a in exe_assets:
        name = str(a.get("name", "")).lower()
        if f"-{prefer_mode}-" in name and "setup" in name:
            return a
    # 2. 次选任意 setup.exe
    for a in exe_assets:
        if "setup" in str(a.get("name", "")).lower():
            return a
    # 3. 兜底首个 .exe
    return exe_assets[0]


def _parse_expanded_assets_html(html_text: str, origin: str = "https://github.com") -> List[Dict[str, Any]]:
    """从 GitHub releases/expanded_assets 页面 HTML 提取 .exe 安装包直链列表。"""
    assets: List[Dict[str, Any]] = []
    seen: set = set()
    for match in re.finditer(r'href="(/[^"#?]+/releases/download/[^"#?]+\.exe)"', html_text, re.IGNORECASE):
        rel_href = match.group(1)
        if rel_href in seen:
            continue
        seen.add(rel_href)
        name = urllib.parse.unquote(os.path.basename(rel_href))
        assets.append(
            {
                "name": name,
                "browser_download_url": urllib.parse.urljoin(origin, rel_href),
                "size": 0,
            }
        )
    return assets


def _fetch_latest_release_via_web(repo_clean: str, timeout: float = 12.0) -> ReleaseInfo:
    """免 API 限流兜底：通过 releases/latest 302 重定向与 expanded_assets 解析最新版本。"""
    origin = "https://github.com"
    latest_url = urllib.parse.urljoin(origin, f"/{repo_clean}/releases/latest")
    headers = {
        "User-Agent": f"Bare3D/{__version__}",
        "Accept": "text/html,application/xhtml+xml",
    }
    req = urllib.request.Request(latest_url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        final_url = resp.geturl()

    m = re.search(r"/releases/tag/([^/?#]+)", final_url)
    if not m:
        raise urllib.error.HTTPError(final_url, 404, "No formal release found", hdrs=None, fp=None)

    tag_name = urllib.parse.unquote(m.group(1)).strip()
    version = tag_name.lstrip("vV") or "0.0.0"

    assets: List[Dict[str, Any]] = []
    try:
        assets_path = f"/{repo_clean}/releases/expanded_assets/{urllib.parse.quote(tag_name, safe='')}"
        assets_url = urllib.parse.urljoin(origin, assets_path)
        req_assets = urllib.request.Request(assets_url, headers=headers)
        with urllib.request.urlopen(req_assets, timeout=timeout) as resp_assets:
            assets_html = resp_assets.read().decode("utf-8", errors="replace")
        assets = _parse_expanded_assets_html(assets_html, origin=origin)
    except Exception:
        assets = []

    build_mode = detect_build_mode()
    asset = select_release_asset(assets, build_mode=build_mode)
    return ReleaseInfo(
        version=version,
        tag_name=tag_name or f"v{version}",
        title=tag_name or f"v{version}",
        notes="当前通过 GitHub 网页通道绕过 API 匿名限流获取到最新版本，可点击「打开发布页」查看完整更新日志。",
        html_url=final_url,
        asset_name=str(asset.get("name") or "") if asset else "",
        download_url=str(asset.get("browser_download_url") or "") if asset else "",
        asset_size=0,
        published_at="",
    )


def fetch_latest_release(repo: str = DEFAULT_GITHUB_REPO, timeout: float = 12.0) -> ReleaseInfo:
    """查询 GitHub Releases 最新正式版本信息（API 返回 403 限流时自动回退免限流网页解析）。"""
    repo_clean = (repo or DEFAULT_GITHUB_REPO).strip().strip("/")
    api_url = f"https://api.github.com/repos/{repo_clean}/releases/latest"
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"Bare3D/{__version__}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            return _fetch_latest_release_via_web(repo_clean, timeout=timeout)
        raise

    tag_name = str(data.get("tag_name") or "").strip()
    version = tag_name.lstrip("vV") or "0.0.0"
    title = str(data.get("name") or tag_name or f"v{version}").strip()
    notes = str(data.get("body") or "暂无更新说明。").strip()
    html_url = str(data.get("html_url") or f"https://github.com/{repo_clean}/releases").strip()
    published_at = str(data.get("published_at") or "").strip()

    build_mode = detect_build_mode()
    asset = select_release_asset(data.get("assets") or [], build_mode=build_mode)
    return ReleaseInfo(
        version=version,
        tag_name=tag_name or f"v{version}",
        title=title,
        notes=notes,
        html_url=html_url,
        asset_name=str(asset.get("name") or "") if asset else "",
        download_url=str(asset.get("browser_download_url") or "") if asset else "",
        asset_size=int(asset.get("size") or 0) if asset else 0,
        published_at=published_at,
    )


def launch_silent_inno_installer(installer_path: str) -> bool:
    """以静默覆盖并自动重启参数拉起 Inno Setup 6 安装包。"""
    if not installer_path or not os.path.isfile(installer_path):
        return False
    cmd = [
        installer_path,
        "/SILENT",
        "/CLOSEAPPLICATIONS",
        "/RESTARTAPPLICATIONS",
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(cmd, close_fds=True, creationflags=creationflags)
    return True


class UpdateCheckWorker(QThread):
    """后台非阻塞检查 GitHub Releases 最新版本。"""

    # has_update, ReleaseInfo | None, message
    check_finished = Signal(bool, object, str)

    def __init__(self, repo: str = DEFAULT_GITHUB_REPO, silent: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.repo = repo or DEFAULT_GITHUB_REPO
        self.silent = silent

    def run(self) -> None:
        try:
            info = fetch_latest_release(self.repo)
            if is_newer_version(info.version, __version__):
                self.check_finished.emit(True, info, f"发现新版本 {info.tag_name}")
            else:
                self.check_finished.emit(False, info, f"当前已是最新版本 (v{__version__})")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                self.check_finished.emit(False, None, f"仓库 {self.repo} 暂未发布正式 Release")
            elif exc.code == 403:
                self.check_finished.emit(False, None, "检查更新失败 (HTTP 403：GitHub 访问受限或代理拦截)")
            else:
                self.check_finished.emit(False, None, f"检查更新失败 (HTTP {exc.code})")
        except Exception as exc:
            self.check_finished.emit(False, None, f"检查更新失败：{exc}")


class UpdateDownloadWorker(QThread):
    """后台流式下载安装包（支持镜像加速前缀、失败自动回退直连与安全取消）。"""

    progress_changed = Signal(int, str)  # percent (0..100), status
    finished_signal = Signal(bool, str)  # ok, local_installer_path or error_msg

    def __init__(self, release: ReleaseInfo, mirror_prefix: str = "", parent=None) -> None:
        super().__init__(parent)
        self.release = release
        self.mirror_prefix = mirror_prefix.strip()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _download_from(self, url: str, part_path: str) -> None:
        req = urllib.request.Request(url, headers={"User-Agent": f"Bare3D/{__version__}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length") or self.release.asset_size or 0)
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
        if not self.release.download_url:
            self.finished_signal.emit(False, "当前 Release 未包含 Windows 安装包 (.exe)，请前往发布页手动下载")
            return

        save_dir = os.path.join(tempfile.gettempdir(), "Bare3D_Updates")
        os.makedirs(save_dir, exist_ok=True)
        filename = self.release.asset_name or f"Bare3D-{self.release.version}-setup.exe"
        final_path = os.path.join(save_dir, filename)
        part_path = final_path + ".part"

        urls: List[str] = []
        if self.mirror_prefix:
            urls.append(apply_mirror_prefix(self.release.download_url, self.mirror_prefix))
        urls.append(self.release.download_url)

        last_err = ""
        for idx, url in enumerate(urls):
            if self._cancelled:
                break
            via = "加速镜像" if (idx == 0 and self.mirror_prefix) else "GitHub 直连"
            self.progress_changed.emit(0, f"正在通过 {via} 连接下载...")
            try:
                self._download_from(url, part_path)
                if self._cancelled:
                    break
                if os.path.exists(final_path):
                    os.remove(final_path)
                os.replace(part_path, final_path)
                self.progress_changed.emit(100, f"下载完成：{filename}")
                self.finished_signal.emit(True, final_path)
                return
            except Exception as exc:
                last_err = str(exc)
                if os.path.exists(part_path):
                    try:
                        os.remove(part_path)
                    except OSError:
                        pass
                if idx + 1 < len(urls) and not self._cancelled:
                    self.progress_changed.emit(0, "加速镜像连接失败，正在自动切换 GitHub 直连重试...")

        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        if self._cancelled:
            self.finished_signal.emit(False, "已取消更新下载")
        else:
            self.finished_signal.emit(False, f"下载更新失败：{last_err}")
