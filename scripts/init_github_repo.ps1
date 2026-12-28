<#
.SYNOPSIS
    初始化 Bare3D 本地 Git 仓库，确保不提交“原始代码”目录，并在 GitHub 创建并推送新仓库。
.EXAMPLE
    .\scripts\init_github_repo.ps1 -RepoName "Bare3D" -Visibility "public"
#>
param(
    [string]$RepoName = "Bare3D",
    [ValidateSet("public", "private")]
    [string]$Visibility = "public"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "==> 工作目录: $ProjectRoot" -ForegroundColor Cyan

# 清理临时解压脚本（如仍存在）
if (Test-Path "_inspect.py") {
    Remove-Item "_inspect.py" -Force
    Write-Host "==> 已删除临时脚本 _inspect.py" -ForegroundColor Yellow
}

# 初始化 Git 仓库
if (-not (Test-Path ".git")) {
    git init -b main
    Write-Host "==> 已初始化 Git 仓库 (main)" -ForegroundColor Green
}

# 校验“原始代码”是否已被 .gitignore 忽略
$ignored = git check-ignore "原始代码" 2>$null
if (-not $ignored) {
    Write-Error "安全校验失败：'原始代码' 目录未被 .gitignore 忽略，已终止提交！"
    exit 1
}
Write-Host "==> 安全校验通过：'原始代码/' 已被 .gitignore 严格忽略" -ForegroundColor Green

git add .
Write-Host "`n==> 即将提交的文件清单：" -ForegroundColor Cyan
git status --short

$confirm = Read-Host "`n确认以上文件无误并创建 GitHub 仓库 '$RepoName' ($Visibility)？(y/N)"
if ($confirm -notin @("y", "Y")) {
    Write-Host "已取消操作。" -ForegroundColor Yellow
    exit 0
}

git commit -m "feat: rebuild Bare3D unifying parallax and depth-map 3D workflows with PySide6-Fluent-Widgets-Liber"

# 使用 GitHub CLI 创建仓库并推送
gh repo create $RepoName --$Visibility --source=. --remote=origin --push
Write-Host "`n==> 已成功创建并推送至 GitHub 仓库: $RepoName" -ForegroundColor Green
