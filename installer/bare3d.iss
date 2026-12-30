; Bare3D Inno Setup 6 安装包脚本（支持 lite 单文件轻量版 与 full 离线分卷全量版）
; 通过 scripts/build_nuitka.py 自动传参调用：
;   ISCC.exe /DBuildMode=lite /DAppVersion=2.0.1 /DSourceDir=... /DOutputDir=... installer\bare3d.iss

#ifndef BuildMode
  #define BuildMode "lite"
#endif
#ifndef AppVersion
  #define AppVersion "2.0.1"
#endif
#ifndef SourceDir
  #define SourceDir "..\build_dist\Bare3D-lite\run.dist"
#endif
#ifndef OutputDir
  #define OutputDir "..\release_installers"
#endif
#ifndef AppIconPath
  #define AppIconPath "..\src\bare3d\resources\bare3d.ico"
#endif

#define MyAppName "Bare3D"
#define MyAppDisplayName "Bare3D 裸眼 3D 视频工作室"
#define MyAppPublisher "Bare3D Studio"
#define MyAppExeName "Bare3D.exe"

[Setup]
AppId={{8E9B3D12-5A41-4F7A-9B0C-3D2026BARE3D}
AppName={#MyAppDisplayName}
AppVersion={#AppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppDisplayName}
DisableProgramGroupPage=yes
OutputDir={#OutputDir}
OutputBaseFilename=Bare3D-{#AppVersion}-{#BuildMode}-setup
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
CloseApplications=yes
RestartApplications=yes
SetupIconFile={#AppIconPath}
UninstallDisplayIcon={app}\{#MyAppExeName}

; full 离线全量版含 PyTorch CUDA 依赖（>2GB），自动启用分卷突破 Inno Setup 单文件 2GB 上限
#if BuildMode == "full"
DiskSpanning=yes
SlicesPerDisk=1
DiskSliceSize=1500000000
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut / 创建桌面快捷方式"; GroupDescription: "Additional shortcuts / 附加快捷方式:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppDisplayName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppDisplayName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppDisplayName} / 立即启动 {#MyAppName}"; Flags: nowait postinstall skipifsilent
