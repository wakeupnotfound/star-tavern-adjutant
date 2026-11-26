; Inno Setup 6 script for StarTavern Adjutant (星际酒馆副官)
#define MyAppName "星际酒馆副官 (StarTavern Adjutant)"
#define MyAppShortName "星际酒馆副官"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "StarTavern Adjutant"
#define MyAppExeName "StarTavernAdjutant.exe"

[Setup]
AppId={{7A6C4B92-5F28-4C31-9B10-E68A5B40F112}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\StarTavernAdjutant
DefaultGroupName={#MyAppShortName}
DisableProgramGroupPage=yes
OutputDir=..\dist\installer
OutputBaseFilename=StarTavernAdjutant-Setup-v{#MyAppVersion}
SetupIconFile=app_icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "default"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式（推荐）"; GroupDescription: "快捷方式："

[Files]
Source: "..\dist\StarTavernAdjutant\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppShortName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\卸载 {#MyAppShortName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppShortName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "立即启动 {#MyAppShortName}"; Flags: nowait postinstall skipifsilent
