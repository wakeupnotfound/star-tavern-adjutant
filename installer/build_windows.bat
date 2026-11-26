@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

cd /d "%~dp0\.."
echo ========================================================================
echo   StarTavern Adjutant (星际酒馆副官) - Windows 免装 Python 一键打包脚本
echo ========================================================================

set "UV_PYTHON_INSTALL_DIR=%CD%\.build_tools\python"
set "UV_CACHE_DIR=%CD%\.build_tools\uv_cache"
set "UV_EXE="

where uv >nul 2>nul
if not errorlevel 1 (
    set "UV_EXE=uv"
) else if exist ".build_tools\uv\uv.exe" (
    set "UV_EXE=%CD%\.build_tools\uv\uv.exe"
) else (
    echo [0/6] 未检测到系统 Python/uv，正在下载便携版 uv 到 .build_tools\uv ...
    if not exist ".build_tools\uv" mkdir ".build_tools\uv"
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
        "$ErrorActionPreference='Stop'; Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile '.build_tools\uv.zip'; Expand-Archive -Path '.build_tools\uv.zip' -DestinationPath '.build_tools\uv' -Force; Remove-Item '.build_tools\uv.zip' -Force"
    if exist ".build_tools\uv\uv.exe" (
        set "UV_EXE=%CD%\.build_tools\uv\uv.exe"
    ) else if exist ".build_tools\uv\uv-x86_64-pc-windows-msvc\uv.exe" (
        set "UV_EXE=%CD%\.build_tools\uv\uv-x86_64-pc-windows-msvc\uv.exe"
    )
)

if defined UV_EXE (
    if not exist ".venv_win\Scripts\python.exe" (
        echo [1/6] 正在通过便携版 uv 自动准备独立 Python 3.11 环境（不修改系统环境）...
        "!UV_EXE!" venv --python 3.11 .venv_win
        if errorlevel 1 exit /b 1
    )
    echo [2/6] 安装运行与打包依赖 ^(dev, ocr, windows^) ...
    "!UV_EXE!" pip install --python ".venv_win\Scripts\python.exe" -e ".[dev,ocr,windows]"
    if errorlevel 1 exit /b 1
) else (
    echo [WARN] 便携版 uv 下载失败，尝试回退使用系统 python ...
    where python >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] 无法自动下载便携版 uv 且未检测到系统 python。请检查网络连接后重试。
        pause
        exit /b 1
    )
    if not exist ".venv_win\Scripts\python.exe" (
        echo [1/6] 创建 Windows 打包虚拟环境 .venv_win ...
        python -m venv .venv_win
        if errorlevel 1 exit /b 1
    )
    echo [2/6] 安装运行与打包依赖 ^(dev, ocr, windows^) ...
    ".venv_win\Scripts\python.exe" -m pip install --upgrade pip
    ".venv_win\Scripts\python.exe" -m pip install -e ".[dev,ocr,windows]"
    if errorlevel 1 exit /b 1
)

echo [3/6] 校验数据包并运行离线单元测试 ...
".venv_win\Scripts\python.exe" scripts\validate_data.py
if errorlevel 1 exit /b 1
set QT_QPA_PLATFORM=offscreen
".venv_win\Scripts\python.exe" -m pytest -q
if errorlevel 1 exit /b 1

echo [4/6] 使用 PyInstaller 打包独立绿色目录版 StarTavernAdjutant.exe ...
".venv_win\Scripts\pyinstaller.exe" --clean --noconfirm installer\build.spec
if errorlevel 1 exit /b 1

echo [5/6] 镜像外置 data 目录并生成绿色便携压缩包 ...
xcopy /E /I /Y "data" "dist\StarTavernAdjutant\data" >nul
powershell -NoProfile -Command "Compress-Archive -Path 'dist\StarTavernAdjutant\*' -DestinationPath 'dist\StarTavernAdjutant-v0.1.0-win64-portable.zip' -Force"

set ISCC_EXE=
for %%P in (
    "ISCC.exe"
    "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
    "%ProgramFiles%\Inno Setup 6\ISCC.exe"
    "%LocalAppData%\Programs\Inno Setup 6\ISCC.exe"
) do (
    if exist %%P set ISCC_EXE=%%~P
)

if defined ISCC_EXE (
    echo [6/6] 检测到 Inno Setup，生成独立安装程序 Setup.exe ...
    "!ISCC_EXE!" installer\setup.iss
    if errorlevel 1 exit /b 1
    echo [DONE] 独立安装程序已生成: dist\installer\StarTavernAdjutant-Setup-v0.1.0.exe
) else (
    echo [6/6] 未检测到 Inno Setup 6 ^(ISCC.exe^)，已生成独立绿色版与便携 ZIP。
)

echo ========================================================================
echo   打包完成！以下产物完全独立，目标 Windows 电脑无需安装 Python：
echo     - 绿色版主程序: dist\StarTavernAdjutant\StarTavernAdjutant.exe
echo     - 便携压缩包:   dist\StarTavernAdjutant-v0.1.0-win64-portable.zip
echo   打包完成后可直接删除临时目录 .build_tools\ 与 .venv_win\。
echo ========================================================================
pause
