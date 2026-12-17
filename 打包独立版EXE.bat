@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 打包独立版 EXE - 光影智选 PhotoCull AI

if not exist ".venv\Scripts\pyinstaller.exe" (
    echo [1/4] 正在安装 PyInstaller ...
    ".venv\Scripts\python.exe" -m pip install "pyinstaller>=6.10.0" -i https://pypi.tuna.tsinghua.edu.cn/simple
)

echo [2/4] 生成桌面应用图标 ...
".venv\Scripts\python.exe" build_icon.py
if errorlevel 1 (
    echo [错误] 图标生成失败。
    pause
    exit /b 1
)

echo [3/4] 正在使用 PyInstaller 打包独立版（约 1-2 分钟）...
".venv\Scripts\pyinstaller.exe" --clean --noconfirm PhotoCullAI.spec
if errorlevel 1 (
    echo [错误] PyInstaller 打包失败。
    pause
    exit /b 1
)

echo [4/4] 组装 release 独立文件夹与便携 ZIP 压缩包 ...
".venv\Scripts\python.exe" build_release.py
if errorlevel 1 (
    echo [错误] 组装 release 失败。
    pause
    exit /b 1
)

echo.
echo [完成] 已生成独立桌面程序：
echo   1) 文件夹版：release\光影智选\光影智选.exe
echo   2) 分享压缩包：release\光影智选-Windows便携独立版.zip
pause
