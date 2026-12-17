@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 光影智选 · PhotoCull AI

if not exist ".venv\Scripts\python.exe" (
    echo [提示] 未检测到本地运行环境 .venv，正在为您自动执行安装...
    call "%~dp0安装与修复环境.bat"
    if errorlevel 1 (
        echo [错误] 环境初始化失败，请检查网络连接后重试。
        pause
        exit /b 1
    )
)

echo ==================================================
echo   正在启动 光影智选 · PhotoCull AI (100%% 本地离线)
echo   关闭软件窗口后可直接关闭本终端，或按 Ctrl+C 退出
echo ==================================================
".venv\Scripts\python.exe" -m app.main --open-app
if errorlevel 1 (
    echo.
    echo [错误] 程序异常退出，可双击「安装与修复环境.bat」检查依赖。
    pause
)
