@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 安装与修复环境 - 光影智选 PhotoCull AI

set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY_EXE%" (
    for %%P in (python.exe) do set "FOUND_PY=%%~$PATH:P"
    if defined FOUND_PY (
        set "PY_EXE=%FOUND_PY%"
    )
)

if not exist "%PY_EXE%" (
    echo [错误] 未检测到 Python 3.12，请先运行 PowerShell 下载安装 Python 3.12 (64位)。
    pause
    exit /b 1
)

echo [1/4] 检查虚拟环境 .venv ...
if not exist ".venv\Scripts\python.exe" (
    "%PY_EXE%" -m venv ".venv"
    if errorlevel 1 (
        echo [错误] 创建 .venv 失败。
        pause
        exit /b 1
    )
)

echo [2/4] 安装或修复 Python 依赖包...
".venv\Scripts\python.exe" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
".venv\Scripts\python.exe" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo [提示] 清华源安装出现异常，尝试默认 PyPI 源...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败。
        pause
        exit /b 1
    )
)

echo [3/4] 检查离线 AI 模型文件...
if not exist "models" mkdir "models"
if not exist "models\face_landmarker.task" (
    echo 正在下载 face_landmarker.task ...
    curl.exe -L --retry 3 -o "models\face_landmarker.task" "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
if not exist "models\mobilenet_v3_small.tflite" (
    echo 正在下载 mobilenet_v3_small.tflite ...
    curl.exe -L --retry 3 -o "models\mobilenet_v3_small.tflite" "https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite"
)

echo [4/4] 验证核心模块...
".venv\Scripts\python.exe" -c "import rawpy, exifread, mediapipe, cv2, PIL, pillow_heif, fastapi, uvicorn, send2trash, tkinter; print('环境检查全部通过！')"
if errorlevel 1 (
    echo [错误] 模块导入校验未通过。
    pause
    exit /b 1
)

echo.
echo [完成] 环境就绪！现在可以双击「启动光影智选.bat」开始筛图。
pause
