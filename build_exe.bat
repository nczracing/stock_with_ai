@echo off
setlocal
cd /d "%~dp0"

echo ========================================================================
echo   AI Quant Investment System (V1 MVP) - Windows EXE Build Script
echo ========================================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10+ not found in PATH.
    exit /b 1
)

python -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing PyInstaller...
    python -m pip install pyinstaller
    if errorlevel 1 (
        echo [ERROR] Failed to install PyInstaller.
        exit /b 1
    )
)

echo [1/2] Building standalone executable with PyInstaller...
python -m PyInstaller --noconfirm --clean --onefile --console --name "AI_AutoInvest" --collect-all py_mini_racer --collect-all akshare --collect-all curl_cffi --hidden-import akshare --hidden-import py_mini_racer --hidden-import pydantic --hidden-import httpx --hidden-import rich --exclude-module torch --exclude-module torchvision --exclude-module matplotlib --exclude-module cv2 --exclude-module PyQt6 --exclude-module tkinter --exclude-module scipy --exclude-module numba --exclude-module llvmlite --exclude-module onnxruntime --exclude-module easyocr --exclude-module diffusers --exclude-module moviepy main.py

if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    exit /b 1
)

echo.
echo [2/2] Build succeeded!
echo   EXE: %~dp0dist\AI_AutoInvest.exe
echo   External persistent dirs: config\ data\ logs\ reports\
endlocal