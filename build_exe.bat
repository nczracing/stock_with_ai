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

echo [0/3] Checking for running AI_AutoInvest.exe (it locks the file and breaks the build)...
tasklist /FI "IMAGENAME eq AI_AutoInvest.exe" 2>nul | find /I "AI_AutoInvest.exe" >nul
if not errorlevel 1 (
    echo [WARN] AI_AutoInvest.exe is running. Stopping it so the build can replace the file...
    taskkill /F /IM AI_AutoInvest.exe >nul 2>&1
    ping -n 3 127.0.0.1 >nul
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

echo [1/3] Building standalone executable with PyInstaller...
python -m PyInstaller --noconfirm --clean --onefile --console --name "AI_AutoInvest" --collect-all py_mini_racer --collect-all akshare --collect-all curl_cffi --hidden-import akshare --hidden-import py_mini_racer --hidden-import pydantic --hidden-import httpx --hidden-import rich --exclude-module torch --exclude-module torchvision --exclude-module matplotlib --exclude-module cv2 --exclude-module PyQt6 --exclude-module tkinter --exclude-module scipy --exclude-module numba --exclude-module llvmlite --exclude-module onnxruntime --exclude-module easyocr --exclude-module diffusers --exclude-module moviepy main.py

if errorlevel 1 (
    echo [ERROR] PyInstaller build failed. If the error is PermissionError, close any running AI_AutoInvest.exe and retry.
    exit /b 1
)

echo [2/3] Syncing config and database into dist\ (copies only what is missing; never overwrites)...
if not exist "dist\config" mkdir "dist\config"
if not exist "dist\data" mkdir "dist\data"
if not exist "dist\config\app_config.json" if exist "config\app_config.json" copy /Y "config\app_config.json" "dist\config\app_config.json" >nul
if not exist "dist\data\quant_system.db" if exist "data\quant_system.db" copy /Y "data\quant_system.db" "dist\data\quant_system.db" >nul
if not exist "dist\config\app_config.json" echo [WARN] dist\config\app_config.json is missing - create it or run the exe once and use its config menu.
if not exist "dist\data\quant_system.db" echo [WARN] dist\data\quant_system.db is missing - run "fetch" from the exe to create market data.

echo.
echo [3/3] Build succeeded!
echo   EXE: %~dp0dist\AI_AutoInvest.exe
echo   External persistent dirs: config\ data\ logs\ reports\
endlocal
