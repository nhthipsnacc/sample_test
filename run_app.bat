@echo off
chcp 65001 >nul
echo ============================================================
echo   AI MEDICAL v2.0 - HYBRID CXR + XAI (RTX A1000 4GB READY)
echo ============================================================
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Khong tim thay moi truong .venv!
    pause
    exit /b 1
)
echo Dang khoi dong he thong tai http://127.0.0.1:5001 ...
start "" http://127.0.0.1:5001
".venv\Scripts\python.exe" app.py
pause

