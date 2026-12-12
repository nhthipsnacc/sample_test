@echo off
chcp 65001 >nul
echo ============================================================
echo   AI MEDICAL v2.0 - CHE DO DEMO HOI TRUONG OFFLINE (KHKT)
echo   (Tam bat OFFLINE_DEMO_AUTH=1 chi cho phien chay nay;
echo    config.yaml van giu mac dinh offline_demo_auth: false)
echo ============================================================
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Khong tim thay moi truong .venv!
    pause
    exit /b 1
)
set "OFFLINE_DEMO_AUTH=1"
echo Dang khoi dong che do Hoi truong tai http://127.0.0.1:5001 ...
start "" http://127.0.0.1:5001
".venv\Scripts\python.exe" app.py
pause
