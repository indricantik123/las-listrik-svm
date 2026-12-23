@echo off
title Sistem Klasifikasi Kekuatan Las Listrik (SVM)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment belum ditemukan di .venv
    echo Jalankan: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo ============================================================
echo   Sistem Klasifikasi Tingkat Kekuatan Sambungan Las Listrik
echo   Server berjalan di: http://127.0.0.1:8000
echo   Swagger API Docs  : http://127.0.0.1:8000/docs
echo ============================================================
start "" http://127.0.0.1:8000
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
pause
