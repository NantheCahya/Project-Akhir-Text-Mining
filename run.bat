
@echo off
cd /d "%~dp0"
title Proyek Akhir Text Mining

if not exist .venv (
    echo Membuat virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 goto error
)

call .venv\Scripts\activate.bat

if not exist .venv\installed.flag (
    echo Menginstal library...
    python -m pip install --upgrade pip
    if errorlevel 1 goto error

    pip install -r requirements.txt
    if errorlevel 1 goto error

    echo installed > .venv\installed.flag
)

echo.
echo =================================
echo     PROYEK AKHIR TEXT MINING
echo =================================
echo.
echo 1. Scraping artikel
echo 2. Audit dataset
echo 3. Training model
echo 4. Keluar
echo.

set /p pilihan="Pilih menu (1-4): "

if "%pilihan%"=="1" python main.py collect
if "%pilihan%"=="2" python main.py audit
if "%pilihan%"=="3" python main.py train
if "%pilihan%"=="4" exit

echo.
pause
goto :eof

:error
echo.
echo Terjadi kesalahan saat menyiapkan program.
pause
exit /b 1
