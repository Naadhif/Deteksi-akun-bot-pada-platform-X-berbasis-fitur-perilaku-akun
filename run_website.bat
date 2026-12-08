@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Membuat virtual environment...
  python -m venv venv
)
call "venv\Scripts\activate.bat"
echo Memasang dependensi website...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo Gagal memasang dependensi. Periksa koneksi internet dan versi Python.
  pause
  exit /b 1
)
echo Menjalankan BotScope pada http://127.0.0.1:5000
python app.py
pause
