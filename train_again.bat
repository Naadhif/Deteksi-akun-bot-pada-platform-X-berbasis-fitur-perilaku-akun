@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Jalankan run_website.bat terlebih dahulu agar dependensi terpasang.
  pause
  exit /b 1
)
call "venv\Scripts\activate.bat"
python train_model.py --data "dataset\twitter_bot_detection.csv" --seed 42 --epochs 120
pause
