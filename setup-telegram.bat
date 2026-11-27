@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv
    if errorlevel 1 goto failed
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
if not exist ".env" copy ".env.example" ".env" >nul
.venv\Scripts\python.exe -X utf8 -u -m mentor.semantic --prepare
if errorlevel 1 goto failed
echo Setup complete. Open .env in Notepad and fill TELEGRAM_BOT_TOKEN.
echo Then run run-telegram.bat.
pause
exit /b 0
:failed
echo Setup failed. Check the error above. Python 3.11 or newer is required.
pause
exit /b 1
