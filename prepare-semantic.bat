@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup-telegram.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -X utf8 -u -m mentor.semantic --prepare
set "mentor_exit=%errorlevel%"
pause
exit /b %mentor_exit%
