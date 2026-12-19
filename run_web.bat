@echo off
title DL-RootAnatomy Web Application
echo ========================================================
echo   DL-RootAnatomy: Root Anatomy Using Faster RCNN
echo   Khoi dong he thong Web 
echo ========================================================
echo.
cd /d "%~dp0\web"
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":5000 " ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)
echo Dang khoi dong may chu backend tai http://127.0.0.1:5000 ...
start "" http://127.0.0.1:5000
python server.py
pause
