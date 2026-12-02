@echo off
setlocal
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\run-windows.ps1" -Cpu %*
if errorlevel 1 pause
endlocal
