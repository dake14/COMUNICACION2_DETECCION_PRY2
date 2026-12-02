@echo off
cd /d "%~dp0"
echo Cargando la interfaz...
".venv\Scripts\python.exe" -m src.interfaz %*
pause
