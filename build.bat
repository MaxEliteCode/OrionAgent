@echo off
REM Build OrionAgent.exe on Windows.
REM Requires: Python 3.10+ with pip. Run from the project folder.

python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller

python -m PyInstaller --noconfirm --clean orionagent.spec

echo.
echo Done! The exe is at: dist\OrionAgent.exe
echo.
echo Note: the exe still needs Ollama running on the same machine
 echo (or use --host to point at another PC on your network).
pause
