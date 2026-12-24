@echo off
python -m pip install -r requirements.txt
python -m pip install pyinstaller
pyinstaller --clean --noconfirm ActuarAI.spec
echo.
echo Executable genere : dist\ActuarAI.exe
pause
