@echo off
python -m pip install -r requirements.txt
python -m pip install pyinstaller==6.22.3
pyinstaller --clean --noconfirm ActuarAI.spec
echo.
echo Executable genere : dist\ActuarAI.exe
pause
