@echo off
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0src\svg_vectorizer_gui.py"
) else if exist "%~dp0venv\Scripts\pythonw.exe" (
    start "" "%~dp0venv\Scripts\pythonw.exe" "%~dp0src\svg_vectorizer_gui.py"
) else (
    start "" pythonw.exe "%~dp0src\svg_vectorizer_gui.py"
)
