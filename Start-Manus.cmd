@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || py -3.11 -m venv .venv || goto failed
)
if not exist ".venv\manus-installed" (
    ".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto failed
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
    type nul > ".venv\manus-installed"
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost || goto failed
exit /b 0
:failed
echo Manus could not start. Check Python 3.11 or 3.12 and review the error above.
pause
exit /b 1
