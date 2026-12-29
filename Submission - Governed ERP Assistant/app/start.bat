@echo off
cd /d "%~dp0"
set PY=python
if exist "%~dp0..\..\..\.venv\Scripts\python.exe" set PY="%~dp0..\..\..\.venv\Scripts\python.exe"
echo Governed assistant: open http://127.0.0.1:8620/ in your browser
%PY% server.py 8620
