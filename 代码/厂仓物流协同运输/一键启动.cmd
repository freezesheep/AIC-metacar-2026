@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "VERSION="
set "EXE=%~dp0.venv\Scripts\python.exe"
if exist "%EXE%" goto run
for %%V in (3.14 3.13 3.12) do (
    py -%%V -B -c "import sys; sys.exit(sys.maxsize < 2**32)" >nul 2>&1
    if not errorlevel 1 (
        set "EXE=py"
        set "VERSION=-%%V"
        goto run
    )
)
set "EXE=python"
:run
"%EXE%" %VERSION% -X utf8 -B -u "%~dp0main.py" --mode 2+2 %*
set "RC=%ERRORLEVEL%"
if "%RC%"=="9009" echo Please install 64-bit Python 3.12, 3.13 or 3.14 for Windows.
if not "%~1"=="--check" pause
exit /b %RC%
