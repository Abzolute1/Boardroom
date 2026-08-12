@echo off
rem Boardroom config-system installer — double-click me.
rem Uses the default project path, or: install.bat "D:\path\to\boardroom"
rem You can also drag your boardroom project folder onto this file.
setlocal
cd /d "%~dp0"

where py >nul 2>&1
if %errorlevel%==0 (
    py -3 "%~dp0install.py" %*
    goto :done
)

where python >nul 2>&1
if %errorlevel%==0 (
    python "%~dp0install.py" %*
    goto :done
)

echo [X] Python not found.
echo     Install it from https://www.python.org/downloads/
echo     (tick "Add python.exe to PATH" during setup), then run this file again.

:done
echo.
pause
