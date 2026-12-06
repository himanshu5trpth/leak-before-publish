@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
python "%SCRIPT_DIR%leak-before-publish\scripts\leak.py" %*
exit /b %ERRORLEVEL%
