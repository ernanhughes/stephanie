@echo off
setlocal
set "ACTION=%~1"
if not defined ACTION set "ACTION=start"
if /I not "%ACTION%"=="start" if /I not "%ACTION%"=="stop" if /I not "%ACTION%"=="restart" if /I not "%ACTION%"=="status" if /I not "%ACTION%"=="help" (echo Usage: stephanie.cmd [start^|stop^|restart^|status^|help]& exit /b 2)
powershell.exe -NoProfile -File "C:\Projects\mission\scripts\catalog-lifecycle.ps1" -Application stephanie -Action %ACTION%
exit /b %ERRORLEVEL%
