@echo off
rem Kingdom of the Dawn: commit everything in the mod folder to the local git repository.
rem Double-click to run. Usage from a prompt: tools\commit_now.bat "message"
cd /d "%~dp0.."
set MSG=%~1
if "%MSG%"=="" set MSG=Kingdoms from the document; borders from the drawn lines (2026-12-17)
git add -A
git commit -m "%MSG%"
echo.
git log -1 --oneline
echo.
pause
