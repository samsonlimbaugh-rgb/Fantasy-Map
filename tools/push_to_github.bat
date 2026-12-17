@echo off
rem Kingdom of the Dawn: commit everything and push the mod to GitHub (samsonlimbaugh-rgb/Fantasy-Map).
rem Double-click to run. Everything git prints is kept in tools\git_last_run.log.
cd /d "%~dp0.."
tasklist /FI "IMAGENAME eq git.exe" 2>nul | find /I "git.exe" >nul
if not errorlevel 1 (
  echo Git is still running from an earlier try. Wait a minute and run this again.
  pause
  exit /b
)
if exist ".git\index.lock" del ".git\index.lock"
echo Working: adding files, committing, pushing. This can take several minutes.
echo Do not close this window; it will say DONE when it has finished.
call :run > "tools\git_last_run.log" 2>&1
type "tools\git_last_run.log"
echo.
echo DONE
pause
exit /b

:run
echo === %DATE% %TIME%
git --version
git config --local user.name "samsonlimbaugh-rgb"
git config --local user.email "samsonlimbaugh-rgb@users.noreply.github.com"
echo === add
git add -A
echo add exit code %ERRORLEVEL%
echo === commit
git commit -m "Kingdoms from the document; borders from the drawn lines (2026-12-17)"
echo commit exit code %ERRORLEVEL%
echo === push
git push -u origin master
echo push exit code %ERRORLEVEL%
echo === state
git log -3 --oneline
git status -sb
exit /b
