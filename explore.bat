@echo off
rem Opens the explorer page for the latest model.
rem Options: explore.bat --help
cd /d "%~dp0"
where uv >nul 2>nul || (
    echo This needs uv: https://docs.astral.sh/uv/getting-started/installation/
    exit /b 1
)
uv run --extra api bluesky-socialvec explore %*
exit /b %errorlevel%
