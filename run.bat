@echo off
rem Builds new embeddings from the current contents of follows.db.
rem Settings: config\training.yaml. Options: run.bat --help
cd /d "%~dp0"
where uv >nul 2>nul || (
    echo This needs uv: https://docs.astral.sh/uv/getting-started/installation/
    exit /b 1
)
uv run --extra train bluesky-socialvec-train %*
exit /b %errorlevel%
