@echo off
rem Publishes the explorer with the latest model as a public website on Vercel.
rem Sign in once first: npx vercel login. Options: --model NAME
cd /d "%~dp0"
call npx --yes vercel@latest whoami >nul 2>nul || (
    echo Sign in to Vercel first: npx vercel login
    exit /b 1
)
uv run bluesky-socialvec export-web web %* || exit /b 1
if not exist web\.vercel\project.json (
    call npx --yes vercel@latest link --yes --project bluesky-socialvec --cwd web || exit /b 1
)
call npx --yes vercel@latest deploy --prod --yes --cwd web
exit /b %errorlevel%
