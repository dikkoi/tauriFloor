@echo off
setlocal

set "APP_DIR=%~dp0floorviz-tauri"

if not exist "%APP_DIR%\package.json" (
  echo [ERROR] Folder not found: "%APP_DIR%"
  echo Put this script next to the "floorviz-tauri" folder.
  exit /b 1
)

set "PATH=%ProgramFiles%\nodejs;%USERPROFILE%\.cargo\bin;%PATH%"

where npm >nul 2>nul
if errorlevel 1 (
  echo [ERROR] npm not found. Install Node.js first.
  exit /b 1
)

where cargo >nul 2>nul
if errorlevel 1 (
  echo [ERROR] cargo not found. Install Rust toolchain first.
  exit /b 1
)

cd /d "%APP_DIR%"

if not exist "node_modules" (
  echo Installing dependencies...
  call npm install
  if errorlevel 1 (
    echo [ERROR] npm install failed.
    pause
    exit /b 1
  )
)

echo Starting Tauri dev app...
call npm run tauri dev

if errorlevel 1 (
  echo.
  echo [ERROR] Dev run failed. See messages above.
  echo Tip: if you see "Port 1420 is already in use", close the other dev session.
  pause
  exit /b 1
)

echo Dev session ended.
