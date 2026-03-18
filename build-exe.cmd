@echo off
setlocal

set "APP_DIR=%~dp0floorviz-tauri"
set "BUNDLE_DIR=%APP_DIR%\src-tauri\target\release\bundle"

if not exist "%APP_DIR%\package.json" (
  echo [ERROR] Folder not found: "%APP_DIR%"
  echo Put this script next to the "floorviz-tauri" folder.
  pause
  exit /b 1
)

set "PATH=%ProgramFiles%\nodejs;%USERPROFILE%\.cargo\bin;%PATH%"

where npm >nul 2>nul
if errorlevel 1 (
  echo [ERROR] npm not found. Install Node.js first.
  pause
  exit /b 1
)

where cargo >nul 2>nul
if errorlevel 1 (
  echo [ERROR] cargo not found. Install Rust toolchain first.
  pause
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

echo Building release bundle...
call npm run tauri build
if errorlevel 1 (
  echo [ERROR] Build failed.
  pause
  exit /b 1
)

echo.
echo Build completed.
if exist "%BUNDLE_DIR%" (
  echo Opening: %BUNDLE_DIR%
  start "" "%BUNDLE_DIR%"
)

pause
