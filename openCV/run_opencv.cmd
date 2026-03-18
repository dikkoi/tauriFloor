@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%" >nul

if /I "%~1"=="--help" goto :help
if /I "%~1"=="-h" goto :help

set "MODE=%~1"
if "%MODE%"=="" set "MODE=measure"

set "TARGET="
if /I "%MODE%"=="measure" set "TARGET=measure_height.py"
if /I "%MODE%"=="calibrate" set "TARGET=calibration.py"
if /I "%MODE%"=="profiles" set "TARGET=analyze_laser_profiles.py"
if /I "%MODE%"=="geometry" set "TARGET=analyze_laser_line_geometry.py"

if "%TARGET%"=="" (
  echo [ERROR] Unknown mode: %MODE%
  echo Use --help to see supported modes.
  goto :fail
)

set "PY_BOOTSTRAP="
where py >nul 2>nul && set "PY_BOOTSTRAP=py -3"
if "%PY_BOOTSTRAP%"=="" (
  where python >nul 2>nul && set "PY_BOOTSTRAP=python"
)

if "%PY_BOOTSTRAP%"=="" (
  echo [ERROR] Python not found.
  echo Install Python 3.10+ and re-run.
  goto :fail
)

set "VENV_DIR=%SCRIPT_DIR%.venv"
set "PY_EXE=%VENV_DIR%\Scripts\python.exe"

if not exist "%PY_EXE%" (
  echo [SETUP] Creating virtual environment...
  call %PY_BOOTSTRAP% -m venv "%VENV_DIR%"
  if errorlevel 1 (
    echo [ERROR] Failed to create venv.
    goto :fail
  )
)

"%PY_EXE%" -c "import cv2, numpy" >nul 2>nul
if errorlevel 1 (
  echo [SETUP] Installing dependencies from requirements.txt...
  call "%PY_EXE%" -m pip install --upgrade pip
  if errorlevel 1 goto :fail
  call "%PY_EXE%" -m pip install -r "%SCRIPT_DIR%requirements.txt"
  if errorlevel 1 goto :fail
)

if /I "%MODE%"=="measure" if not exist "%SCRIPT_DIR%videos" (
  echo [WARN] Folder not found: videos
)
if /I "%MODE%"=="calibrate" if not exist "%SCRIPT_DIR%test video" (
  echo [WARN] Folder not found: test video
)

echo [RUN] %TARGET%
call "%PY_EXE%" "%SCRIPT_DIR%%TARGET%"
if errorlevel 1 goto :fail

echo.
echo [OK] Completed.
goto :done

:help
echo OpenCV runner

echo Usage:
echo   run_opencv.cmd [measure ^| calibrate ^| profiles ^| geometry]
echo.
echo Modes:
echo   measure   - run measure_height.py

echo   calibrate - run calibration.py

echo   profiles  - run analyze_laser_profiles.py

echo   geometry  - run analyze_laser_line_geometry.py

echo.
echo Example:
echo   run_opencv.cmd measure
goto :done

:fail
echo.
echo [FAILED]
pause
exit /b 1

:done
popd >nul
endlocal
exit /b 0
