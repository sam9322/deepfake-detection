@echo off
echo ============================================================
echo Building dlib Wheel for Windows
echo ============================================================
echo.

REM Check Python
python --version
if errorlevel 1 (
    echo ERROR: Python not found!
    pause
    exit /b 1
)

echo.
echo Step 1: Upgrading build tools...
python -m pip install --upgrade pip wheel setuptools cmake

echo.
echo Step 2: Installing build dependencies...
python -m pip install cmake

echo.
echo Step 3: Building dlib wheel...
echo NOTE: This requires Visual C++ Build Tools and may take 10-30 minutes
echo.

REM Try to build wheel
python -m pip wheel --no-binary :all: dlib

if errorlevel 1 (
    echo.
    echo ============================================================
    echo BUILD FAILED
    echo ============================================================
    echo.
    echo Possible reasons:
    echo 1. Visual C++ Build Tools not installed
    echo    Download from: https://visualstudio.microsoft.com/downloads/
    echo    Install "Desktop development with C++" workload
    echo.
    echo 2. CMake not found
    echo    Install from: https://cmake.org/download/
    echo    Or: pip install cmake
    echo.
    echo 3. Python development headers missing
    echo.
    echo Alternative: Use pre-built wheel
    echo Run: install_dlib_prebuilt.bat
    echo.
) else (
    echo.
    echo ============================================================
    echo BUILD SUCCESSFUL
    echo ============================================================
    echo.
    echo Wheel file created in current directory
    echo Install with: pip install dlib-*.whl
    echo.
)

pause



