@echo off
echo Building dlib wheel...
echo.
echo This will:
echo 1. Install build dependencies
echo 2. Download dlib source
echo 3. Build wheel file
echo.
echo NOTE: Requires Visual C++ Build Tools (may take 10-30 minutes)
echo.
pause

python -m pip install --upgrade pip wheel setuptools cmake

echo.
echo Starting wheel build...
python -m pip wheel --no-binary :all: dlib

if exist dlib-*.whl (
    echo.
    echo ============================================================
    echo SUCCESS! Wheel file created: dlib-*.whl
    echo ============================================================
    echo.
    echo Install with: pip install dlib-*.whl
) else (
    echo.
    echo ============================================================
    echo BUILD FAILED
    echo ============================================================
    echo.
    echo Try using pre-built wheel instead:
    echo install_dlib_prebuilt.bat
)

pause



