@echo off
echo Installing dlib for Windows...
echo.

REM Try standard installation first
pip install dlib

REM If that fails, try with pre-built wheel
if errorlevel 1 (
    echo Standard installation failed, trying pre-built wheel...
    pip install --upgrade pip
    pip install dlib --only-binary :all:
)

REM Verify installation
python -c "import dlib; print('dlib version:', dlib.__version__)" 2>nul
if errorlevel 1 (
    echo.
    echo ERROR: dlib installation failed.
    echo.
    echo On Windows, dlib may require:
    echo 1. Visual C++ Build Tools (for compilation)
    echo 2. CMake (for building from source)
    echo 3. Or use a pre-compiled wheel
    echo.
    echo Try installing from: https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip
    echo Or: pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp311-cp311-win_amd64.whl
) else (
    echo.
    echo SUCCESS: dlib installed successfully!
)

pause



