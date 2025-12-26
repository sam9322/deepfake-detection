@echo off
echo ============================================================
echo Installing dlib using pre-built wheel
echo ============================================================
echo.

REM Get Python version
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo Python version: %PYTHON_VERSION%

REM Extract major.minor version
for /f "tokens=1,2 delims=." %%a in ("%PYTHON_VERSION%") do (
    set PY_MAJOR=%%a
    set PY_MINOR=%%b
)

echo Python %PY_MAJOR%.%PY_MINOR%
echo.

REM Try to install from pre-built wheel repository
echo Attempting to install dlib from pre-built wheels...
echo.

REM Try common Python versions
if "%PY_MAJOR%.%PY_MINOR%"=="3.11" (
    echo Installing for Python 3.11...
    pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp311-cp311-win_amd64.whl
) else if "%PY_MAJOR%.%PY_MINOR%"=="3.10" (
    echo Installing for Python 3.10...
    pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp310-cp310-win_amd64.whl
) else if "%PY_MAJOR%.%PY_MINOR%"=="3.9" (
    echo Installing for Python 3.9...
    pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp39-cp39-win_amd64.whl
) else if "%PY_MAJOR%.%PY_MINOR%"=="3.8" (
    echo Installing for Python 3.8...
    pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp38-cp38-win_amd64.whl
) else (
    echo Python version %PY_MAJOR%.%PY_MINOR% not found in pre-built wheels.
    echo Attempting standard installation...
    pip install dlib
)

echo.
echo ============================================================
echo Verifying installation...
echo ============================================================
python -c "import dlib; print('SUCCESS: dlib', dlib.__version__, 'installed!')" 2>nul
if errorlevel 1 (
    echo.
    echo ERROR: dlib installation failed or not found.
    echo.
    echo Options:
    echo 1. Build from source (requires Visual C++ Build Tools and CMake)
    echo 2. Download wheel manually from: https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip
    echo 3. Use conda: conda install -c conda-forge dlib
) else (
    echo.
    echo dlib is ready to use!
)

pause



