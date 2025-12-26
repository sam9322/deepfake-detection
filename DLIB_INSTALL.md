# Installing dlib on Windows

## Option 1: Use Pre-built Wheel (Recommended - Easiest)

### For Python 3.11:
```bash
pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp311-cp311-win_amd64.whl
```

### For Python 3.10:
```bash
pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp310-cp310-win_amd64.whl
```

### For Python 3.9:
```bash
pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp39-cp39-win_amd64.whl
```

### For Python 3.8:
```bash
pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp38-cp38-win_amd64.whl
```

### Auto-detect and install:
```bash
install_dlib_prebuilt.bat
```

## Option 2: Build Wheel from Source

### Prerequisites:
1. **Visual C++ Build Tools**
   - Download from: https://visualstudio.microsoft.com/downloads/
   - Install "Desktop development with C++" workload
   - Or install Build Tools for Visual Studio

2. **CMake**
   ```bash
   pip install cmake
   ```
   Or download from: https://cmake.org/download/

3. **Python Development Headers**
   - Usually included with Python installation

### Build Steps:

1. **Upgrade build tools:**
   ```bash
   python -m pip install --upgrade pip wheel setuptools cmake
   ```

2. **Build the wheel:**
   ```bash
   python -m pip wheel --no-binary :all: dlib
   ```

3. **Install the wheel:**
   ```bash
   pip install dlib-*.whl
   ```

### Using the build script:
```bash
build_dlib.bat
```

Or use the Python script:
```bash
python build_dlib_wheel.py
```

## Option 3: Using Conda (Alternative)

If you have Anaconda/Miniconda:
```bash
conda install -c conda-forge dlib
```

## Option 4: Download Pre-built Wheel Manually

1. Visit: https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip
2. Download the appropriate wheel for your Python version
3. Install with: `pip install path/to/dlib-*.whl`

## Verification

After installation, verify:
```bash
python -c "import dlib; print('dlib version:', dlib.__version__)"
```

## Troubleshooting

### Error: "Microsoft Visual C++ 14.0 or greater is required"
- Install Visual C++ Build Tools from Microsoft
- Or use pre-built wheel (Option 1)

### Error: "CMake not found"
- Install CMake: `pip install cmake`
- Or download from: https://cmake.org/download/

### Error: "Failed building wheel"
- Use pre-built wheel instead (Option 1)
- Or ensure all prerequisites are installed

## Note

dlib is **optional** for this face swap project. The code includes fallbacks:
- MediaPipe (primary face detection)
- OpenCV (fallback detection)

The face swap will work without dlib, but dlib provides additional detection capabilities.



