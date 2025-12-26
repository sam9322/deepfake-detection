"""
Script to build dlib wheel for Windows
Requires: CMake, Visual C++ Build Tools, and Python development headers
"""

import subprocess
import sys
import os

def check_requirements():
    """Check if required tools are available"""
    print("Checking requirements...")
    
    # Check Python version
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    print(f"Python version: {python_version}")
    
    # Check pip
    try:
        result = subprocess.run([sys.executable, "-m", "pip", "--version"], 
                              capture_output=True, text=True)
        print(f"pip: {result.stdout.strip()}")
    except Exception as e:
        print(f"Error checking pip: {e}")
        return False
    
    # Check CMake
    try:
        result = subprocess.run(["cmake", "--version"], 
                              capture_output=True, text=True)
        print(f"CMake: {result.stdout.strip().split()[2]}")
    except FileNotFoundError:
        print("WARNING: CMake not found. Install CMake from https://cmake.org/download/")
        print("Or install via: pip install cmake")
        return False
    
    return True

def build_dlib_wheel():
    """Build dlib wheel from source"""
    print("\n" + "="*60)
    print("Building dlib wheel...")
    print("="*60 + "\n")
    
    try:
        # Upgrade build tools
        print("Upgrading build tools...")
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", 
                       "pip", "wheel", "setuptools", "cmake"], check=True)
        
        # Download dlib source
        print("\nDownloading dlib source...")
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-binary", ":all:", 
                       "dlib"], check=True)
        
        # Build wheel
        print("\nBuilding dlib wheel (this may take 10-30 minutes)...")
        result = subprocess.run([sys.executable, "-m", "pip", "wheel", 
                               "--no-binary", ":all:", "dlib"], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("\n" + "="*60)
            print("SUCCESS: dlib wheel built successfully!")
            print("="*60)
            print("\nWheel file location: Check the current directory for .whl file")
            print("Install with: pip install dlib-*.whl")
            return True
        else:
            print("\n" + "="*60)
            print("ERROR: Building wheel failed")
            print("="*60)
            print(result.stderr)
            return False
            
    except subprocess.CalledProcessError as e:
        print(f"\nError: {e}")
        print("\nNote: Building dlib requires:")
        print("1. Visual C++ Build Tools (for Windows)")
        print("2. CMake")
        print("3. Python development headers")
        return False
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        return False

if __name__ == "__main__":
    print("="*60)
    print("dlib Wheel Builder for Windows")
    print("="*60 + "\n")
    
    if not check_requirements():
        print("\n" + "="*60)
        print("Requirements check failed!")
        print("="*60)
        print("\nAlternative: Use pre-built wheel")
        print("Download from: https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip")
        sys.exit(1)
    
    print("\nRequirements OK!")
    response = input("\nProceed with building dlib wheel? (y/n): ")
    
    if response.lower() == 'y':
        success = build_dlib_wheel()
        if not success:
            print("\n" + "="*60)
            print("BUILD FAILED")
            print("="*60)
            print("\nTry installing pre-built wheel instead:")
            print("pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x_pip/raw/main/wheels/dlib-19.24.0-cp311-cp311-win_amd64.whl")
    else:
        print("Build cancelled.")



