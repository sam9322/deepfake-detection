import cv2
import numpy as np
import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

from simple_face_swap import AdvancedFaceSwap

def test_forehead_correction():
    print("Initializing AdvancedFaceSwap...")
    try:
        swapper = AdvancedFaceSwap()
    except Exception as e:
        print(f"Initialization warning (might be missing models): {e}")
        # We can still test the method if we instantiate manually or if init passes partially
        # But looking at init, it catches exceptions.
        swapper = AdvancedFaceSwap() 

    # Create dummy images (100x100)
    # Source: Mid gray
    src = np.full((100, 100, 3), 128, dtype=np.uint8)
    
    # Target: Darker gray (to test lightness transfer)
    tgt = np.full((100, 100, 3), 64, dtype=np.uint8)
    
    # Mock landmarks
    # Forehead points (roughly top center 20x20 box)
    forehead_pts = np.array([
        [40, 20], [60, 20], [60, 40], [40, 40]
    ], dtype=np.int32)
    
    face_data = {
        'landmarks': np.zeros((468, 2)), # Dummy
        'key_landmarks': {
            'forehead': forehead_pts,
            # Eyebrows needed to close the polygon in Method 1
            'left_eyebrow': np.array([[30, 45], [45, 45]], dtype=np.int32),
            'right_eyebrow': np.array([[55, 45], [70, 45]], dtype=np.int32)
        }
    }
    
    print("Testing _correct_forehead_color...")
    try:
        # Check original center color
        print(f"Original center color: {src[30, 50]}")
        
        result = swapper._correct_forehead_color(src, tgt, face_data)
        print("Function executed successfully.")
        
        # Check if color changed in the center (forehead area)
        # Should be closer to target (64) than source (128)
        center_color = result[30, 50]
        print(f"Center color after execution: {center_color}")
        
        if np.mean(center_color) < 120:
            print("SUCCESS: Color shifted towards target.")
        else:
            print("WARNING: Color did not shift significantly.")
            
    except Exception as e:
        print(f"FAILED with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_forehead_correction()
