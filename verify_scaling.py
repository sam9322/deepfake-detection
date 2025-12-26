import cv2
import numpy as np
import sys
import os

sys.path.append(os.getcwd())
from simple_face_swap import AdvancedFaceSwap

def test_scaling():
    swapper = AdvancedFaceSwap()
    
    # Create a dummy 200x200 image
    src_img = np.zeros((200, 200, 3), dtype=np.uint8)
    # Draw a box to visualize scaling
    cv2.rectangle(src_img, (50, 50), (150, 150), (255, 255, 255), 2)
    
    # Landmarks
    # Eye distance = 40
    src_left_eye = np.array([[80, 80]], dtype=np.float32)
    src_right_eye = np.array([[120, 80]], dtype=np.float32)
    # Chin distance from eye line = 70 (Short face)
    src_chin = np.array([[100, 150]], dtype=np.float32)
    
    # Cheek distance = 80
    src_left_cheek = np.array([[60, 120]], dtype=np.float32)
    src_right_cheek = np.array([[140, 120]], dtype=np.float32)

    src_data = {
        'key_landmarks': {
            'left_eye': src_left_eye,
            'right_eye': src_right_eye,
            'chin': src_chin,
            'left_cheek': src_left_cheek,
            'right_cheek': src_right_cheek
        }
    }
    
    # Target
    # Eye distance = 40 (Same eye spacing, so global scale is 1.0)
    tgt_left_eye = np.array([[80, 80]], dtype=np.float32)
    tgt_right_eye = np.array([[120, 80]], dtype=np.float32)
    # Chin distance = 90 (Long face) -> Should trigger Y scaling > 1.0
    tgt_chin = np.array([[100, 170]], dtype=np.float32)
    
    # Cheek distance = 80 (Same width) -> Scale X = 1.0
    tgt_left_cheek = np.array([[60, 120]], dtype=np.float32)
    tgt_right_cheek = np.array([[140, 120]], dtype=np.float32)
    
    tgt_data = {
        'key_landmarks': {
            'left_eye': tgt_left_eye,
            'right_eye': tgt_right_eye,
            'chin': tgt_chin,
            'left_cheek': tgt_left_cheek,
            'right_cheek': tgt_right_cheek
        }
    }
    
    print("Running _align_face_endpoints scaling test...")
    try:
        # Expected: Vertical scaling around (100, 80)
        # Ratio = 90 / 70 = 1.28
        result = swapper._align_face_endpoints(src_img, src_data, tgt_data, (200, 200))
        
        # Check where the bottom line (y=150) moved to
        # Pixels at (100, 150) should move to approx 80 + (150-80)*1.28 = 80 + 89.6 = 169.6
        
        # We can check a point in the result image
        # Let's verify by checking pixel values
        # Original bottom line was at 150. New bottom line should be at ~170.
        
        # Scan for the line
        last_white_y = 0
        for y in range(199, 0, -1):
            if result[y, 100, 0] > 100:
                last_white_y = y
                break
        
        print(f"Original Line Y: 152 (150+width)")
        print(f"New Line Y: {last_white_y}")
        
        if last_white_y > 160:
            print("SUCCESS: Image was vertically scaled.")
        else:
            print("FAILURE: Image was not scaled significantly.")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_scaling()
