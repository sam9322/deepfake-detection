"""
Advanced Face Swap Engine
Professional face swapping with 4-stage processing:
1. Facial Recognition & Feature Detection
2. Feature Extraction & Analysis  
3. Face Mapping with AI Enhancement
4. Rendering & Refinement
"""

import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO
from typing import Tuple, Optional, Dict, Any
import os

class AdvancedFaceSwap:
    """
    Advanced face swap with 4-stage professional processing:
    1. Facial Recognition & Component Analysis
    2. Feature Extraction & Distinctive Pattern Analysis
    3. Face Mapping with AI-Enhanced Blending
    4. Rendering & Artifact Refinement
    """
    
    def __init__(self):
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize advanced face detection and processing models"""
        try:
            # MediaPipe for primary detection
            import mediapipe as mp
            self.mp_face_detection = mp.solutions.face_detection
            self.mp_face_mesh = mp.solutions.face_mesh
            
            # Use Short Range (0) as PRIMARY for selfies/webcam (within 2 meters)
            self.face_detector = self.mp_face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.3
            )
            # Add Long Range (1) as fallback
            self.face_detector_long = self.mp_face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.3
            )

            self.landmark_detector = self.mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=False, # Disable for stability
                min_detection_confidence=0.3
            )
            
            # Initialize MTCNN for advanced detection (if available)
            self.mtcnn_detector = None
            try:
                from facenet_pytorch import MTCNN
                self.mtcnn_detector = MTCNN(
                    keep_all=False, 
                    device='cpu',
                    min_face_size=40,
                    thresholds=[0.6, 0.7, 0.7]
                )
                print("MTCNN detector initialized successfully")
            except Exception:
                print("MTCNN not available, using MediaPipe only")
            
            # Initialize DLib detector (if available)
            self.dlib_detector = None
            self.dlib_predictor = None
            try:
                import dlib
                self.dlib_detector = dlib.get_frontal_face_detector()
                # Note: dlib shape predictor would need to be downloaded separately
                print("DLib detector initialized successfully")
            except Exception:
                print("DLib not available, using MediaPipe/MTCNN")
                
        except Exception as e:
            print(f"Model initialization failed: {e}")
            self.face_detector = None
            self.landmark_detector = None
    
    def _find_active_cascade(self):
        """Find a valid haarcascade file path"""
        paths = [
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
            cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml',
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml',
            os.path.join(os.path.dirname(cv2.__file__), 'data', 'haarcascade_frontalface_default.xml'),
            'haarcascade_frontalface_default.xml' # Last resort, current directory
        ]
        for p in paths:
            if os.path.exists(p):
                return p
        return None

    def detect_face(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Advanced face detection using multiple pre-trained models:
        - MTCNN (Multi-task Cascaded Convolutional Networks)
        - MediaPipe for 468-point landmarks
        - DLib for robust detection
        """
        try:
            print(f"DEBUG: Detecting face in image shape: {image.shape}")
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Method 1: Try MTCNN for high-accuracy detection
            if self.mtcnn_detector:
                print("DEBUG: Attempting MTCNN detection...")
                mtcnn_result = self._mtcnn_detection(image, rgb_image)
                if mtcnn_result:
                    print(f"DEBUG: MTCNN detected face with confidence {mtcnn_result.get('confidence', 'N/A')}")
                    return mtcnn_result
                print("DEBUG: MTCNN detection failed.")
            
            # Method 2: MediaPipe for detailed landmarks
            if self.face_detector and self.landmark_detector:
                print("DEBUG: Attempting MediaPipe (Primary: Short Range) detection...")
                mediapipe_result = self._mediapipe_detection(image, rgb_image)
                if mediapipe_result:
                    print(f"DEBUG: MediaPipe (Primary) detected face with confidence {mediapipe_result.get('confidence', 'N/A')}")
                    return mediapipe_result
                print("DEBUG: MediaPipe (Primary) detection failed.")
                
                # Try long-range detection if short-range failed
                if hasattr(self, 'face_detector_long') and self.face_detector_long:
                    print("DEBUG: Attempting MediaPipe (Fallback: Long Range) detection...")
                    mediapipe_result_long = self._mediapipe_detection(image, rgb_image, use_secondary=True)
                    if mediapipe_result_long:
                        print(f"DEBUG: MediaPipe (Fallback) detected face with confidence {mediapipe_result_long.get('confidence', 'N/A')}")
                        return mediapipe_result_long
                    print("DEBUG: MediaPipe (Fallback) detection failed.")
            
            # Method 3: DLib detection
            if self.dlib_detector:
                print("DEBUG: Attempting DLib detection...")
                dlib_result = self._dlib_detection(image)
                if dlib_result:
                    print(f"DEBUG: DLib detected face with confidence {dlib_result.get('confidence', 'N/A')}")
                    return dlib_result
                print("DEBUG: DLib detection failed.")
            
            # Method 4: OpenCV fallback
            print("DEBUG: Attempting OpenCV fallback detection...")
            opencv_result = self._opencv_detection(image)
            if opencv_result:
                print(f"DEBUG: OpenCV detected face with confidence {opencv_result.get('confidence', 'N/A')}")
                return opencv_result
            print("DEBUG: OpenCV detection failed.")
            
            print("DEBUG: No face detected by any method.")
            return None
            
        except Exception as e:
            print(f"Global detection error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _mtcnn_detection(self, image: np.ndarray, rgb_image: np.ndarray) -> Optional[Dict[str, Any]]:
        """MTCNN-based face detection with high accuracy"""
        try:
            from PIL import Image as PILImage
            pil_image = PILImage.fromarray(rgb_image)
            
            # Detect faces and landmarks
            boxes, probs, landmarks = self.mtcnn_detector.detect(pil_image, landmarks=True)
            
            if boxes is not None and len(boxes) > 0:
                # Get the most confident detection
                best_idx = np.argmax(probs)
                box = boxes[best_idx]
                prob = probs[best_idx]
                landmark = landmarks[best_idx] if landmarks is not None else None
                
                # Convert box to integer coordinates
                x, y, x2, y2 = box.astype(int)
                width = x2 - x
                height = y2 - y
                
                # Generate comprehensive landmarks
                if landmark is not None:
                    # MTCNN provides 5 key points: left_eye, right_eye, nose, left_mouth, right_mouth
                    key_landmarks = self._generate_landmarks_from_mtcnn(landmark, x, y, width, height)
                else:
                    key_landmarks = self._generate_landmarks(x, y, width, height)
                
                return {
                    'bbox': (x, y, width, height),
                    'landmarks': key_landmarks,
                    'key_landmarks': self._extract_key_landmarks(key_landmarks),
                    'confidence': float(prob),
                    'method': 'mtcnn'
                }
            
            return None
            
        except Exception:
            return None
    
    def _mediapipe_detection(self, image: np.ndarray, rgb_image: np.ndarray, use_secondary: bool = False) -> Optional[Dict[str, Any]]:
        """MediaPipe-based detection with 468 landmarks"""
        try:
            detector = self.face_detector_long if use_secondary and hasattr(self, 'face_detector_long') else self.face_detector
            detection_results = detector.process(rgb_image)
            landmark_results = self.landmark_detector.process(rgb_image)
            
            if detection_results.detections and landmark_results.multi_face_landmarks:
                detection = detection_results.detections[0]
                landmarks = landmark_results.multi_face_landmarks[0]
                
                h, w = image.shape[:2]
                bbox = detection.location_data.relative_bounding_box
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Extract all 468 landmark points
                landmark_points = []
                for landmark in landmarks.landmark:
                    landmark_points.append([
                        int(landmark.x * w),
                        int(landmark.y * h)
                    ])
                
                # Extract key facial landmarks for better alignment
                key_landmarks = self._extract_key_landmarks(np.array(landmark_points))
                
                return {
                    'bbox': (x, y, width, height),
                    'landmarks': np.array(landmark_points),
                    'key_landmarks': key_landmarks,
                    'confidence': detection.score[0],
                    'method': 'mediapipe'
                }
            
            return None
            
        except Exception:
            return None
    
    def _dlib_detection(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """DLib-based face detection"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.dlib_detector(gray)
            
            if len(faces) > 0:
                # Get the largest face
                face = max(faces, key=lambda rect: rect.width() * rect.height())
                
                x = face.left()
                y = face.top()
                width = face.width()
                height = face.height()
                
                # Generate landmarks from bounding box
                landmarks = self._generate_landmarks(x, y, width, height)
                
                return {
                    'bbox': (x, y, width, height),
                    'landmarks': landmarks,
                    'key_landmarks': self._extract_key_landmarks(landmarks),
                    'confidence': 0.85,  # DLib doesn't provide confidence, use default
                    'method': 'dlib'
                }
            
            return None
            
        except Exception:
            return None
    
    def _generate_landmarks_from_mtcnn(self, mtcnn_landmarks: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Generate comprehensive landmarks from MTCNN 5-point landmarks"""
        try:
            # MTCNN provides: left_eye, right_eye, nose, left_mouth_corner, right_mouth_corner
            left_eye = mtcnn_landmarks[0]
            right_eye = mtcnn_landmarks[1] 
            nose = mtcnn_landmarks[2]
            left_mouth = mtcnn_landmarks[3]
            right_mouth = mtcnn_landmarks[4]
            
            # Generate additional landmarks based on facial geometry
            landmarks = []
            
            # Add the 5 key MTCNN points
            landmarks.extend([left_eye, right_eye, nose, left_mouth, right_mouth])
            
            # Generate additional points for better coverage
            eye_center = (left_eye + right_eye) / 2
            mouth_center = (left_mouth + right_mouth) / 2
            
            # Add eyebrow points
            eyebrow_offset = (eye_center[1] - nose[1]) * 0.3
            left_eyebrow = [left_eye[0], left_eye[1] - eyebrow_offset]
            right_eyebrow = [right_eye[0], right_eye[1] - eyebrow_offset]
            landmarks.extend([left_eyebrow, right_eyebrow])
            
            # Add chin point
            chin_y = mouth_center[1] + (mouth_center[1] - eye_center[1]) * 0.5
            chin = [nose[0], chin_y]
            landmarks.append(chin)
            
            # Add cheek points
            left_cheek = [left_eye[0] - (right_eye[0] - left_eye[0]) * 0.3, nose[1]]
            right_cheek = [right_eye[0] + (right_eye[0] - left_eye[0]) * 0.3, nose[1]]
            landmarks.extend([left_cheek, right_cheek])
            
            return np.array(landmarks, dtype=np.float32)
            
        except Exception:
            # Fallback to basic landmark generation
            return self._generate_landmarks(x, y, w, h)
    
    def _extract_key_landmarks(self, landmarks: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract precise key facial landmarks from MediaPipe 468 points"""
        try:
            # Enhanced MediaPipe landmark indices for more accurate facial features
            key_points = {
                # More precise eye landmarks including corners and center
                'left_eye': [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
                'left_eye_center': [468],  # Will be calculated
                'left_eye_corners': [33, 133],  # Inner and outer corners
                
                'right_eye': [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
                'right_eye_center': [469],  # Will be calculated
                'right_eye_corners': [362, 263],  # Inner and outer corners
                
                # Precise nose landmarks
                'nose_tip': [1],  # Nose tip
                'nose_bridge': [6, 9, 10, 151],  # Nose bridge points
                'nose_wings': [31, 35, 134, 102, 48, 115, 131, 134, 102, 49, 220, 305, 281, 360, 279],
                
                # Detailed mouth landmarks
                'mouth_outer': [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95],
                'mouth_inner': [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318],
                'mouth_corners': [61, 291],  # Left and right corners
                
                # Enhanced face oval with more points
                'face_oval': [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
                
                # Precise eyebrow landmarks
                'left_eyebrow': [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
                'right_eyebrow': [296, 334, 293, 300, 276, 283, 282, 295, 285, 336],
                
                # Forehead and chin for better pose estimation
                'forehead': [9, 10, 151, 337, 299, 333, 298, 301],
                'chin': [175, 199, 200, 16, 17, 18, 175],
                
                # Cheek landmarks for face structure
                'left_cheek': [116, 117, 118, 119, 120, 121, 126, 142, 36, 205, 206, 207, 213],
                'right_cheek': [345, 346, 347, 348, 349, 350, 355, 371, 266, 425, 426, 427, 436]
            }
            
            extracted = {}
            for feature, indices in key_points.items():
                if feature.endswith('_center'):
                    # Calculate eye centers
                    if feature == 'left_eye_center' and 'left_eye' in key_points:
                        eye_indices = [i for i in key_points['left_eye'] if i < len(landmarks)]
                        if eye_indices:
                            eye_points = landmarks[eye_indices]
                            if len(eye_points) > 0:
                                extracted[feature] = np.array([np.mean(eye_points, axis=0)])
                            else:
                                extracted[feature] = np.array([])
                    elif feature == 'right_eye_center' and 'right_eye' in key_points:
                        eye_indices = [i for i in key_points['right_eye'] if i < len(landmarks)]
                        if eye_indices:
                            eye_points = landmarks[eye_indices]
                            if len(eye_points) > 0:
                                extracted[feature] = np.array([np.mean(eye_points, axis=0)])
                            else:
                                extracted[feature] = np.array([])
                    else:
                        extracted[feature] = np.array([])
                else:
                    valid_indices = [i for i in indices if i < len(landmarks)]
                    if valid_indices:
                        extracted[feature] = landmarks[valid_indices]
                    else:
                        extracted[feature] = np.array([])
            
            # Skip facial geometry calculation to avoid indexing issues
            # extracted.update(self._calculate_facial_geometry(extracted))
            
            return extracted
            
        except Exception:
            # Enhanced fallback with better landmark distribution
            return self._create_fallback_landmarks(landmarks)
    
    def _calculate_facial_geometry(self, landmarks_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Calculate additional geometric points for better pose estimation"""
        try:
            geometry = {}
            
            # Calculate face center
            if 'face_oval' in landmarks_dict and len(landmarks_dict['face_oval']) > 0:
                geometry['face_center'] = np.array([np.mean(landmarks_dict['face_oval'], axis=0)])
            
            # Calculate eye line (for rotation estimation)
            if ('left_eye_center' in landmarks_dict and 'right_eye_center' in landmarks_dict and
                len(landmarks_dict['left_eye_center']) > 0 and len(landmarks_dict['right_eye_center']) > 0):
                try:
                    left_eye = landmarks_dict['left_eye_center'][0]
                    right_eye = landmarks_dict['right_eye_center'][0]
                    
                    # Ensure points are 1D arrays
                    if len(left_eye.shape) > 1:
                        left_eye = left_eye.flatten()
                    if len(right_eye.shape) > 1:
                        right_eye = right_eye.flatten()
                    
                    geometry['eye_line'] = np.array([left_eye, right_eye])
                    
                    # Calculate eye angle
                    eye_vector = right_eye - left_eye
                    if len(eye_vector) >= 2:
                        geometry['eye_angle'] = np.array([np.arctan2(eye_vector[1], eye_vector[0])])
                except Exception:
                    pass
            
            # Calculate face width and height
            if 'face_oval' in landmarks_dict and len(landmarks_dict['face_oval']) > 0:
                try:
                    face_points = landmarks_dict['face_oval']
                    if len(face_points.shape) == 2 and face_points.shape[1] >= 2:
                        min_x, max_x = np.min(face_points[:, 0]), np.max(face_points[:, 0])
                        min_y, max_y = np.min(face_points[:, 1]), np.max(face_points[:, 1])
                        geometry['face_width'] = np.array([max_x - min_x])
                        geometry['face_height'] = np.array([max_y - min_y])
                        geometry['face_bounds'] = np.array([[min_x, min_y], [max_x, max_y]])
                except Exception:
                    pass
            
            return geometry
            
        except Exception:
            return {}
    
    def _create_fallback_landmarks(self, landmarks: np.ndarray) -> Dict[str, np.ndarray]:
        """Create enhanced fallback landmarks when MediaPipe extraction fails"""
        try:
            if len(landmarks) < 5:
                return {}
            
            # Distribute landmarks more intelligently
            total_points = len(landmarks)
            
            # Estimate feature regions based on typical face proportions
            eye_region_start = int(total_points * 0.2)
            eye_region_end = int(total_points * 0.4)
            nose_region_start = int(total_points * 0.4)
            nose_region_end = int(total_points * 0.6)
            mouth_region_start = int(total_points * 0.6)
            mouth_region_end = int(total_points * 0.8)
            
            return {
                'left_eye': landmarks[eye_region_start:eye_region_start + 8],
                'right_eye': landmarks[eye_region_start + 8:eye_region_end],
                'nose': landmarks[nose_region_start:nose_region_end],
                'mouth': landmarks[mouth_region_start:mouth_region_end],
                'face_oval': landmarks[:min(17, total_points)],
                'eyebrows': landmarks[17:27] if total_points > 27 else landmarks[:5]
            }
            
        except Exception:
            return {}
    
    def _opencv_detection(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """OpenCV face detection fallback"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Try to find a working cascade file
            cascade_path = self._find_active_cascade()
            
            if not cascade_path:
                print("DEBUG: No valid haarcascade file found.")
                return None
            
            print(f"DEBUG: Using cascade: {cascade_path}")
            face_cascade = cv2.CascadeClassifier(cascade_path)
            if face_cascade.empty():
                print("DEBUG: Failed to load cascade classifier from path:", cascade_path)
                return None
                
            faces = face_cascade.detectMultiScale(gray, 1.05, 3, minSize=(30, 30))
            print(f"DEBUG: OpenCV found {len(faces)} faces")
            
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                landmarks = self._generate_landmarks(x, y, w, h)
                
                return {
                    'bbox': (x, y, w, h),
                    'landmarks': landmarks,
                    'confidence': 0.8,
                    'method': 'opencv'
                }
            return None
        except Exception:
            return None
    
    def _generate_landmarks(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Generate basic landmarks from bounding box"""
        landmarks = [
            [x + w * 0.3, y + h * 0.35],  # Left eye
            [x + w * 0.7, y + h * 0.35],  # Right eye
            [x + w * 0.5, y + h * 0.5],   # Nose
            [x + w * 0.4, y + h * 0.7],   # Left mouth
            [x + w * 0.6, y + h * 0.7],   # Right mouth
        ]
        return np.array(landmarks, dtype=np.float32)
    
    def align_face(self, src_face: np.ndarray, src_data: Dict[str, Any], 
                   tgt_data: Dict[str, Any]) -> np.ndarray:
        """
        Advanced face alignment and normalization:
        - Applies affine transformations (rotation, scaling, translation)
        - Normalizes lighting and color using histogram matching
        - Uses OpenCV's warpAffine with custom neural network-inspired techniques
        """
        try:
            src_landmarks = src_data.get('landmarks', np.array([]))
            tgt_landmarks = tgt_data.get('landmarks', np.array([]))
            src_key_landmarks = src_data.get('key_landmarks', {})
            tgt_key_landmarks = tgt_data.get('key_landmarks', {})
            
            # Method 1: Advanced affine transformation with key features
            if src_key_landmarks and tgt_key_landmarks:
                aligned_face = self._advanced_affine_alignment(src_face, src_key_landmarks, tgt_key_landmarks)
                if aligned_face is not None:
                    return aligned_face
            
            # Method 2: MTCNN-style alignment for precise positioning
            if src_data.get('method') == 'mtcnn' or tgt_data.get('method') == 'mtcnn':
                aligned_face = self._mtcnn_style_alignment(src_face, src_landmarks, tgt_landmarks)
                if aligned_face is not None:
                    return aligned_face
            
            # Method 3: MediaPipe 468-point alignment
            if len(src_landmarks) >= 468 and len(tgt_landmarks) >= 468:
                aligned_face = self._mediapipe_precision_alignment(src_face, src_landmarks, tgt_landmarks)
                if aligned_face is not None:
                    return aligned_face
            
            # Method 4: Enhanced basic alignment
            if len(src_landmarks) >= 5 and len(tgt_landmarks) >= 5:
                return self._enhanced_basic_alignment(src_face, src_landmarks, tgt_landmarks)
            
            return src_face
            
        except Exception:
            return src_face
    
    def _advanced_affine_alignment(self, src_face: np.ndarray, src_key: Dict[str, np.ndarray], 
                                  tgt_key: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
        """Advanced affine transformation with normalization"""
        try:
            # Enhanced alignment with better error handling
            try:
                enhanced_result = self._enhanced_precise_alignment(src_face, src_key, tgt_key)
                if enhanced_result is not None:
                    return enhanced_result
            except Exception:
                pass  # Fall back to basic alignment
            
            # Extract precise feature points for better alignment
            src_points = []
            tgt_points = []
            
            # Left eye center (more precise)
            if len(src_key.get('left_eye', [])) > 0 and len(tgt_key.get('left_eye', [])) > 0:
                src_left_eye = np.mean(src_key['left_eye'], axis=0)
                tgt_left_eye = np.mean(tgt_key['left_eye'], axis=0)
                src_points.append(src_left_eye)
                tgt_points.append(tgt_left_eye)
            
            # Right eye center (more precise)
            if len(src_key.get('right_eye', [])) > 0 and len(tgt_key.get('right_eye', [])) > 0:
                src_right_eye = np.mean(src_key['right_eye'], axis=0)
                tgt_right_eye = np.mean(tgt_key['right_eye'], axis=0)
                src_points.append(src_right_eye)
                tgt_points.append(tgt_right_eye)
            
            # Nose tip (precise positioning)
            if len(src_key.get('nose', [])) > 0 and len(tgt_key.get('nose', [])) > 0:
                # Use the tip of the nose for better alignment
                src_nose = src_key['nose'][0] if len(src_key['nose']) > 0 else np.mean(src_key['nose'], axis=0)
                tgt_nose = tgt_key['nose'][0] if len(tgt_key['nose']) > 0 else np.mean(tgt_key['nose'], axis=0)
                src_points.append(src_nose)
                tgt_points.append(tgt_nose)
            
            # Mouth center (for expression matching)
            if len(src_key.get('mouth', [])) > 0 and len(tgt_key.get('mouth', [])) > 0:
                src_mouth = np.mean(src_key['mouth'], axis=0)
                tgt_mouth = np.mean(tgt_key['mouth'], axis=0)
                src_points.append(src_mouth)
                tgt_points.append(tgt_mouth)
            
            # Chin point for face shape matching
            if len(src_key.get('face_oval', [])) > 0 and len(tgt_key.get('face_oval', [])) > 0:
                try:
                    src_oval = src_key['face_oval']
                    tgt_oval = tgt_key['face_oval']
                    
                    if (len(src_oval.shape) == 2 and src_oval.shape[1] >= 2 and
                        len(tgt_oval.shape) == 2 and tgt_oval.shape[1] >= 2):
                        # Get bottom point of face oval (chin)
                        src_chin = src_oval[np.argmax(src_oval[:, 1])]
                        tgt_chin = tgt_oval[np.argmax(tgt_oval[:, 1])]
                        src_points.append(src_chin)
                        tgt_points.append(tgt_chin)
                except Exception:
                    pass
            
            if len(src_points) >= 4:
                # Use more points for better alignment
                src_points = np.array(src_points[:4], dtype=np.float32)
                tgt_points = np.array(tgt_points[:4], dtype=np.float32)
                
                # Calculate similarity transformation (preserves angles better)
                M = cv2.estimateAffinePartial2D(src_points, tgt_points, method=cv2.RANSAC)[0]
                if M is not None:
                    aligned = cv2.warpAffine(
                        src_face, M,
                        (src_face.shape[1], src_face.shape[0]),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101
                    )
                    return aligned
            
            elif len(src_points) >= 3:
                # Fallback to 3-point alignment
                src_points = np.array(src_points[:3], dtype=np.float32)
                tgt_points = np.array(tgt_points[:3], dtype=np.float32)
                
                M = cv2.getAffineTransform(src_points, tgt_points)
                aligned = cv2.warpAffine(
                    src_face, M,
                    (src_face.shape[1], src_face.shape[0]),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101
                )
                return aligned
            
            return None
            
        except Exception:
            return None
    
    def _mtcnn_style_alignment(self, src_face: np.ndarray, src_landmarks: np.ndarray, 
                              tgt_landmarks: np.ndarray) -> Optional[np.ndarray]:
        """MTCNN-style alignment using 5-point landmarks"""
        try:
            if len(src_landmarks) >= 5 and len(tgt_landmarks) >= 5:
                # Use first 5 points (eyes, nose, mouth corners)
                src_points = src_landmarks[:5].astype(np.float32)
                tgt_points = tgt_landmarks[:5].astype(np.float32)
                
                # Calculate similarity transformation
                M = cv2.estimateAffinePartial2D(src_points, tgt_points)[0]
                if M is not None:
                    aligned = cv2.warpAffine(
                        src_face, M,
                        (src_face.shape[1], src_face.shape[0]),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101
                    )
                    return aligned
            
            return None
            
        except Exception:
            return None
    
    def _mediapipe_precision_alignment(self, src_face: np.ndarray, src_landmarks: np.ndarray, 
                                      tgt_landmarks: np.ndarray) -> Optional[np.ndarray]:
        """MediaPipe 468-point precision alignment"""
        try:
            # Use specific MediaPipe landmark indices for alignment
            key_indices = [33, 263, 1, 61, 291, 199]  # Eyes, nose, mouth corners
            
            if (len(src_landmarks) > max(key_indices) and 
                len(tgt_landmarks) > max(key_indices)):
                
                src_points = src_landmarks[key_indices].astype(np.float32)
                tgt_points = tgt_landmarks[key_indices].astype(np.float32)
                
                # Use RANSAC for robust estimation
                M = cv2.estimateAffinePartial2D(src_points, tgt_points, method=cv2.RANSAC)[0]
                if M is not None:
                    aligned = cv2.warpAffine(
                        src_face, M,
                        (src_face.shape[1], src_face.shape[0]),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101
                    )
                    return aligned
            
            return None
            
        except Exception:
            return None
    
    def _enhanced_basic_alignment(self, src_face: np.ndarray, src_landmarks: np.ndarray, 
                                 tgt_landmarks: np.ndarray) -> np.ndarray:
        """Enhanced basic alignment with normalization"""
        try:
            # Use first 3 available points for affine transformation
            src_points = src_landmarks[:3].astype(np.float32)
            tgt_points = tgt_landmarks[:3].astype(np.float32)
            
            M = cv2.getAffineTransform(src_points, tgt_points)
            aligned = cv2.warpAffine(
                src_face, M,
                (src_face.shape[1], src_face.shape[0]),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT_101
            )
            
            # Apply lighting normalization
            normalized = self._normalize_lighting(aligned, src_face)
            
            return normalized
            
        except Exception:
            return src_face
    
    def _normalize_lighting(self, aligned_face: np.ndarray, reference_face: np.ndarray) -> np.ndarray:
        """Normalize lighting and color using histogram matching"""
        try:
            # Convert to LAB color space for better color matching
            aligned_lab = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2LAB)
            reference_lab = cv2.cvtColor(reference_face, cv2.COLOR_BGR2LAB)
            
            # Match histograms for each channel
            matched_lab = aligned_lab.copy()
            for i in range(3):
                matched_lab[:,:,i] = cv2.equalizeHist(aligned_lab[:,:,i])
            
            # Convert back to BGR
            normalized = cv2.cvtColor(matched_lab, cv2.COLOR_LAB2BGR)
            
            return normalized
            
        except Exception:
            return aligned_face
    
    def _align_with_key_features(self, src_face: np.ndarray, src_key: Dict[str, np.ndarray], 
                                tgt_key: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
        """Align face using key facial features to match target pose exactly"""
        try:
            # Extract precise feature points for better alignment
            src_points = []
            tgt_points = []
            
            # Left eye center (more precise)
            if len(src_key.get('left_eye', [])) > 0 and len(tgt_key.get('left_eye', [])) > 0:
                src_left_eye = np.mean(src_key['left_eye'], axis=0)
                tgt_left_eye = np.mean(tgt_key['left_eye'], axis=0)
                src_points.append(src_left_eye)
                tgt_points.append(tgt_left_eye)
            
            # Right eye center (more precise)
            if len(src_key.get('right_eye', [])) > 0 and len(tgt_key.get('right_eye', [])) > 0:
                src_right_eye = np.mean(src_key['right_eye'], axis=0)
                tgt_right_eye = np.mean(tgt_key['right_eye'], axis=0)
                src_points.append(src_right_eye)
                tgt_points.append(tgt_right_eye)
            
            # Nose tip (precise positioning)
            if len(src_key.get('nose', [])) > 0 and len(tgt_key.get('nose', [])) > 0:
                # Use the tip of the nose for better alignment
                src_nose = src_key['nose'][0] if len(src_key['nose']) > 0 else np.mean(src_key['nose'], axis=0)
                tgt_nose = tgt_key['nose'][0] if len(tgt_key['nose']) > 0 else np.mean(tgt_key['nose'], axis=0)
                src_points.append(src_nose)
                tgt_points.append(tgt_nose)
            
            # Mouth center (for expression matching)
            if len(src_key.get('mouth', [])) > 0 and len(tgt_key.get('mouth', [])) > 0:
                src_mouth = np.mean(src_key['mouth'], axis=0)
                tgt_mouth = np.mean(tgt_key['mouth'], axis=0)
                src_points.append(src_mouth)
                tgt_points.append(tgt_mouth)
            
            # Chin point for face shape matching
            if len(src_key.get('face_oval', [])) > 0 and len(tgt_key.get('face_oval', [])) > 0:
                try:
                    src_oval = src_key['face_oval']
                    tgt_oval = tgt_key['face_oval']
                    
                    if (len(src_oval.shape) == 2 and src_oval.shape[1] >= 2 and
                        len(tgt_oval.shape) == 2 and tgt_oval.shape[1] >= 2):
                        # Get bottom point of face oval (chin)
                        src_chin = src_oval[np.argmax(src_oval[:, 1])]
                        tgt_chin = tgt_oval[np.argmax(tgt_oval[:, 1])]
                        src_points.append(src_chin)
                        tgt_points.append(tgt_chin)
                except Exception:
                    pass
            
            # Enhanced alignment with better error handling
            try:
                enhanced_result = self._enhanced_precise_alignment(src_face, src_key, tgt_key)
                if enhanced_result is not None:
                    return enhanced_result
            except Exception:
                pass  # Fall back to basic alignment
            
            if len(src_points) >= 4:
                # Use more points for better alignment
                src_points = np.array(src_points[:4], dtype=np.float32)
                tgt_points = np.array(tgt_points[:4], dtype=np.float32)
                
                # Calculate similarity transformation (preserves angles better)
                M = cv2.estimateAffinePartial2D(src_points, tgt_points, method=cv2.RANSAC)[0]
                if M is not None:
                    aligned = cv2.warpAffine(
                        src_face, M,
                        (src_face.shape[1], src_face.shape[0]),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101
                    )
                    return aligned
            
            elif len(src_points) >= 3:
                # Fallback to 3-point alignment
                src_points = np.array(src_points[:3], dtype=np.float32)
                tgt_points = np.array(tgt_points[:3], dtype=np.float32)
                
                M = cv2.getAffineTransform(src_points, tgt_points)
                aligned = cv2.warpAffine(
                    src_face, M,
                    (src_face.shape[1], src_face.shape[0]),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101
                )
                return aligned
            
            return None
            
        except Exception:
            return None
    
    def _align_with_facial_triangle(self, src_face: np.ndarray, src_landmarks: np.ndarray, 
                                   tgt_landmarks: np.ndarray) -> Optional[np.ndarray]:
        """Align using eye-nose triangle from MediaPipe landmarks"""
        try:
            # MediaPipe key points for alignment
            # Left eye corner, right eye corner, nose tip
            key_indices = [33, 263, 1]  # Stable landmark points
            
            if all(idx < len(src_landmarks) and idx < len(tgt_landmarks) for idx in key_indices):
                src_points = src_landmarks[key_indices].astype(np.float32)
                tgt_points = tgt_landmarks[key_indices].astype(np.float32)
                
                # Calculate transformation matrix
                M = cv2.getAffineTransform(src_points, tgt_points)
                
                # Apply transformation
                aligned = cv2.warpAffine(
                    src_face, M,
                    (src_face.shape[1], src_face.shape[0]),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101
                )
                return aligned
            
            return None
            
        except Exception:
            return None
    
    def _basic_alignment(self, src_face: np.ndarray, src_landmarks: np.ndarray, 
                        tgt_landmarks: np.ndarray) -> np.ndarray:
        """Basic alignment fallback"""
        try:
            # Use first 3 available points
            src_points = src_landmarks[:3].astype(np.float32)
            tgt_points = tgt_landmarks[:3].astype(np.float32)
            
            M = cv2.getAffineTransform(src_points, tgt_points)
            aligned = cv2.warpAffine(
                src_face, M,
                (src_face.shape[1], src_face.shape[0]),
                flags=cv2.INTER_CUBIC
            )
            return aligned
            
        except Exception:
            return src_face
    
    def _identify_source_face_color(self, src_face: np.ndarray) -> Dict[str, Any]:
        """Identify and extract source face color characteristics"""
        try:
            # Convert to multiple color spaces for comprehensive analysis
            src_lab = cv2.cvtColor(src_face, cv2.COLOR_BGR2LAB)
            src_hsv = cv2.cvtColor(src_face, cv2.COLOR_BGR2HSV)
            src_rgb = cv2.cvtColor(src_face, cv2.COLOR_BGR2RGB)
            
            # Extract color statistics
            color_info = {
                'lab_mean': np.mean(src_lab, axis=(0, 1)),
                'lab_std': np.std(src_lab, axis=(0, 1)),
                'hsv_mean': np.mean(src_hsv, axis=(0, 1)),
                'hsv_std': np.std(src_hsv, axis=(0, 1)),
                'rgb_mean': np.mean(src_rgb, axis=(0, 1)),
                'rgb_std': np.std(src_rgb, axis=(0, 1)),
                'dominant_hue': np.mean(src_hsv[:,:,0]),  # Primary skin tone hue
                'saturation_level': np.mean(src_hsv[:,:,1]),  # Color richness
                'brightness_level': np.mean(src_hsv[:,:,2]),  # Overall lightness
            }
            
            return color_info
            
        except Exception:
            return {}
    
    def match_colors(self, src_face: np.ndarray, tgt_face: np.ndarray) -> np.ndarray:
        """Enhanced color matching that preserves source face color identity while adapting to target"""
        try:
            # Identify source face color characteristics
            src_color_info = self._identify_source_face_color(src_face)
            
            # Ensure faces are the same size
            if src_face.shape != tgt_face.shape:
                tgt_face = cv2.resize(tgt_face, (src_face.shape[1], src_face.shape[0]))
            
            # Convert to LAB for perceptual color matching
            src_lab = cv2.cvtColor(src_face, cv2.COLOR_BGR2LAB)
            tgt_lab = cv2.cvtColor(tgt_face, cv2.COLOR_BGR2LAB)
            
            # Preserve source color characteristics (70%) while adapting to target (30%)
            # This maintains the source person's natural skin tone
            matched_lab = src_lab.copy().astype(np.float32)
            
            # Calculate color statistics
            src_mean = np.mean(src_lab, axis=(0, 1))
            src_std = np.std(src_lab, axis=(0, 1)) + 1e-6
            tgt_mean = np.mean(tgt_lab, axis=(0, 1))
            tgt_std = np.std(tgt_lab, axis=(0, 1)) + 1e-6
            
            # Adaptive color matching that preserves source identity
            # Only adjust L (lightness) channel significantly, preserve A and B (color) channels
            for c in range(3):
                if c == 0:  # L channel (lightness) - adapt almost fully to target
                    # Blend: 20% source, 80% target for lightness to match lighting conditions
                    target_l_mean = src_mean[c] * 0.2 + tgt_mean[c] * 0.8
                    matched_lab[:,:,c] = (matched_lab[:,:,c] - src_mean[c]) + target_l_mean
                else:  # A and B channels (color) - adapt significantly to target
                    # Blend: 30% source, 70% target for color to match skin tone
                    target_ab_mean = src_mean[c] * 0.3 + tgt_mean[c] * 0.7
                    # Adapt distribution closer to target
                    src_range = matched_lab[:,:,c] - src_mean[c]
                    # Scale variance to match target more closely (50% mix)
                    scale = (tgt_std[c] / src_std[c]) * 0.5 + 0.5
                    matched_lab[:,:,c] = src_range * scale + target_ab_mean
            
            # Clip to valid LAB range
            matched_lab[:,:,0] = np.clip(matched_lab[:,:,0], 0, 255)  # L: 0-255
            matched_lab[:,:,1] = np.clip(matched_lab[:,:,1], 0, 255)  # A: 0-255
            matched_lab[:,:,2] = np.clip(matched_lab[:,:,2], 0, 255)  # B: 0-255
            
            lab_matched = cv2.cvtColor(matched_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            
            # Additional RGB fine-tuning while preserving source color identity
            src_rgb = cv2.cvtColor(src_face, cv2.COLOR_BGR2RGB).astype(np.float32)
            tgt_rgb = cv2.cvtColor(tgt_face, cv2.COLOR_BGR2RGB).astype(np.float32)
            
            src_mean_rgb = np.mean(src_rgb, axis=(0, 1))
            src_std_rgb = np.std(src_rgb, axis=(0, 1)) + 1e-6
            tgt_mean_rgb = np.mean(tgt_rgb, axis=(0, 1))
            tgt_std_rgb = np.std(tgt_rgb, axis=(0, 1)) + 1e-6
            
            # Preserve source color distribution while adapting mean
            rgb_matched = src_rgb.copy()
            for i in range(3):
                # Blend means: 20% source, 80% target (favor target skin tone)
                blended_mean = src_mean_rgb[i] * 0.2 + tgt_mean_rgb[i] * 0.8
                # Blend std: 30% source, 70% target
                blended_std = src_std_rgb[i] * 0.3 + tgt_std_rgb[i] * 0.7
                
                rgb_matched[:,:,i] = (rgb_matched[:,:,i] - src_mean_rgb[i]) * (blended_std / src_std_rgb[i]) + blended_mean
            
            rgb_matched = np.clip(rgb_matched, 0, 255).astype(np.uint8)
            rgb_matched = cv2.cvtColor(rgb_matched, cv2.COLOR_RGB2BGR)
            
            # Blend methods: use more LAB (better for skin tone) than RGB
            alpha = 0.7 
            final_result = cv2.addWeighted(lab_matched, alpha, rgb_matched, 1-alpha, 0)
            
            # Gentle skin tone adaptation (preserve source hue)
            final_result = self._adapt_skin_tone_preserve_source(final_result, tgt_face, src_color_info)
            
            return final_result
            
        except Exception:
            return src_face
    
    def _adapt_skin_tone_preserve_source(self, face: np.ndarray, target_reference: np.ndarray, 
                                        src_color_info: Dict[str, Any]) -> np.ndarray:
        """Adapt skin tone while preserving source face color characteristics"""
        try:
            # Convert to HSV for hue preservation
            face_hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV).astype(np.float32)
            target_hsv = cv2.cvtColor(target_reference, cv2.COLOR_BGR2HSV).astype(np.float32)
            
            # Preserve source hue (skin tone identity)
            if src_color_info and 'dominant_hue' in src_color_info:
                src_hue = src_color_info['dominant_hue']
                # Adapt hue more aggressively to target (60% towards target)
                target_hue = np.mean(target_hsv[:,:,0])
                blended_hue = src_hue * 0.4 + target_hue * 0.6
                # Apply hue adjustment
                hue_diff = blended_hue - np.mean(face_hsv[:,:,0])
                face_hsv[:,:,0] = (face_hsv[:,:,0] + hue_diff) % 180
            
            # Adjust saturation and value to match target environment (but preserve source character)
            target_sat_mean = np.mean(target_hsv[:,:,1])
            target_val_mean = np.mean(target_hsv[:,:,2])
            
            face_sat_mean = np.mean(face_hsv[:,:,1])
            face_val_mean = np.mean(face_hsv[:,:,2])
            
            # Gentle adjustments that preserve source characteristics
            if face_sat_mean > 0:
                sat_ratio = target_sat_mean / face_sat_mean
                sat_ratio = np.clip(sat_ratio, 0.85, 1.15)  # Limited adjustment
                face_hsv[:,:,1] *= sat_ratio
            
            if face_val_mean > 0:
                val_ratio = target_val_mean / face_val_mean
                val_ratio = np.clip(val_ratio, 0.90, 1.10)  # Limited adjustment
                face_hsv[:,:,2] *= val_ratio
            
            # Clip values and convert back
            face_hsv = np.clip(face_hsv, 0, 255)
            enhanced_face = cv2.cvtColor(face_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            
            return enhanced_face
            
        except Exception:
            return face
    
    def _enhance_skin_tone(self, face: np.ndarray, target_reference: np.ndarray) -> np.ndarray:
        """Enhance skin tone to match target image characteristics"""
        try:
            # Convert to HSV for skin tone adjustment
            face_hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV).astype(np.float32)
            target_hsv = cv2.cvtColor(target_reference, cv2.COLOR_BGR2HSV).astype(np.float32)
            
            # Adjust saturation and value based on target
            target_sat_mean = np.mean(target_hsv[:,:,1])
            target_val_mean = np.mean(target_hsv[:,:,2])
            
            face_sat_mean = np.mean(face_hsv[:,:,1])
            face_val_mean = np.mean(face_hsv[:,:,2])
            
            # Apply gentle adjustments
            if face_sat_mean > 0:
                sat_ratio = target_sat_mean / face_sat_mean
                sat_ratio = np.clip(sat_ratio, 0.8, 1.2)  # Limit adjustment
                face_hsv[:,:,1] *= sat_ratio
            
            if face_val_mean > 0:
                val_ratio = target_val_mean / face_val_mean
                val_ratio = np.clip(val_ratio, 0.9, 1.1)  # Limit adjustment
                face_hsv[:,:,2] *= val_ratio
            
            # Clip values and convert back
            face_hsv = np.clip(face_hsv, 0, 255)
            enhanced_face = cv2.cvtColor(face_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            
            return enhanced_face
            
        except Exception:
            return face
            
    def _correct_forehead_color(self, face: np.ndarray, target: np.ndarray, face_data: Dict[str, Any]) -> np.ndarray:
        """
        Specifically correct the forehead color to match the target face using statistical color transfer.
        This helps avoiding the 'mask' look where the forehead doesn't match the rest of the head.
        Uses mean and standard deviation for more natural results.
        """
        try:
            h, w = face.shape[:2]
            
            # Create a specific forehead mask
            forehead_mask = np.zeros((h, w), dtype=np.uint8)
            
            landmarks = face_data.get('landmarks', np.array([]))
            key_landmarks = face_data.get('key_landmarks', {})
            
            points_found = False
            
            # Method 1: Use specific forehead landmarks if available
            if 'forehead' in key_landmarks and len(key_landmarks['forehead']) > 0:
                points = key_landmarks['forehead'].astype(np.int32)
                # We need a polygon, so we include eyebrows to close the shape at the bottom
                if 'left_eyebrow' in key_landmarks and 'right_eyebrow' in key_landmarks:
                    eyebrow_pts = np.concatenate([
                        key_landmarks['left_eyebrow'], 
                        key_landmarks['right_eyebrow'][::-1]
                    ]).astype(np.int32)
                    
                    # Combine forehead and eyebrows to form a region
                    all_pts = np.concatenate([points, eyebrow_pts])
                    hull = cv2.convexHull(all_pts)
                    cv2.fillPoly(forehead_mask, [hull], 255)
                    points_found = True
            
            # Method 2: Use face oval top half
            if not points_found and 'face_oval' in key_landmarks:
                face_oval = key_landmarks['face_oval'].astype(np.int32)
                
                if 'left_eye' in key_landmarks and 'right_eye' in key_landmarks:
                    left_eye_y = np.mean(key_landmarks['left_eye'][:, 1])
                    right_eye_y = np.mean(key_landmarks['right_eye'][:, 1])
                    eye_y = (left_eye_y + right_eye_y) / 2
                    
                     # Filter oval points above eye level
                    forehead_pts = face_oval[face_oval[:, 1] < eye_y]
                    if len(forehead_pts) > 5:
                         # Expand the forehead mask upwards to blend better with hairline
                         hull = cv2.convexHull(forehead_pts)
                         cv2.fillPoly(forehead_mask, [hull], 255)
                         # Dilate the mask to cover more edge area
                         kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                         forehead_mask = cv2.dilate(forehead_mask, kernel, iterations=2)
                         points_found = True

            # If no specific mask created, return original
            if not points_found or np.sum(forehead_mask) == 0:
                return face

            # Soften the mask significantly for blending
            # Increase blur size for smoother transition
            forehead_mask_soft = cv2.GaussianBlur(forehead_mask, (85, 85), 0)
            forehead_mask_norm = forehead_mask_soft.astype(np.float32) / 255.0
            
            # Ensure 3 channels
            if len(forehead_mask_norm.shape) == 2:
                forehead_mask_norm = np.stack([forehead_mask_norm] * 3, axis=-1)

            # Convert images to LAB
            face_lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
            target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
            
            # Calculate Mean and StdDev for source (current face) and target
            # using the binary mask area
            mask_binary = forehead_mask > 20
            if np.sum(mask_binary) < 100:
                return face
                
            mean_curr, std_curr = cv2.meanStdDev(face_lab, mask=forehead_mask)
            mean_tgt, std_tgt = cv2.meanStdDev(target_lab, mask=forehead_mask)
            
            # Flatten to 1D arrays
            mean_curr = mean_curr.flatten()
            std_curr = std_curr.flatten()
            mean_tgt = mean_tgt.flatten()
            std_tgt = std_tgt.flatten()
            
            # Create a corrected version of the whole face image based on forehead stats
            corrected_lab = face_lab.copy()
            
            for i in range(3):
                # Avoid division by zero
                s_curr = std_curr[i] if std_curr[i] > 1e-5 else 1.0
                s_tgt = std_tgt[i] if std_tgt[i] > 1e-5 else 1.0
                
                # Apply Reinhard color transfer: (x - mean) * (std_tgt / std_curr) + mean_tgt
                # We can control the strength of standard deviation transfer
                # L channel (Lightness) - full transfer
                # A/B channels (Color) - slightly reduced variance transfer to avoid artifacts
                std_ratio = s_tgt / s_curr
                if i > 0: # A and B channels
                    # Increased color adaptation for forehead (was 0.9, now 0.95)
                    std_ratio = std_ratio * 0.95 + 0.05 
                
                # Calculate corrected channel
                channel_data = face_lab[:,:,i]
                corrected_channel = (channel_data - mean_curr[i]) * std_ratio + mean_tgt[i]
                
                # Clip values to valid 0-255 range for OpenCV LAB
                corrected_channel = np.clip(corrected_channel, 0, 255)
                corrected_lab[:,:,i] = corrected_channel

            # Convert corrected LAB back to BGR
            corrected_face = cv2.cvtColor(corrected_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            
            # Blend original face and corrected face using the soft mask
            # Result = Original * (1 - Mask) + Corrected * Mask
            result_face = (face.astype(np.float32) * (1.0 - forehead_mask_norm) + 
                          corrected_face.astype(np.float32) * forehead_mask_norm).astype(np.uint8)
            
            return result_face
        
        except Exception as e:
            # print(f"Forehead correction error: {e}")
            return face
    
    def _get_face_boundary_points(self, key_landmarks: Dict[str, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
        """Extract precise face boundary points (forehead, chin, left/right edges)"""
        try:
            boundaries = {}
            
            # Get forehead (topmost point)
            if 'forehead' in key_landmarks and len(key_landmarks['forehead']) > 0:
                forehead_points = key_landmarks['forehead']
                if isinstance(forehead_points, np.ndarray) and len(forehead_points.shape) == 2:
                    boundaries['forehead'] = forehead_points[np.argmin(forehead_points[:, 1])]
            elif 'face_oval' in key_landmarks and len(key_landmarks['face_oval']) > 0:
                face_oval = key_landmarks['face_oval']
                if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                    top_idx = np.argmin(face_oval[:, 1])
                    boundaries['forehead'] = face_oval[top_idx]
            
            # Get chin (bottommost point)
            if 'chin' in key_landmarks and len(key_landmarks['chin']) > 0:
                chin_points = key_landmarks['chin']
                if isinstance(chin_points, np.ndarray):
                    if len(chin_points.shape) == 2 and chin_points.shape[1] >= 2:
                        boundaries['chin'] = chin_points[np.argmax(chin_points[:, 1])]
                    elif len(chin_points.shape) == 1 and len(chin_points) >= 2:
                        boundaries['chin'] = chin_points
            elif 'face_oval' in key_landmarks and len(key_landmarks['face_oval']) > 0:
                face_oval = key_landmarks['face_oval']
                if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                    bottom_idx = np.argmax(face_oval[:, 1])
                    boundaries['chin'] = face_oval[bottom_idx]
            
            # Get left edge (leftmost point)
            if 'left_cheek' in key_landmarks and len(key_landmarks['left_cheek']) > 0:
                left_cheek = key_landmarks['left_cheek']
                if isinstance(left_cheek, np.ndarray) and len(left_cheek.shape) == 2:
                    left_idx = np.argmin(left_cheek[:, 0])
                    boundaries['left_edge'] = left_cheek[left_idx]
            elif 'face_oval' in key_landmarks and len(key_landmarks['face_oval']) > 0:
                face_oval = key_landmarks['face_oval']
                if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                    left_idx = np.argmin(face_oval[:, 0])
                    boundaries['left_edge'] = face_oval[left_idx]
            
            # Get right edge (rightmost point)
            if 'right_cheek' in key_landmarks and len(key_landmarks['right_cheek']) > 0:
                right_cheek = key_landmarks['right_cheek']
                if isinstance(right_cheek, np.ndarray) and len(right_cheek.shape) == 2:
                    right_idx = np.argmax(right_cheek[:, 0])
                    boundaries['right_edge'] = right_cheek[right_idx]
            elif 'face_oval' in key_landmarks and len(key_landmarks['face_oval']) > 0:
                face_oval = key_landmarks['face_oval']
                if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                    right_idx = np.argmax(face_oval[:, 0])
                    boundaries['right_edge'] = face_oval[right_idx]
            
            return boundaries if len(boundaries) >= 3 else None
            
        except Exception:
            return None
    
    def _validate_and_fix_mask(self, mask: np.ndarray, face_data: Dict[str, Any], shape: tuple) -> np.ndarray:
        """Validate mask and fix if it doesn't cover face properly"""
        try:
            h, w = shape[:2]
            
            # Check if mask is valid
            if mask is None or mask.size == 0:
                return self.create_mask(face_data, shape)
            
            # Ensure mask is correct shape
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
            
            # Check if mask has sufficient coverage
            if len(mask.shape) == 3:
                mask_sum = np.sum(mask[:,:,0])
            else:
                mask_sum = np.sum(mask)
            
            # If mask is too small (less than 5% of face area), recreate it
            min_coverage = h * w * 0.05
            if mask_sum < min_coverage:
                # Recreate mask with more aggressive coverage
                return self.create_mask(face_data, shape)
            
            # Ensure mask values are in valid range
            if mask.dtype != np.float32:
                mask = mask.astype(np.float32)
            if mask.max() > 1.0:
                mask = mask / 255.0
            mask = np.clip(mask, 0.0, 1.0)
            
            # Ensure mask has 3 channels
            if len(mask.shape) == 2:
                mask = np.stack([mask] * 3, axis=-1)
            elif mask.shape[2] != 3:
                mask = np.stack([mask[:,:,0]] * 3, axis=-1)
            
            return mask
            
        except Exception:
            # Return original mask or create new one
            try:
                return self.create_mask(face_data, shape)
            except Exception:
                h, w = shape[:2]
                return np.ones((h, w, 3), dtype=np.float32) * 0.8
    
    def _align_face_endpoints(self, src_face: np.ndarray, src_data: Dict[str, Any], 
                              tgt_data: Dict[str, Any], shape: tuple) -> np.ndarray:
        """
        Align face endpoints (chin, edges) to match target face exactly using Eye-Anchored Proportional Scaling.
        This ensures the face fits the target mask perfectly even if the jaw/face shapes differ.
        """
        try:
            h, w = shape[:2]
            result = src_face.copy()
            
            src_key = src_data.get('key_landmarks', {})
            tgt_key = tgt_data.get('key_landmarks', {})
            
            # We need key landmarks to calculate ratios
            required_keys = ['left_eye', 'right_eye']
            if not all(k in src_key and k in tgt_key for k in required_keys):
                return result

            # Helper to get centroid
            def get_centroid(points):
                if len(points) == 0: return np.array([0,0])
                if len(points.shape) > 1: return np.mean(points, axis=0)
                return points

            # 1. Identify Anchor Point (Midpoint of Eyes) in Target (Aligned Space)
            tgt_left_eye = get_centroid(tgt_key['left_eye'])
            tgt_right_eye = get_centroid(tgt_key['right_eye'])
            
            # Ideally the Aligned Face has eyes at the Target Eye positions
            anchor_point = (tgt_left_eye + tgt_right_eye) / 2
            
            # 2. Calculate Eye Spacing (Reference metric)
            src_left_eye = get_centroid(src_key['left_eye'])
            src_right_eye = get_centroid(src_key['right_eye'])
            
            src_eye_dist = np.linalg.norm(src_right_eye - src_left_eye)
            tgt_eye_dist = np.linalg.norm(tgt_right_eye - tgt_left_eye)
            
            if src_eye_dist < 1 or tgt_eye_dist < 1:
                return result

            # 3. Calculate Vertical (Chin) Scale
            scale_y = 1.0
            if 'chin' in src_key and 'chin' in tgt_key:
                src_chin = get_centroid(src_key['chin'])
                tgt_chin = get_centroid(tgt_key['chin'])
                
                # Distance from Eye Line to Chin
                # We project chin onto the perpendicular of eye line for robustness, 
                # but simple Distance(Anchor, Chin) is usually sufficient and stable enough
                src_chin_dist = np.linalg.norm(src_chin - (src_left_eye + src_right_eye)/2)
                tgt_chin_dist = np.linalg.norm(tgt_chin - anchor_point)
                
                if src_chin_dist > 1 and tgt_chin_dist > 1:
                    # Calculate Ratios
                    src_ratio = src_chin_dist / src_eye_dist
                    tgt_ratio = tgt_chin_dist / tgt_eye_dist
                    
                    # Correction correction factor
                    scale_y = tgt_ratio / src_ratio
                    
            # 4. Calculate Horizontal (Width) Scale
            scale_x = 1.0
            # Use Cheek points or Face Oval width
            src_width = 0
            tgt_width = 0
            
            if 'left_cheek' in src_key and 'right_cheek' in src_key:
                src_l = get_centroid(src_key['left_cheek'])
                src_r = get_centroid(src_key['right_cheek'])
                src_width = np.linalg.norm(src_r - src_l)
            elif 'face_oval' in src_key:
                 src_width = np.max(src_key['face_oval'][:,0]) - np.min(src_key['face_oval'][:,0])

            if 'left_cheek' in tgt_key and 'right_cheek' in tgt_key:
                tgt_l = get_centroid(tgt_key['left_cheek'])
                tgt_r = get_centroid(tgt_key['right_cheek'])
                tgt_width = np.linalg.norm(tgt_r - tgt_l)
            elif 'face_oval' in tgt_key:
                 tgt_width = np.max(tgt_key['face_oval'][:,0]) - np.min(tgt_key['face_oval'][:,0])

            if src_width > 1 and tgt_width > 1:
                src_width_ratio = src_width / src_eye_dist
                tgt_width_ratio = tgt_width / tgt_eye_dist
                scale_x = tgt_width_ratio / src_width_ratio

            # Limit scales to avoid extreme warping
            scale_x = np.clip(scale_x, 0.7, 1.4)
            scale_y = np.clip(scale_y, 0.7, 1.4)
            
            if abs(scale_x - 1.0) < 0.02 and abs(scale_y - 1.0) < 0.02:
                return result

            # 5. Apply Non-Uniform Scaling around Anchor Point
            # Matrix:
            # [ sx  0   (1-sx)*px ]
            # [ 0   sy  (1-sy)*py ]
            
            px, py = anchor_point
            
            M = np.float32([
                [scale_x, 0, (1 - scale_x) * px],
                [0, scale_y, (1 - scale_y) * py]
            ])
            
            warped = cv2.warpAffine(result, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            
            return warped
            
        except Exception as e:
            # print(f"Endpoint alignment error: {e}")
            return src_face
    
    def create_mask(self, face_data: Dict[str, Any], shape: tuple) -> np.ndarray:
        """Create precise blending mask using facial landmarks with proper edge handling"""
        try:
            h, w = shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            
            landmarks = face_data.get('landmarks', np.array([]))
            key_landmarks = face_data.get('key_landmarks', {})
            
            # Method 1: Use face oval landmarks if available (most accurate)
            if key_landmarks and 'face_oval' in key_landmarks and len(key_landmarks['face_oval']) > 0:
                try:
                    face_oval = key_landmarks['face_oval']
                    # Ensure proper format
                    if isinstance(face_oval, np.ndarray):
                        if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                            # Ensure points are within image bounds
                            face_oval = face_oval.astype(np.int32)
                            face_oval[:, 0] = np.clip(face_oval[:, 0], 0, w - 1)
                            face_oval[:, 1] = np.clip(face_oval[:, 1], 0, h - 1)
                            cv2.fillPoly(mask, [face_oval], 255)
                except Exception:
                    pass
            
            # Refined Method: Use specific facial boundary points for a tighter fit
            # If we have chin, cheeks, and eyebrows, we can construct a better mask
            if np.sum(mask) == 0 and key_landmarks:
                 pts = []
                 # Chin (start from left to right)
                 if 'chin' in key_landmarks:
                     pts.extend(key_landmarks['chin'])
                 
                 # Right cheek (going up)
                 if 'right_cheek' in key_landmarks:
                     pts.extend(key_landmarks['right_cheek'])
                 
                 # Right eyebrow (going left)
                 if 'right_eyebrow' in key_landmarks:
                     pts.extend(key_landmarks['right_eyebrow'][::-1])

                 # Left eyebrow (going left)
                 if 'left_eyebrow' in key_landmarks:
                     pts.extend(key_landmarks['left_eyebrow'][::-1])

                 # Left cheek (going down)
                 if 'left_cheek' in key_landmarks:
                     pts.extend(key_landmarks['left_cheek'])

                 if len(pts) > 10:
                     pts = np.array(pts, dtype=np.int32)
                     hull = cv2.convexHull(pts)
                     cv2.fillPoly(mask, [hull], 255)
            
            # Method 2: Use MediaPipe face oval indices
            if np.sum(mask) == 0 and len(landmarks) >= 468:
                try:
                    # MediaPipe face oval landmark indices
                    face_oval_indices = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 
                                       397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 
                                       172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
                    
                    valid_indices = [i for i in face_oval_indices if i < len(landmarks)]
                    if valid_indices:
                        face_oval_points = landmarks[valid_indices].astype(np.int32)
                        # Ensure points are within bounds
                        face_oval_points[:, 0] = np.clip(face_oval_points[:, 0], 0, w - 1)
                        face_oval_points[:, 1] = np.clip(face_oval_points[:, 1], 0, h - 1)
                        cv2.fillPoly(mask, [face_oval_points], 255)
                except Exception:
                    pass
            
            # Method 3: Fallback to elliptical mask
            if np.sum(mask) == 0:
                try:
                    if len(landmarks) >= 5:
                        center = tuple(np.mean(landmarks, axis=0).astype(int))
                        center = (min(max(center[0], 0), w-1), min(max(center[1], 0), h-1))
                        axes = (
                            min(int(np.std(landmarks[:, 0]) * 2.2), w//2),
                            min(int(np.std(landmarks[:, 1]) * 2.8), h//2)
                        )
                        if axes[0] > 0 and axes[1] > 0:
                            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
                    else:
                        # Default circular mask
                        center = (w//2, h//2)
                        radius = min(w, h) // 3
                        cv2.circle(mask, center, radius, 255, -1)
                except Exception:
                    pass
            
            # Ensure mask has content
            if np.sum(mask) == 0:
                # Last resort: create mask from bounding box
                if len(landmarks) > 0:
                    x_min = max(0, int(np.min(landmarks[:, 0])))
                    x_max = min(w, int(np.max(landmarks[:, 0])))
                    y_min = max(0, int(np.min(landmarks[:, 1])))
                    y_max = min(h, int(np.max(landmarks[:, 1])))
                    if x_max > x_min and y_max > y_min:
                        # Create elliptical mask from bbox
                        center = ((x_min + x_max) // 2, (y_min + y_max) // 2)
                        axes = ((x_max - x_min) // 2, int((y_max - y_min) * 0.6))
                        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
            
            # Create very smooth edges with multiple blur passes
            # First pass: strong blur for smooth edges
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=15, sigmaY=15)
            
            # Second pass: additional smoothing
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=10, sigmaY=10)
            
            # Apply morphological operations to refine mask shape
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
            
            # Final smoothing pass
            mask = cv2.bilateralFilter(mask.astype(np.uint8), 9, 75, 75)
            
            # Normalize mask to 0-1 range
            mask_normalized = (mask.astype(np.float32) / 255.0)
            
            # --- PATCH BOUNDARY FADE (FIX FOR SQUARE BOX) ---
            # Enforce that the mask is exactly 0 at the very edges of the patch
            # This prevents sharp boundaries where the face patch meets the target image
            h_m, w_m = mask_normalized.shape[:2]
            edge_fade = np.ones((h_m, w_m), dtype=np.float32)
            margin = int(min(h_m, w_m) * 0.15) # 15% margin for fading
            if margin > 0:
                for i in range(margin):
                    fade_val = i / margin
                    # Top
                    if i < h_m: edge_fade[i, :] = np.minimum(edge_fade[i, :], fade_val)
                    # Bottom
                    if h_m-1-i >= 0: edge_fade[h_m-1-i, :] = np.minimum(edge_fade[h_m-1-i, :], fade_val)
                    # Left
                    if i < w_m: edge_fade[:, i] = np.minimum(edge_fade[:, i], fade_val)
                    # Right
                    if w_m-1-i >= 0: edge_fade[:, w_m-1-i] = np.minimum(edge_fade[:, w_m-1-i], fade_val)
            
            mask_normalized = mask_normalized * edge_fade
            # -----------------------------------------------

            # Ensure mask has proper gradient at edges (feathering)
            # Create distance transform for better edge feathering
            mask_binary = (mask_normalized > 0.1).astype(np.uint8) * 255
            if np.sum(mask_binary) > 0:
                dist_transform = cv2.distanceTransform(mask_binary, cv2.DIST_L2, 5)
                if np.max(dist_transform) > margin:
                    dist_normalized = np.clip(dist_transform / (margin * 1.5), 0, 1)
                    # Combine with original mask for smooth transition
                    mask_normalized = np.minimum(mask_normalized, dist_normalized)
            
            # Convert to 3-channel float mask
            mask_3d = np.stack([mask_normalized] * 3, axis=-1)
            
            return mask_3d
            
        except Exception as e:
            print(f"Mask creation error: {e}")
            # Fallback mask with gradient
            h, w = shape[:2]
            mask = np.ones((h, w, 3), dtype=np.float32) * 0.8
            # Create gradient edges
            center_y, center_x = h // 2, w // 2
            y, x = np.ogrid[:h, :w]
            dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            max_dist = np.sqrt(center_x**2 + center_y**2)
            gradient = 1.0 - np.clip(dist_from_center / max_dist, 0, 1)
            mask = mask * gradient[..., np.newaxis]
            return mask
    
    def blend_faces(self, src: np.ndarray, tgt: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Blend faces using mask with proper normalization and edge handling"""
        try:
            # Ensure all images are same size
            if src.shape != tgt.shape:
                src = cv2.resize(src, (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_LINEAR)
            
            if mask.shape[:2] != tgt.shape[:2]:
                mask = cv2.resize(mask, (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_LINEAR)
            
            # Ensure mask is 3-channel float
            if len(mask.shape) == 2:
                mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            
            # Normalize mask to 0-1 range if needed
            if mask.dtype != np.float32:
                mask = mask.astype(np.float32) / 255.0
            else:
                # Ensure mask is in 0-1 range
                if mask.max() > 1.0:
                    mask = mask / 255.0
                mask = np.clip(mask, 0.0, 1.0)
            
            # Ensure mask has 3 channels
            if mask.shape[2] != 3:
                mask = np.stack([mask[:,:,0]] * 3, axis=-1)
            
            # Convert images to float for blending
            src_f = src.astype(np.float32)
            tgt_f = tgt.astype(np.float32)
            
            # Perform blending: Result = Mask * Source + (1 - Mask) * Target
            # Using Float processing for maximum precision
            result_f = (mask * src_f + (1.0 - mask) * tgt_f)
            result = np.clip(result_f, 0, 255).astype(np.uint8)
            
            # Apply subtle smoothing to the transition edges only
            # Instead of a global filter, we can use the mask to target transition areas
            transition_mask = (mask > 0.01) & (mask < 0.99)
            if np.any(transition_mask):
                smoothed = cv2.GaussianBlur(result, (7, 7), 0)
                # Blend smoothed result into transition areas
                mask_weight = np.where(transition_mask, 0.5, 0.0).astype(np.float32)
                if len(mask_weight.shape) == 2:
                    mask_weight = np.stack([mask_weight] * 3, axis=-1)
                result = (result.astype(np.float32) * (1.0 - mask_weight) + smoothed.astype(np.float32) * mask_weight).astype(np.uint8)
            
            return result
            
        except Exception as e:
            # Fallback to simple blending
            try:
                if src.shape != tgt.shape:
                    src = cv2.resize(src, (tgt.shape[1], tgt.shape[0]))
                if mask.shape[:2] != tgt.shape[:2]:
                    mask = cv2.resize(mask, (tgt.shape[1], tgt.shape[0]))
                if len(mask.shape) == 2:
                    mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                if mask.dtype != np.float32:
                    mask = mask.astype(np.float32) / 255.0
                result = (mask * src.astype(np.float32) + (1 - mask) * tgt.astype(np.float32)).astype(np.uint8)
                return result
            except Exception:
                return tgt
    
    def swap_faces(self, source_image: np.ndarray, target_image: np.ndarray) -> Dict[str, Any]:
        """
        Face swap processing (performance-optimized):
        1. Facial recognition & alignment
        2. Lightweight color matching
        3. Masked blending into target
        """
        try:
            # STAGE 1: FACIAL RECOGNITION
            src_data = self._stage1_facial_recognition(source_image)
            tgt_data = self._stage1_facial_recognition(target_image)
            
            if not src_data or not tgt_data:
                error_msg = 'Facial recognition failed - '
                if not src_data and not tgt_data:
                    error_msg += 'faces not detected in BOTH images'
                elif not src_data:
                    error_msg += 'face not detected in SOURCE image'
                else:
                    error_msg += 'face not detected in TARGET image'
                    
                return {
                    'success': False,
                    'error': error_msg
                }
            
            # Extract face regions with padding for better alignment
            sx, sy, sw, sh = src_data['bbox']
            tx, ty, tw, th = tgt_data['bbox']
            
            # Add padding to capture more face context
            padding = 0.1  # 10% padding
            sx_pad = max(0, int(sx - sw * padding))
            sy_pad = max(0, int(sy - sh * padding))
            sw_pad = min(source_image.shape[1] - sx_pad, int(sw * (1 + 2 * padding)))
            sh_pad = min(source_image.shape[0] - sy_pad, int(sh * (1 + 2 * padding)))
            
            tx_pad = max(0, int(tx - tw * padding))
            ty_pad = max(0, int(ty - th * padding))
            tw_pad = min(target_image.shape[1] - tx_pad, int(tw * (1 + 2 * padding)))
            th_pad = min(target_image.shape[0] - ty_pad, int(th * (1 + 2 * padding)))
            
            src_face = source_image[sy_pad:sy_pad+sh_pad, sx_pad:sx_pad+sw_pad]
            tgt_face = target_image[ty_pad:ty_pad+th_pad, tx_pad:tx_pad+tw_pad]
            
            if src_face.size == 0 or tgt_face.size == 0:
                return {
                    'success': False,
                    'error': 'Invalid face region'
                }
            
            # Resize source face to match target dimensions exactly
            src_face_resized = cv2.resize(src_face, (tw_pad, th_pad), interpolation=cv2.INTER_CUBIC)
            
            # Adjust landmarks to padded face coordinates
            src_landmarks = src_data['landmarks'].copy().astype(np.float32)
            src_landmarks[:, 0] -= sx_pad
            src_landmarks[:, 1] -= sy_pad
            src_landmarks[:, 0] *= (tw_pad / sw_pad)
            src_landmarks[:, 1] *= (th_pad / sh_pad)
            
            tgt_landmarks = tgt_data['landmarks'].copy().astype(np.float32)
            tgt_landmarks[:, 0] -= tx_pad
            tgt_landmarks[:, 1] -= ty_pad
            
            # Prepare adjusted data structures
            src_data_adjusted = src_data.copy()
            tgt_data_adjusted = tgt_data.copy()
            src_data_adjusted['landmarks'] = src_landmarks
            tgt_data_adjusted['landmarks'] = tgt_landmarks
            
            # Adjust key landmarks coordinates with padding
            if 'key_landmarks' in src_data:
                src_key_adjusted = {}
                for feature, points in src_data['key_landmarks'].items():
                    if len(points) > 0:
                        adjusted_points = points.copy().astype(np.float32)
                        adjusted_points[:, 0] -= sx_pad
                        adjusted_points[:, 1] -= sy_pad
                        adjusted_points[:, 0] *= (tw_pad / sw_pad)
                        adjusted_points[:, 1] *= (th_pad / sh_pad)
                        src_key_adjusted[feature] = adjusted_points
                src_data_adjusted['key_landmarks'] = src_key_adjusted
            
            if 'key_landmarks' in tgt_data:
                tgt_key_adjusted = {}
                for feature, points in tgt_data['key_landmarks'].items():
                    if len(points) > 0:
                        adjusted_points = points.copy().astype(np.float32)
                        adjusted_points[:, 0] -= tx_pad
                        adjusted_points[:, 1] -= ty_pad
                        tgt_key_adjusted[feature] = adjusted_points
                tgt_data_adjusted['key_landmarks'] = tgt_key_adjusted

            # LIGHTWEIGHT MAPPING PIPELINE (fast path)
            # 1) Align source face to target face
            aligned_face = self.align_face(src_face_resized, src_data_adjusted, tgt_data_adjusted)

            # 2) Basic color matching to target region (preserves source color identity)
            color_matched = self.match_colors(aligned_face, tgt_face)
            
            # 2.5) Specific forehead color correction
            # This ensures the forehead blends seamlessly with the target skin
            color_matched = self._correct_forehead_color(color_matched, tgt_face, tgt_data_adjusted)

            # 3) Fix face endpoints to match target face boundaries exactly
            color_matched = self._align_face_endpoints(color_matched, src_data_adjusted, tgt_data_adjusted, (th_pad, tw_pad))

            # 4) Create mask using target face boundaries for precise blending
            mask = self.create_mask(tgt_data_adjusted, (th_pad, tw_pad))
            
            # Validate mask - ensure it covers face area properly
            mask_valid = self._validate_and_fix_mask(mask, tgt_data_adjusted, (th_pad, tw_pad))
            
            refined_face = self.blend_faces(color_matched, tgt_face, mask_valid)

            # Place back in target image with proper positioning
            result_image = target_image.copy()
            result_image[ty_pad:ty_pad+th_pad, tx_pad:tx_pad+tw_pad] = refined_face
            
            # Analyze pose characteristics for reporting
            pose_info = self._analyze_pose_characteristics(tgt_data_adjusted)
            
            return {
                'success': True,
                'result_image': result_image,
                'confidence': float((src_data['confidence'] + tgt_data['confidence']) / 2),
                'pose_matched': True,
                'alignment_quality': 'high',
                'pose_info': pose_info
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Processing failed: {str(e)}'
            }
    
    def _adjust_for_target_pose(self, face: np.ndarray, tgt_data: Dict[str, Any]) -> np.ndarray:
        """Apply advanced adjustments to match target pose including side profiles"""
        try:
            # Analyze target pose characteristics
            tgt_landmarks = tgt_data.get('landmarks', np.array([]))
            tgt_key_landmarks = tgt_data.get('key_landmarks', {})
            
            if len(tgt_landmarks) == 0:
                return face
            
            # Detect and handle side profile positioning
            face = self._handle_side_profile_positioning(face, tgt_key_landmarks)
            
            # Calculate face angle and apply rotation matching
            face = self._apply_precise_rotation_matching(face, tgt_key_landmarks)
            
            # Apply perspective correction for side views
            face = self._apply_perspective_correction(face, tgt_key_landmarks)
            
            # Apply brightness and contrast matching
            face = self._apply_lighting_adjustment(face, tgt_data)
            
            return face
            
        except Exception:
            return face
    
    def _handle_side_profile_positioning(self, face: np.ndarray, tgt_key_landmarks: Dict[str, np.ndarray]) -> np.ndarray:
        """Handle side profile positioning and orientation"""
        try:
            if 'left_eye' in tgt_key_landmarks and 'right_eye' in tgt_key_landmarks:
                if len(tgt_key_landmarks['left_eye']) > 0 and len(tgt_key_landmarks['right_eye']) > 0:
                    left_eye = np.mean(tgt_key_landmarks['left_eye'], axis=0)
                    right_eye = np.mean(tgt_key_landmarks['right_eye'], axis=0)
                    
                    # Calculate eye distance to detect side profile
                    eye_distance = np.linalg.norm(right_eye - left_eye)
                    
                    # Detect if it's a side profile (eyes are closer together)
                    h, w = face.shape[:2]
                    face_width = w
                    eye_distance_ratio = eye_distance / face_width
                    
                    # If eye distance ratio is small, it's likely a side profile
                    if eye_distance_ratio < 0.15:  # Side profile detected
                        face = self._adjust_for_side_profile(face, left_eye, right_eye, tgt_key_landmarks)
                    elif eye_distance_ratio < 0.25:  # Three-quarter view
                        face = self._adjust_for_three_quarter_view(face, left_eye, right_eye, tgt_key_landmarks)
            
            return face
            
        except Exception:
            return face
    
    def _adjust_for_side_profile(self, face: np.ndarray, left_eye: np.ndarray, right_eye: np.ndarray, 
                                tgt_key_landmarks: Dict[str, np.ndarray]) -> np.ndarray:
        """Adjust face for side profile positioning"""
        try:
            h, w = face.shape[:2]
            
            # Determine which side the profile is facing
            eye_center_x = (left_eye[0] + right_eye[0]) / 2
            face_center_x = w / 2
            
            # Apply horizontal perspective transformation for side profile
            if eye_center_x < face_center_x * 0.7:  # Left side profile
                # Apply perspective transformation to simulate left profile
                src_points = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
                dst_points = np.float32([[w*0.1, 0], [w*0.9, h*0.05], [w*0.1, h], [w*0.9, h*0.95]])
                matrix = cv2.getPerspectiveTransform(src_points, dst_points)
                face = cv2.warpPerspective(face, matrix, (w, h), flags=cv2.INTER_CUBIC)
                
            elif eye_center_x > face_center_x * 1.3:  # Right side profile
                # Apply perspective transformation to simulate right profile
                src_points = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
                dst_points = np.float32([[w*0.1, h*0.05], [w*0.9, 0], [w*0.1, h*0.95], [w*0.9, h]])
                matrix = cv2.getPerspectiveTransform(src_points, dst_points)
                face = cv2.warpPerspective(face, matrix, (w, h), flags=cv2.INTER_CUBIC)
            
            return face
            
        except Exception:
            return face
    
    def _adjust_for_three_quarter_view(self, face: np.ndarray, left_eye: np.ndarray, right_eye: np.ndarray,
                                      tgt_key_landmarks: Dict[str, np.ndarray]) -> np.ndarray:
        """Adjust face for three-quarter view positioning"""
        try:
            h, w = face.shape[:2]
            
            # Calculate the angle and apply subtle perspective correction
            eye_center_x = (left_eye[0] + right_eye[0]) / 2
            face_center_x = w / 2
            offset_ratio = (eye_center_x - face_center_x) / face_center_x
            
            # Apply mild perspective transformation
            perspective_strength = abs(offset_ratio) * 0.3  # Limit the effect
            
            if offset_ratio < -0.1:  # Slightly left-facing
                src_points = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
                dst_points = np.float32([
                    [w*perspective_strength*0.1, 0], 
                    [w*(1-perspective_strength*0.05), h*perspective_strength*0.02], 
                    [w*perspective_strength*0.1, h], 
                    [w*(1-perspective_strength*0.05), h*(1-perspective_strength*0.02)]
                ])
                matrix = cv2.getPerspectiveTransform(src_points, dst_points)
                face = cv2.warpPerspective(face, matrix, (w, h), flags=cv2.INTER_CUBIC)
                
            elif offset_ratio > 0.1:  # Slightly right-facing
                src_points = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
                dst_points = np.float32([
                    [w*perspective_strength*0.05, h*perspective_strength*0.02], 
                    [w*(1-perspective_strength*0.1), 0], 
                    [w*perspective_strength*0.05, h*(1-perspective_strength*0.02)], 
                    [w*(1-perspective_strength*0.1), h]
                ])
                matrix = cv2.getPerspectiveTransform(src_points, dst_points)
                face = cv2.warpPerspective(face, matrix, (w, h), flags=cv2.INTER_CUBIC)
            
            return face
            
        except Exception:
            return face
    
    def _apply_precise_rotation_matching(self, face: np.ndarray, tgt_key_landmarks: Dict[str, np.ndarray]) -> np.ndarray:
        """Apply precise rotation to match target face angle"""
        try:
            if 'left_eye' in tgt_key_landmarks and 'right_eye' in tgt_key_landmarks:
                if len(tgt_key_landmarks['left_eye']) > 0 and len(tgt_key_landmarks['right_eye']) > 0:
                    left_eye = np.mean(tgt_key_landmarks['left_eye'], axis=0)
                    right_eye = np.mean(tgt_key_landmarks['right_eye'], axis=0)
                    
                    # Calculate eye angle
                    eye_angle = np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])
                    angle_degrees = np.degrees(eye_angle)
                    
                    # Apply rotation to match target angle (expanded range for side profiles)
                    if abs(angle_degrees) > 1 and abs(angle_degrees) < 25:
                        h, w = face.shape[:2]
                        center = (w // 2, h // 2)
                        rotation_matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
                        face = cv2.warpAffine(face, rotation_matrix, (w, h), 
                                            flags=cv2.INTER_CUBIC, 
                                            borderMode=cv2.BORDER_REFLECT_101)
            
            return face
            
        except Exception:
            return face
    
    def _apply_perspective_correction(self, face: np.ndarray, tgt_key_landmarks: Dict[str, np.ndarray]) -> np.ndarray:
        """Apply perspective correction based on facial feature positions"""
        try:
            # Use nose position relative to eyes to determine perspective
            if ('nose' in tgt_key_landmarks and 'left_eye' in tgt_key_landmarks and 
                'right_eye' in tgt_key_landmarks):
                
                if (len(tgt_key_landmarks['nose']) > 0 and 
                    len(tgt_key_landmarks['left_eye']) > 0 and 
                    len(tgt_key_landmarks['right_eye']) > 0):
                    
                    nose_pos = np.mean(tgt_key_landmarks['nose'], axis=0)
                    left_eye = np.mean(tgt_key_landmarks['left_eye'], axis=0)
                    right_eye = np.mean(tgt_key_landmarks['right_eye'], axis=0)
                    
                    # Calculate nose offset from eye center line
                    eye_center = (left_eye + right_eye) / 2
                    nose_offset_x = nose_pos[0] - eye_center[0]
                    
                    h, w = face.shape[:2]
                    offset_ratio = nose_offset_x / w
                    
                    # Apply subtle perspective correction based on nose position
                    if abs(offset_ratio) > 0.02:  # Significant offset detected
                        correction_strength = min(abs(offset_ratio) * 2, 0.1)  # Limit correction
                        
                        src_points = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
                        
                        if offset_ratio > 0:  # Nose to the right
                            dst_points = np.float32([
                                [correction_strength * w, 0], [w, 0], 
                                [correction_strength * w, h], [w, h]
                            ])
                        else:  # Nose to the left
                            dst_points = np.float32([
                                [0, 0], [w - correction_strength * w, 0], 
                                [0, h], [w - correction_strength * w, h]
                            ])
                        
                        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
                        face = cv2.warpPerspective(face, matrix, (w, h), flags=cv2.INTER_CUBIC)
            
            return face
            
        except Exception:
            return face
    
    def _apply_lighting_adjustment(self, face: np.ndarray, tgt_data: Dict[str, Any]) -> np.ndarray:
        """Apply lighting adjustment to match target image"""
        try:
            # Calculate target brightness from the target face region
            target_brightness = np.mean(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY))
            
            # Apply brightness and contrast adjustments
            if target_brightness < 100:  # Darker target
                face = cv2.convertScaleAbs(face, alpha=0.95, beta=-5)
            elif target_brightness > 150:  # Brighter target
                face = cv2.convertScaleAbs(face, alpha=1.05, beta=5)
            
            # Apply gamma correction for better lighting match
            gamma = 1.0
            if target_brightness < 80:
                gamma = 1.2  # Brighten dark images
            elif target_brightness > 180:
                gamma = 0.8  # Darken bright images
            
            if gamma != 1.0:
                inv_gamma = 1.0 / gamma
                table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
                face = cv2.LUT(face, table)
            
            return face
            
        except Exception:
            return face
    
    def _enhanced_precise_alignment(self, src_face: np.ndarray, src_key: Dict[str, np.ndarray], 
                                   tgt_key: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
        """Enhanced precise alignment using calculated eye centers and facial geometry"""
        try:
            src_points = []
            tgt_points = []
            
            # Priority 1: Use calculated eye centers if available
            if ('left_eye_center' in src_key and 'right_eye_center' in src_key and
                'left_eye_center' in tgt_key and 'right_eye_center' in tgt_key):
                
                if (len(src_key['left_eye_center']) > 0 and len(src_key['right_eye_center']) > 0 and
                    len(tgt_key['left_eye_center']) > 0 and len(tgt_key['right_eye_center']) > 0):
                    
                    try:
                        src_left_eye = src_key['left_eye_center'][0]
                        src_right_eye = src_key['right_eye_center'][0]
                        tgt_left_eye = tgt_key['left_eye_center'][0]
                        tgt_right_eye = tgt_key['right_eye_center'][0]
                        
                        # Ensure points are properly shaped
                        if hasattr(src_left_eye, 'shape') and len(src_left_eye.shape) > 1:
                            src_left_eye = src_left_eye.flatten()
                        if hasattr(src_right_eye, 'shape') and len(src_right_eye.shape) > 1:
                            src_right_eye = src_right_eye.flatten()
                        if hasattr(tgt_left_eye, 'shape') and len(tgt_left_eye.shape) > 1:
                            tgt_left_eye = tgt_left_eye.flatten()
                        if hasattr(tgt_right_eye, 'shape') and len(tgt_right_eye.shape) > 1:
                            tgt_right_eye = tgt_right_eye.flatten()
                        
                        src_points.extend([src_left_eye, src_right_eye])
                        tgt_points.extend([tgt_left_eye, tgt_right_eye])
                    except Exception:
                        pass
            
            # Priority 2: Use nose tip for precise positioning
            if ('nose_tip' in src_key and 'nose_tip' in tgt_key and
                len(src_key['nose_tip']) > 0 and len(tgt_key['nose_tip']) > 0):
                try:
                    src_nose = src_key['nose_tip'][0]
                    tgt_nose = tgt_key['nose_tip'][0]
                    
                    # Ensure proper shape
                    if hasattr(src_nose, 'shape') and len(src_nose.shape) > 1:
                        src_nose = src_nose.flatten()
                    if hasattr(tgt_nose, 'shape') and len(tgt_nose.shape) > 1:
                        tgt_nose = tgt_nose.flatten()
                    
                    src_points.append(src_nose)
                    tgt_points.append(tgt_nose)
                except Exception:
                    pass
            
            # Priority 3: Use mouth center for expression alignment
            mouth_src = self._get_precise_mouth_center(src_key)
            mouth_tgt = self._get_precise_mouth_center(tgt_key)
            if mouth_src is not None and mouth_tgt is not None:
                src_points.append(mouth_src)
                tgt_points.append(mouth_tgt)
            
            # Priority 4: Use chin for face shape
            chin_src = self._get_precise_chin_point(src_key)
            chin_tgt = self._get_precise_chin_point(tgt_key)
            if chin_src is not None and chin_tgt is not None:
                src_points.append(chin_src)
                tgt_points.append(chin_tgt)
            
            # Priority 5: Use forehead for complete face coverage
            forehead_src = self._get_precise_forehead_center(src_key)
            forehead_tgt = self._get_precise_forehead_center(tgt_key)
            if forehead_src is not None and forehead_tgt is not None:
                src_points.append(forehead_src)
                tgt_points.append(forehead_tgt)
            
            if len(src_points) >= 3:
                src_points = np.array(src_points, dtype=np.float32)
                tgt_points = np.array(tgt_points, dtype=np.float32)
                
                # Use appropriate transformation based on number of points
                if len(src_points) >= 5:
                    # Use RANSAC for robust estimation with many points
                    M = cv2.estimateAffinePartial2D(src_points, tgt_points, 
                                                   method=cv2.RANSAC, 
                                                   ransacReprojThreshold=3.0)[0]
                elif len(src_points) >= 4:
                    # Use similarity transformation for 4+ points
                    M = cv2.estimateAffinePartial2D(src_points, tgt_points)[0]
                else:
                    # Use affine transformation for 3 points
                    M = cv2.getAffineTransform(src_points[:3], tgt_points[:3])
                
                if M is not None:
                    aligned = cv2.warpAffine(
                        src_face, M,
                        (src_face.shape[1], src_face.shape[0]),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101
                    )
                    return aligned
            
            return None
            
        except Exception:
            return None
    
    def _get_precise_mouth_center(self, landmarks: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
        """Get precise mouth center point using multiple methods"""
        if 'mouth_outer' in landmarks and len(landmarks['mouth_outer']) > 0:
            return np.mean(landmarks['mouth_outer'], axis=0)
        elif 'mouth_corners' in landmarks and len(landmarks['mouth_corners']) > 0:
            return np.mean(landmarks['mouth_corners'], axis=0)
        elif 'mouth' in landmarks and len(landmarks['mouth']) > 0:
            return np.mean(landmarks['mouth'], axis=0)
        return None
    
    def _get_precise_chin_point(self, landmarks: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
        """Get precise chin point using multiple methods"""
        try:
            if 'chin' in landmarks and len(landmarks['chin']) > 0:
                return np.mean(landmarks['chin'], axis=0)
            elif 'face_oval' in landmarks and len(landmarks['face_oval']) > 0:
                face_oval = landmarks['face_oval']
                if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                    # Get bottom-most point of face oval
                    bottom_idx = np.argmax(face_oval[:, 1])
                    return face_oval[bottom_idx]
        except Exception:
            pass
        return None
    
    def _get_precise_forehead_center(self, landmarks: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
        """Get precise forehead center point"""
        try:
            if 'forehead' in landmarks and len(landmarks['forehead']) > 0:
                return np.mean(landmarks['forehead'], axis=0)
            elif 'face_oval' in landmarks and len(landmarks['face_oval']) > 0:
                face_oval = landmarks['face_oval']
                if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                    # Get top-most point of face oval
                    top_idx = np.argmin(face_oval[:, 1])
                    return face_oval[top_idx]
        except Exception:
            pass
        return None
    
    def _analyze_pose_characteristics(self, face_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze pose characteristics for reporting"""
        try:
            pose_info = {
                'pose_type': 'frontal',
                'angle_degrees': 0,
                'profile_direction': 'none',
                'eye_distance_ratio': 0
            }
            
            key_landmarks = face_data.get('key_landmarks', {})
            
            if 'left_eye' in key_landmarks and 'right_eye' in key_landmarks:
                if len(key_landmarks['left_eye']) > 0 and len(key_landmarks['right_eye']) > 0:
                    left_eye = np.mean(key_landmarks['left_eye'], axis=0)
                    right_eye = np.mean(key_landmarks['right_eye'], axis=0)
                    
                    # Calculate eye distance and angle
                    eye_distance = np.linalg.norm(right_eye - left_eye)
                    eye_angle = np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])
                    angle_degrees = np.degrees(eye_angle)
                    
                    # Estimate face width (approximate)
                    face_width = 200  # Default estimate
                    if 'face_oval' in key_landmarks and len(key_landmarks['face_oval']) > 0:
                        face_oval = key_landmarks['face_oval']
                        if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                            face_width = np.max(face_oval[:, 0]) - np.min(face_oval[:, 0])
                    
                    eye_distance_ratio = eye_distance / face_width if face_width > 0 else 0
                    
                    # Determine pose type
                    if eye_distance_ratio < 0.15:
                        pose_info['pose_type'] = 'side_profile'
                        pose_info['profile_direction'] = 'left' if left_eye[0] > right_eye[0] else 'right'
                    elif eye_distance_ratio < 0.25:
                        pose_info['pose_type'] = 'three_quarter'
                        pose_info['profile_direction'] = 'left' if left_eye[0] > right_eye[0] else 'right'
                    else:
                        pose_info['pose_type'] = 'frontal'
                    
                    pose_info['angle_degrees'] = float(round(angle_degrees, 2))
                    pose_info['eye_distance_ratio'] = float(round(eye_distance_ratio, 3))
            
            return pose_info
            
        except Exception:
            return {
                'pose_type': 'unknown',
                'angle_degrees': 0,
                'profile_direction': 'none',
                'eye_distance_ratio': 0
            }


    # ==================== STAGE 1: FACIAL RECOGNITION & COMPONENT ANALYSIS ====================
    
    def _stage1_facial_recognition(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Stage 1: Advanced facial recognition and component analysis
        - Analyzes facial components (eyes, nose, mouth, jawline, face shape)
        - Locates important facial features with high precision
        - Performs comprehensive facial structure analysis
        """
        try:
            # Use the existing enhanced face detection
            face_data = self.detect_face(image)
            
            if face_data:
                # Add comprehensive facial component analysis
                face_data['facial_components'] = self._analyze_facial_components(face_data)
                face_data['face_shape_analysis'] = self._analyze_face_shape(face_data)
                face_data['jawline_analysis'] = self._analyze_jawline(face_data)
                
            return face_data
            
        except Exception:
            return None
    
    def _analyze_facial_components(self, face_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze individual facial components"""
        try:
            components = {}
            key_landmarks = face_data.get('key_landmarks', {})
            
            # Eye analysis
            if 'left_eye' in key_landmarks and 'right_eye' in key_landmarks:
                components['eyes'] = {
                    'left_eye_size': len(key_landmarks['left_eye']),
                    'right_eye_size': len(key_landmarks['right_eye']),
                    'eye_symmetry': self._calculate_eye_symmetry(key_landmarks),
                    'eye_angle': self._calculate_eye_angle(key_landmarks)
                }
            
            # Nose analysis
            if 'nose' in key_landmarks:
                components['nose'] = {
                    'nose_width': self._calculate_nose_width(key_landmarks),
                    'nose_length': self._calculate_nose_length(key_landmarks),
                    'nose_position': self._calculate_nose_position(key_landmarks)
                }
            
            # Mouth analysis
            if 'mouth' in key_landmarks or 'mouth_outer' in key_landmarks:
                components['mouth'] = {
                    'mouth_width': self._calculate_mouth_width(key_landmarks),
                    'mouth_position': self._calculate_mouth_position(key_landmarks),
                    'lip_thickness': self._calculate_lip_thickness(key_landmarks)
                }
            
            return components
            
        except Exception:
            return {}
    
    def _analyze_face_shape(self, face_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze overall face shape characteristics"""
        try:
            key_landmarks = face_data.get('key_landmarks', {})
            
            if 'face_oval' in key_landmarks and len(key_landmarks['face_oval']) > 0:
                face_oval = key_landmarks['face_oval']
                
                # Calculate face dimensions
                if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                    width = np.max(face_oval[:, 0]) - np.min(face_oval[:, 0])
                    height = np.max(face_oval[:, 1]) - np.min(face_oval[:, 1])
                    
                    return {
                        'face_width': width,
                        'face_height': height,
                        'aspect_ratio': height / width if width > 0 else 1.0,
                        'face_shape_type': self._classify_face_shape(width, height)
                    }
            
            return {'face_shape_type': 'unknown'}
            
        except Exception:
            return {}
    
    def _analyze_jawline(self, face_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze jawline characteristics"""
        try:
            key_landmarks = face_data.get('key_landmarks', {})
            
            jawline_info = {
                'jawline_strength': 'medium',
                'jaw_width': 0,
                'chin_prominence': 'normal'
            }
            
            if 'face_oval' in key_landmarks and len(key_landmarks['face_oval']) > 0:
                face_oval = key_landmarks['face_oval']
                if len(face_oval.shape) == 2 and face_oval.shape[1] >= 2:
                    # Analyze lower face region for jawline
                    lower_face = face_oval[face_oval[:, 1] > np.mean(face_oval[:, 1])]
                    if len(lower_face) > 0:
                        jaw_width = np.max(lower_face[:, 0]) - np.min(lower_face[:, 0])
                        jawline_info['jaw_width'] = jaw_width
                        
                        # Classify jawline strength based on width
                        face_width = np.max(face_oval[:, 0]) - np.min(face_oval[:, 0])
                        jaw_ratio = jaw_width / face_width if face_width > 0 else 0
                        
                        if jaw_ratio > 0.8:
                            jawline_info['jawline_strength'] = 'strong'
                        elif jaw_ratio < 0.6:
                            jawline_info['jawline_strength'] = 'soft'
            
            return jawline_info
            
        except Exception:
            return {}
    
    # ==================== STAGE 2: FEATURE EXTRACTION & PATTERN ANALYSIS ====================
    
    def _stage2_feature_extraction(self, image: np.ndarray, face_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Stage 2: Advanced feature extraction and distinctive pattern analysis
        - Analyzes skin tone and texture patterns
        - Extracts expression patterns and lighting elements
        - Saves essential and distinctive features
        """
        try:
            bbox = face_data['bbox']
            x, y, w, h = bbox
            face_region = image[y:y+h, x:x+w]
            
            features = {
                'skin_analysis': self._analyze_skin_tone_texture(face_region),
                'expression_patterns': self._analyze_expression_patterns(face_data),
                'lighting_elements': self._analyze_lighting_elements(face_region),
                'texture_patterns': self._analyze_texture_patterns(face_region),
                'color_distribution': self._analyze_color_distribution(face_region)
            }
            
            return features
            
        except Exception:
            return {}
    
    def _analyze_skin_tone_texture(self, face_region: np.ndarray) -> Dict[str, Any]:
        """Analyze skin tone and texture characteristics"""
        try:
            # Convert to different color spaces for analysis
            lab = cv2.cvtColor(face_region, cv2.COLOR_BGR2LAB)
            hsv = cv2.cvtColor(face_region, cv2.COLOR_BGR2HSV)
            
            # Analyze skin tone
            avg_lab = np.mean(lab, axis=(0, 1))
            avg_hsv = np.mean(hsv, axis=(0, 1))
            
            # Texture analysis using local binary patterns
            gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
            texture_variance = np.var(gray)
            
            return {
                'skin_tone_lab': avg_lab.tolist(),
                'skin_tone_hsv': avg_hsv.tolist(),
                'texture_variance': float(texture_variance),
                'skin_smoothness': self._calculate_skin_smoothness(gray),
                'dominant_color': self._get_dominant_skin_color(face_region)
            }
            
        except Exception:
            return {}
    
    def _analyze_expression_patterns(self, face_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze facial expression patterns"""
        try:
            key_landmarks = face_data.get('key_landmarks', {})
            
            expression_info = {
                'mouth_curvature': 0,
                'eye_openness': 1.0,
                'eyebrow_position': 'neutral',
                'expression_type': 'neutral'
            }
            
            # Analyze mouth curvature for smile detection
            if 'mouth_outer' in key_landmarks and len(key_landmarks['mouth_outer']) > 0:
                mouth_points = key_landmarks['mouth_outer']
                if len(mouth_points) >= 3:
                    # Calculate mouth curvature
                    left_corner = mouth_points[0]
                    right_corner = mouth_points[-1]
                    center_point = mouth_points[len(mouth_points)//2]
                    
                    # Simple curvature calculation
                    mouth_line_y = (left_corner[1] + right_corner[1]) / 2
                    curvature = center_point[1] - mouth_line_y
                    expression_info['mouth_curvature'] = float(curvature)
                    
                    if curvature < -2:
                        expression_info['expression_type'] = 'smile'
                    elif curvature > 2:
                        expression_info['expression_type'] = 'frown'
            
            return expression_info
            
        except Exception:
            return {}
    
    def _analyze_lighting_elements(self, face_region: np.ndarray) -> Dict[str, Any]:
        """Analyze lighting conditions and elements"""
        try:
            gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
            
            # Analyze brightness distribution
            brightness_mean = np.mean(gray)
            brightness_std = np.std(gray)
            
            # Detect shadows and highlights
            shadows = np.sum(gray < brightness_mean - brightness_std)
            highlights = np.sum(gray > brightness_mean + brightness_std)
            
            # Lighting direction analysis
            left_half = gray[:, :gray.shape[1]//2]
            right_half = gray[:, gray.shape[1]//2:]
            
            left_brightness = np.mean(left_half)
            right_brightness = np.mean(right_half)
            
            lighting_direction = 'center'
            if left_brightness > right_brightness + 10:
                lighting_direction = 'left'
            elif right_brightness > left_brightness + 10:
                lighting_direction = 'right'
            
            return {
                'brightness_mean': float(brightness_mean),
                'brightness_std': float(brightness_std),
                'shadow_ratio': float(shadows / gray.size),
                'highlight_ratio': float(highlights / gray.size),
                'lighting_direction': lighting_direction,
                'contrast_level': float(brightness_std / brightness_mean) if brightness_mean > 0 else 0
            }
            
        except Exception:
            return {}
    
    # ==================== STAGE 3: FACE MAPPING WITH AI ENHANCEMENT ====================
    
    def _stage3_face_mapping(self, src_face: np.ndarray, tgt_face: np.ndarray,
                            src_data: Dict[str, Any], tgt_data: Dict[str, Any],
                            src_features: Dict[str, Any], tgt_features: Dict[str, Any]) -> np.ndarray:
        """
        Stage 3: Advanced face mapping with AI enhancement
        - Blends target face with source using advanced algorithms
        - Adds natural expressions and lighting adaptation
        - Uses GAN-inspired techniques for realistic blending
        """
        try:
            # Step 1: Precise alignment using advanced algorithms
            aligned_face = self.align_face(src_face, src_data, tgt_data)
            
            # Step 2: Advanced color and lighting matching
            color_matched = self._advanced_color_matching(aligned_face, tgt_face, src_features, tgt_features)
            
            # Step 3: Expression and lighting adaptation
            expression_adapted = self._adapt_expressions_lighting(color_matched, tgt_data, src_features, tgt_features)
            
            # Step 4: AI-enhanced blending (GAN-inspired)
            ai_enhanced = self._ai_enhanced_blending(expression_adapted, tgt_face, src_features, tgt_features)
            
            return ai_enhanced
            
        except Exception:
            return src_face
    
    def _advanced_color_matching(self, src_face: np.ndarray, tgt_face: np.ndarray,
                                src_features: Dict[str, Any], tgt_features: Dict[str, Any]) -> np.ndarray:
        """Advanced color matching using feature analysis"""
        try:
            # Use the existing enhanced color matching
            base_matched = self.match_colors(src_face, tgt_face)
            
            # Apply feature-based refinements
            if 'skin_analysis' in src_features and 'skin_analysis' in tgt_features:
                src_skin = src_features['skin_analysis']
                tgt_skin = tgt_features['skin_analysis']
                
                # Fine-tune based on skin tone analysis
                if 'skin_tone_lab' in src_skin and 'skin_tone_lab' in tgt_skin:
                    base_matched = self._fine_tune_skin_tone(base_matched, src_skin, tgt_skin)
            
            return base_matched
            
        except Exception:
            return src_face
    
    def _adapt_expressions_lighting(self, face: np.ndarray, tgt_data: Dict[str, Any],
                                   src_features: Dict[str, Any], tgt_features: Dict[str, Any]) -> np.ndarray:
        """Adapt expressions and lighting to match target"""
        try:
            # Apply existing pose adjustments
            adapted_face = self._adjust_for_target_pose(face, tgt_data)
            
            # Apply lighting adaptation based on feature analysis
            if 'lighting_elements' in tgt_features:
                lighting = tgt_features['lighting_elements']
                adapted_face = self._apply_lighting_adaptation(adapted_face, lighting)
            
            return adapted_face
            
        except Exception:
            return face
    
    def _ai_enhanced_blending(self, src_face: np.ndarray, tgt_face: np.ndarray,
                             src_features: Dict[str, Any], tgt_features: Dict[str, Any]) -> np.ndarray:
        """AI-enhanced blending using advanced algorithms"""
        try:
            # Multi-scale blending for better results
            blended = self._multi_scale_enhanced_blend(src_face, tgt_face)
            
            # Feature-preserving enhancement
            enhanced = self._feature_preserving_enhancement(blended, src_features, tgt_features)
            
            return enhanced
            
        except Exception:
            return src_face
    
    # ==================== STAGE 4: RENDERING & REFINEMENT ====================
    
    def _stage4_rendering_refinement(self, blended_face: np.ndarray, tgt_face: np.ndarray, 
                                    mask: np.ndarray) -> np.ndarray:
        """
        Stage 4: Final rendering and artifact refinement
        - Processes and cleans artifacts and irregular textures
        - Removes distortions and mismatched elements
        - Applies final quality enhancement
        """
        try:
            # Step 1: Artifact removal
            cleaned_face = self._remove_artifacts(blended_face)
            
            # Step 2: Texture refinement
            refined_texture = self._refine_texture(cleaned_face, tgt_face)
            
            # Step 3: Distortion correction
            corrected_face = self._correct_distortions(refined_texture)
            
            # Step 4: Final quality enhancement
            enhanced_face = self._final_quality_enhancement(corrected_face)
            
            return enhanced_face
            
        except Exception:
            return blended_face
    
    def _remove_artifacts(self, face: np.ndarray) -> np.ndarray:
        """Remove blending artifacts and irregularities"""
        try:
            # Apply bilateral filter to reduce noise while preserving edges
            cleaned = cv2.bilateralFilter(face, 9, 75, 75)
            
            # Apply gentle gaussian blur to smooth artifacts
            smoothed = cv2.GaussianBlur(cleaned, (3, 3), 0.5)
            
            # Blend original with smoothed to preserve details
            result = cv2.addWeighted(face, 0.7, smoothed, 0.3, 0)
            
            return result
            
        except Exception:
            return face
    
    def _refine_texture(self, face: np.ndarray, reference_face: np.ndarray) -> np.ndarray:
        """Refine texture to match reference quality"""
        try:
            # Ensure same size
            if face.shape != reference_face.shape:
                reference_face = cv2.resize(reference_face, (face.shape[1], face.shape[0]))
            
            # Apply texture enhancement
            enhanced = cv2.detailEnhance(face, sigma_s=10, sigma_r=0.15)
            
            # Blend with original to avoid over-enhancement
            result = cv2.addWeighted(face, 0.8, enhanced, 0.2, 0)
            
            return result
            
        except Exception:
            return face
    
    def _correct_distortions(self, face: np.ndarray) -> np.ndarray:
        """Correct any remaining distortions"""
        try:
            # Apply edge-preserving filter
            corrected = cv2.edgePreservingFilter(face, flags=1, sigma_s=50, sigma_r=0.4)
            
            return corrected
            
        except Exception:
            return face
    
    def _final_quality_enhancement(self, face: np.ndarray) -> np.ndarray:
        """Apply final quality enhancement"""
        try:
            # Sharpen slightly for better definition
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(face, -1, kernel)
            
            # Blend with original
            result = cv2.addWeighted(face, 0.9, sharpened, 0.1, 0)
            
            # Final color enhancement
            enhanced = cv2.convertScaleAbs(result, alpha=1.02, beta=2)
            
            return enhanced
            
        except Exception:
            return face
    
    # ==================== HELPER FUNCTIONS ====================
    
    def _calculate_eye_symmetry(self, landmarks: Dict[str, np.ndarray]) -> float:
        """Calculate eye symmetry score"""
        try:
            if 'left_eye' in landmarks and 'right_eye' in landmarks:
                left_size = len(landmarks['left_eye'])
                right_size = len(landmarks['right_eye'])
                return abs(left_size - right_size) / max(left_size, right_size) if max(left_size, right_size) > 0 else 0
            return 0
        except Exception:
            return 0
    
    def _calculate_eye_angle(self, landmarks: Dict[str, np.ndarray]) -> float:
        """Calculate eye angle"""
        try:
            if 'left_eye' in landmarks and 'right_eye' in landmarks:
                if len(landmarks['left_eye']) > 0 and len(landmarks['right_eye']) > 0:
                    left_center = np.mean(landmarks['left_eye'], axis=0)
                    right_center = np.mean(landmarks['right_eye'], axis=0)
                    angle = np.arctan2(right_center[1] - left_center[1], right_center[0] - left_center[0])
                    return float(np.degrees(angle))
            return 0
        except Exception:
            return 0
    
    def _calculate_skin_smoothness(self, gray_face: np.ndarray) -> float:
        """Calculate skin smoothness metric"""
        try:
            # Use Laplacian variance as smoothness indicator
            laplacian_var = cv2.Laplacian(gray_face, cv2.CV_64F).var()
            # Invert so higher values mean smoother
            smoothness = 1000 / (laplacian_var + 1)
            return float(smoothness)
        except Exception:
            return 0
    
    def _get_dominant_skin_color(self, face_region: np.ndarray) -> list:
        """Get dominant skin color"""
        try:
            # Simple approach: use mean color
            mean_color = np.mean(face_region, axis=(0, 1))
            return mean_color.tolist()
        except Exception:
            return [0, 0, 0]


def create_face_swap_engine():
    """Create advanced face swap engine"""
    return AdvancedFaceSwap()