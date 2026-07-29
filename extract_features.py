import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

# We use the key 33 pose landmarks provided by MediaPipe
FEATURE_LANDMARKS = list(mp_pose.PoseLandmark)

def extract_normalized_landmarks(landmarks):
    """
    Extracts x, y, z coordinates for all 33 landmarks,
    normalizes them relative to hip midpoint, and scales by torso size.
    """
    coords = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks])
    
    # Calculate hip midpoint (center origin)
    left_hip = coords[mp_pose.PoseLandmark.LEFT_HIP.value][:3]
    right_hip = coords[mp_pose.PoseLandmark.RIGHT_HIP.value][:3]
    hip_center = (left_hip + right_hip) / 2.0

    # Calculate shoulder midpoint for torso scale normalization
    left_shoulder = coords[mp_pose.PoseLandmark.LEFT_SHOULDER.value][:3]
    right_shoulder = coords[mp_pose.PoseLandmark.RIGHT_SHOULDER.value][:3]
    shoulder_center = (left_shoulder + right_shoulder) / 2.0

    # Distance between hips and shoulders acts as scale factor
    torso_scale = np.linalg.norm(shoulder_center - hip_center)
    if torso_scale == 0:
        torso_scale = 1.0  # Prevent division by zero

    # Normalize (Translate to origin & Scale)
    normalized_coords = []
    for lm in coords:
        norm_xyz = (lm[:3] - hip_center) / torso_scale
        visibility = lm[3]
        normalized_coords.extend([norm_xyz[0], norm_xyz[1], norm_xyz[2], visibility])

    return np.array(normalized_coords)