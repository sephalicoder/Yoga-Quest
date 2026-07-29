import time
import cv2
import joblib
from extract_features import extract_normalized_landmarks

class FlowRecorder:
    def __init__(self, duration=10):
        self.duration = duration
        self.recording_buffer = []
        self.start_time = None
        self.is_recording = False

    def start(self):
        self.recording_buffer = []
        self.start_time = time.time()
        self.is_recording = True

    def process_frame(self, frame, results, mp_drawing, mp_pose):
        if not self.is_recording:
            return False

        # Draw skeleton landmarks during recording
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
            )
            landmarks = results.pose_landmarks.landmark
            current_features = extract_normalized_landmarks(landmarks)
            self.recording_buffer.append(current_features)

        elapsed = time.time() - self.start_time
        return elapsed >= self.duration
    
    def save(self, filename="reference_flow.pkl"):
        if len(self.recording_buffer) > 0:
            joblib.dump(list(self.recording_buffer), filename)
            self.is_recording = False
            return True
        return False