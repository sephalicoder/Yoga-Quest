import csv
import os
import cv2
import mediapipe as mp
from extract_features import extract_normalized_landmarks

DATASET_FILE = "pose_dataset.csv"

# Initialize CSV file with headers if it doesn't exist
if not os.path.exists(DATASET_FILE):
    headers = ["label"] + [f"feature_{i}" for i in range(33 * 4)]
    with open(DATASET_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

mp_pose = mp.solutions.pose
cap = cv2.VideoCapture(0)

print("--- DATA COLLECTOR ---")
print("Press 0-9 on keyboard to record frame under that Pose Label ID.")
print("Press 'q' to exit.")

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        if results.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
            )

        cv2.imshow("Collect Dataset", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif ord('0') <= key <= ord('9'):
            label_id = chr(key)
            if results.pose_landmarks:
                features = extract_normalized_landmarks(results.pose_landmarks.landmark)
                with open(DATASET_FILE, mode="a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([label_id] + list(features))
                print(f"Recorded frame for Label: {label_id}")

cap.release()
cv2.destroyAllWindows()