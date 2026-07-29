import cv2
import numpy as np
import mediapipe as mp
import time

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle

# ---------- Reference poses: {joint: (target_angle, tolerance)} ----------
POSES = {
    "1": ("Warrior II", {
        "left_knee": (90, 20),
        "right_knee": (170, 15),
        "left_elbow": (170, 15),
        "right_elbow": (170, 15),
        "left_shoulder": (90, 20),
        "right_shoulder": (90, 20),
    }),
    "2": ("Tree Pose", {
        "left_knee": (170, 15),
        "right_knee": (60, 25),
        "left_elbow": (170, 20),
        "right_elbow": (170, 20),
        "left_shoulder": (160, 20),
        "right_shoulder": (160, 20),
    }),
    "3": ("Chair Pose", {
        "left_knee": (110, 20),
        "right_knee": (110, 20),
        "left_elbow": (170, 20),
        "right_elbow": (170, 20),
        "left_shoulder": (160, 20),
        "right_shoulder": (160, 20),
    }),
}

HOLD_TARGET_SECONDS = 10

def get_all_angles(landmarks, w, h):
    def pt(lm):
        return [landmarks[lm.value].x * w, landmarks[lm.value].y * h]
    P = mp_pose.PoseLandmark
    return {
        "left_elbow": calculate_angle(pt(P.LEFT_SHOULDER), pt(P.LEFT_ELBOW), pt(P.LEFT_WRIST)),
        "right_elbow": calculate_angle(pt(P.RIGHT_SHOULDER), pt(P.RIGHT_ELBOW), pt(P.RIGHT_WRIST)),
        "left_knee": calculate_angle(pt(P.LEFT_HIP), pt(P.LEFT_KNEE), pt(P.LEFT_ANKLE)),
        "right_knee": calculate_angle(pt(P.RIGHT_HIP), pt(P.RIGHT_KNEE), pt(P.RIGHT_ANKLE)),
        "left_shoulder": calculate_angle(pt(P.LEFT_HIP), pt(P.LEFT_SHOULDER), pt(P.LEFT_ELBOW)),
        "right_shoulder": calculate_angle(pt(P.RIGHT_HIP), pt(P.RIGHT_SHOULDER), pt(P.RIGHT_ELBOW)),
    }

def score_pose(current, reference):
    scores, feedback = [], []
    for joint, (target, tol) in reference.items():
        current_val = current[joint]
        deviation = abs(current_val - target)
        joint_score = max(0, 100 - (deviation / tol) * 50)
        scores.append(joint_score)
        if deviation > tol:
            direction = "straighten it" if current_val < target else "bend it more"
            feedback.append((deviation, f"{joint.replace('_', ' ')}: {direction}"))
    feedback.sort(reverse=True, key=lambda x: x[0])
    overall = sum(scores) / len(scores)
    return overall, [msg for _, msg in feedback[:2]]

# ---------- Main loop ----------
cap = cv2.VideoCapture(0)
current_pose_key = None
hold_start = None

print("Press 1 = Warrior II | 2 = Tree Pose | 3 = Chair Pose | q = quit")

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            if current_pose_key in POSES:
                pose_name, reference = POSES[current_pose_key]
                angles = get_all_angles(results.pose_landmarks.landmark, w, h)
                overall_score, feedback_msgs = score_pose(angles, reference)

                # Score color: Green if good, Orange if okay, Red if poor
                color = (0, 255, 0) if overall_score >= 80 else (0, 165, 255) if overall_score >= 50 else (0, 0, 255)
                cv2.putText(frame, f"{pose_name}: {int(overall_score)}%", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

                for i, msg in enumerate(feedback_msgs):
                    cv2.putText(frame, msg, (20, 80 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Hold timer
                if overall_score >= 80:
                    if hold_start is None:
                        hold_start = time.time()
                    elapsed = time.time() - hold_start
                    cv2.putText(frame, f"Holding: {elapsed:.1f}s / {HOLD_TARGET_SECONDS}s", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    if elapsed >= HOLD_TARGET_SECONDS:
                        cv2.putText(frame, "POSE COMPLETE!", (20, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                else:
                    hold_start = None
            else:
                cv2.putText(frame, "Press 1, 2, or 3 to select a pose", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Yoga Posture Coach", frame)

        # Key press handler
        key = cv2.waitKey(1) & 0xFF
        if key != 255:  # 255 means no key pressed
            char_key = chr(key)
            if char_key == 'q':
                break
            elif char_key in POSES:
                current_pose_key = char_key
                hold_start = None

cap.release()
cv2.destroyAllWindows()