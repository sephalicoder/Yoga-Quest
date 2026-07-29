import cv2
import numpy as np
import mediapipe as mp

# Initialize Pose and Drawing utilities
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def calculate_angle(a, b, c):
    """
    Calculates the 2D angle (0-180 deg) at point b formed by points a-b-c.
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360.0 - angle

    return angle


# Initialize Video Capture
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting Pose Angle Tracking... Focus window and press 'q' or click 'X' to quit.")

# Initialize Pose model
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Convert OpenCV BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        if results.pose_landmarks:
            # 1. Draw skeleton landmarks
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
            )

            landmarks = results.pose_landmarks.landmark

            def get_coords(landmark_enum):
                lm = landmarks[landmark_enum.value]
                return [lm.x * w, lm.y * h]

            # 2. Extract keypoints for Left Arm & Leg
            l_shoulder = get_coords(mp_pose.PoseLandmark.LEFT_SHOULDER)
            l_elbow = get_coords(mp_pose.PoseLandmark.LEFT_ELBOW)
            l_wrist = get_coords(mp_pose.PoseLandmark.LEFT_WRIST)

            l_hip = get_coords(mp_pose.PoseLandmark.LEFT_HIP)
            l_knee = get_coords(mp_pose.PoseLandmark.LEFT_KNEE)
            l_ankle = get_coords(mp_pose.PoseLandmark.LEFT_ANKLE)

            # 3. Compute Angles
            elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
            knee_angle = calculate_angle(l_hip, l_knee, l_ankle)

            # 4. Render angle values near joints
            cv2.putText(
                frame,
                f"{int(elbow_angle)} deg",
                (int(l_elbow[0]) + 10, int(l_elbow[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"{int(knee_angle)} deg",
                (int(l_knee[0]) + 10, int(l_knee[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        # Show live video window
        cv2.imshow("Yoga Posture Assistant - Step 2", frame)

        # Exit handler: Press 'q' or click window 'X'
        key = cv2.waitKey(1) & 0xFF
        if (
            key == ord("q")
            or cv2.getWindowProperty("Yoga Posture Assistant - Step 2", cv2.WND_PROP_VISIBLE) < 1
        ):
            break

cap.release()
cv2.destroyAllWindows()