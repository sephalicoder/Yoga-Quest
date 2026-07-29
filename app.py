import collections
from datetime import datetime
import json
import os
import platform
import queue
import subprocess
import threading
import time
from typing import Any
import cv2  # type: ignore
from fastdtw import fastdtw  # type: ignore
import joblib
import mediapipe as mp
import numpy as np
from pygame import mixer
from scipy.spatial.distance import euclidean

from analytics_engine import log_advanced_session, analyze_user_fatigue_profile
from extract_features import extract_normalized_landmarks
from flow_recorder import FlowRecorder
from game_state import GameState
from poses_data import LEVELS

# ---------- Audio / Pygame Initialization ----------
mixer.init()


def play_sound(filename):
    """Plays a sound effect asynchronously in the background."""

    def _play():
        try:
            sound_path = os.path.join("audio", filename)
            if os.path.exists(sound_path):
                sound = mixer.Sound(sound_path)
                sound.play()
        except Exception as e:
            print(f"Audio Error: {e}")

    threading.Thread(target=_play, daemon=True).start()


# ---------- Non-Blocking Thread-Safe Text-to-Speech ----------
_speech_queue = queue.Queue()


def _tts_worker():
    """Dedicated worker thread that owns the single pyttsx3 engine instance."""
    import pyttsx3

    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
    except Exception as e:
        print(f"TTS Init Error: {e}")
        engine = None

    while True:
        text = _speech_queue.get()
        if text is None:
            break
        if engine:
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"TTS Speech Error: {e}")
        _speech_queue.task_done()


threading.Thread(target=_tts_worker, daemon=True).start()


def speak(text):
    """Pushes speech text to the queue without blocking the OpenCV loop."""
    _speech_queue.put(text)


# ---------- History Logging & Social Share Card ----------
def log_session(points, level_reached):
    log_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "final_points": points,
        "max_level": level_reached,
    }
    history = []
    if os.path.exists("history.json"):
        try:
            with open("history.json", "r") as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append(log_data)
    try:
        with open("history.json", "w") as f:
            json.dump(history, f, indent=4)
    except Exception as e:
        print(f"History Error: {e}")


def generate_victory_card(
    user_frame, points, level_reached, streak, session_type="SESSION COMPLETE"
):
    """Creates a branded, polished 1080x1080 social media graphic from the user's frame and stats."""
    card = cv2.resize(user_frame, (1080, 1080))

    overlay = card.copy()
    cv2.rectangle(overlay, (0, 650), (1080, 1080), (15, 15, 20), -1)
    card = cv2.addWeighted(overlay, 0.7, card, 0.3, 0)

    cv2.rectangle(card, (0, 0), (1080, 120), (20, 20, 30), -1)
    cv2.putText(
        card,
        "YOGA QUEST",
        (50, 80),
        cv2.FONT_HERSHEY_DUPLEX,
        2.0,
        (0, 255, 255),
        4,
    )
    cv2.putText(
        card,
        "AI-POWERED WELLNESS",
        (680, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (200, 200, 200),
        2,
    )

    cv2.rectangle(card, (20, 20), (1060, 1060), (0, 255, 255), 4)

    cv2.putText(
        card,
        f"VICTORY: {session_type}",
        (60, 730),
        cv2.FONT_HERSHEY_DUPLEX,
        1.3,
        (0, 255, 128),
        3,
    )

    stats_text = [
        f"Points Earned: {points} PTS",
        f"Levels Mastered: {level_reached}/10",
        f"Current Streak: {streak} Days",
    ]

    for i, line in enumerate(stats_text):
        cv2.putText(
            card,
            f"* {line}",
            (70, 810 + (i * 60)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )

    cv2.putText(
        card,
        "Built with OpenCV & MediaPipe | #YogaQuest #AIFitness",
        (160, 1020),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (180, 180, 180),
        2,
    )

    if not os.path.exists("highlights"):
        os.makedirs("highlights")

    filename = f"highlights/YogaQuest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(filename, card)

    try:
        if platform.system() == "Windows":
            os.startfile(filename)
        elif platform.system() == "Darwin":
            subprocess.call(["open", filename])
        else:
            subprocess.call(["xdg-open", filename])
    except Exception as e:
        print(f"File Open Error: {e}")

    return filename


# ---------- Angle Math & Advanced CV Posture Metrics ----------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

ANGLE_HISTORY = collections.deque(maxlen=20)
VELOCITY_HISTORY = collections.deque(maxlen=10)

# Session metric trackers for advanced telemetry
SESSION_WOBBLE_TOTAL = []
SESSION_JERK_TOTAL = []
SESSION_TREMOR_TOTAL = []
session_start_time = None

try:
    classifier = joblib.load("pose_classifier.pkl")
    print("Successfully loaded pose_classifier.pkl!")
except Exception as e:
    print(f"Error loading classifier: {e}. Please run train_model.py first.")
    classifier = None


def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(
        a[1] - b[1], a[0] - b[0]
    )
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle


def check_spine_alignment(landmarks, w, h):
    P = mp_pose.PoseLandmark
    left_shoulder = landmarks[P.LEFT_SHOULDER.value].y * h
    right_shoulder = landmarks[P.RIGHT_SHOULDER.value].y * h

    shoulder_tilt = abs(left_shoulder - right_shoulder)
    if shoulder_tilt > 35:
        return "Level your shoulders!"
    return None


def calculate_rolling_angle_variance(history_deque):
    """Computes rolling variance of joint angles across recent frames to detect micro-shakes/tremors."""
    if len(history_deque) < 10:
        return 0.0

    joint_variance_sums = []
    keys = history_deque[0].keys()

    for key in keys:
        angle_values = [frame[key] for frame in history_deque]
        joint_variance_sums.append(np.var(angle_values))

    return float(np.mean(joint_variance_sums))


def check_head_posture_and_slouch(landmarks, w, h):
    P = mp_pose.PoseLandmark
    nose = np.array([landmarks[P.NOSE.value].x * w, landmarks[P.NOSE.value].y * h])
    left_shoulder = np.array([landmarks[P.LEFT_SHOULDER.value].x * w, landmarks[P.LEFT_SHOULDER.value].y * h])
    right_shoulder = np.array([landmarks[P.RIGHT_SHOULDER.value].x * w, landmarks[P.RIGHT_SHOULDER.value].y * h])
    
    mid_shoulder_x = (left_shoulder[0] + right_shoulder[0]) / 2.0
    head_offset = abs(nose[0] - mid_shoulder_x)
    return head_offset


def calculate_wobble_and_jerk(history, velocity_history):
    if len(history) < 10:
        return 0.0, 0.0

    joint_variances = []
    joints = history[0].keys()
    for j in joints:
        vals = [frame_angles[j] for frame_angles in history]
        joint_variances.append(np.var(vals))

    wobble_val = float(np.mean(joint_variances))

    current_velocities = {}
    for j in joints:
        current_velocities[j] = history[-1][j] - history[-2][j]
    velocity_history.append(current_velocities)

    jerk_val = 0.0
    if len(velocity_history) >= 3:
        joint_accelerations = []
        for j in joints:
            accels = [
                velocity_history[i][j] - velocity_history[i - 1][j]
                for i in range(1, len(velocity_history))
            ]
            joint_accelerations.append(np.var(accels))
        jerk_val = float(np.mean(joint_accelerations))

    return wobble_val, jerk_val


def get_all_angles(landmarks, w, h):
    def pt(lm):
        return [landmarks[lm.value].x * w, landmarks[lm.value].y * h]

    P = mp_pose.PoseLandmark
    return {
        "left_elbow": calculate_angle(
            pt(P.LEFT_SHOULDER), pt(P.LEFT_ELBOW), pt(P.LEFT_WRIST)
        ),
        "right_elbow": calculate_angle(
            pt(P.RIGHT_SHOULDER), pt(P.RIGHT_ELBOW), pt(P.RIGHT_WRIST)
        ),
        "left_knee": calculate_angle(
            pt(P.LEFT_HIP), pt(P.LEFT_KNEE), pt(P.LEFT_ANKLE)
        ),
        "right_knee": calculate_angle(
            pt(P.RIGHT_HIP), pt(P.RIGHT_KNEE), pt(P.RIGHT_ANKLE)
        ),
        "left_shoulder": calculate_angle(
            pt(P.LEFT_HIP), pt(P.LEFT_SHOULDER), pt(P.LEFT_ELBOW)
        ),
        "right_shoulder": calculate_angle(
            pt(P.RIGHT_HIP), pt(P.RIGHT_SHOULDER), pt(P.RIGHT_ELBOW)
        ),
    }


def score_pose(current, reference, wobble=0.0, jerk=0.0, is_beginner=True):
    scores, feedback = [], []
    
    tolerance_multiplier = 1.5 if is_beginner else 1.0

    for joint, (target, tol) in reference.items():
        adjusted_tol = tol * tolerance_multiplier
        deviation = abs(current[joint] - target)
        
        scores.append(max(0, 100 - (deviation / adjusted_tol) * 40))
        if deviation > adjusted_tol:
            direction = (
                "straighten it" if current[joint] < target else "bend it more"
            )
            feedback.append((deviation, f"{joint.replace('_', ' ')}: {direction}"))

    raw_score = sum(scores) / len(scores)

    WOBBLE_THRESHOLD = 25.0 if is_beginner else 15.0
    JERK_THRESHOLD = 15.0 if is_beginner else 8.0

    penalty = 0.0
    if wobble > WOBBLE_THRESHOLD:
        penalty += min(10, (wobble - WOBBLE_THRESHOLD) * 0.5)
        feedback.append((100.0, "Take a breath, keep steady."))
    if jerk > JERK_THRESHOLD:
        penalty += min(10, (jerk - JERK_THRESHOLD) * 0.5)
        feedback.append((101.0, "Ease smoothly into the stretch."))

    raw_score = max(0, raw_score - penalty)
    feedback.sort(reverse=True, key=lambda x: x[0])
    return raw_score, [m for _, m in feedback[:1]]


# ---------- Dynamic Flow (DTW) Helpers ----------
REFERENCE_FLOWS = {"sun_salutation": []}

if os.path.exists("reference_flow.pkl"):
    try:
        REFERENCE_FLOWS["sun_salutation"] = joblib.load("reference_flow.pkl")
        print("Successfully loaded reference_flow.pkl!")
    except Exception as e:
        print(f"Error loading reference flow: {e}")


def evaluate_dynamic_flow(user_sequence, reference_sequence):
    if len(user_sequence) < 5:
        return 0.0, "Initiating movement..."

    distance, path = fastdtw(user_sequence, reference_sequence, dist=euclidean)

    max_possible_distance = len(reference_sequence) * 50.0
    score = max(0, 100 - (distance / max_possible_distance) * 100)

    if score > 80:
        feedback = "Excellent form and pacing!"
    elif score > 60:
        feedback = "Good, match the tempo of the reference."
    else:
        feedback = "Form drifting—adjust alignment."

    return float(score), feedback


# ---------- UI Components ----------
def draw_overlay_panel(img, pt1, pt2, color=(30, 30, 30), alpha=0.6):
    sub_img = img[pt1[1] : pt2[1], pt1[0] : pt2[0]]
    black_rect = np.full_like(sub_img, color, dtype=np.uint8)
    res = cv2.addWeighted(sub_img, 1 - alpha, black_rect, alpha, 0)
    img[pt1[1] : pt2[1], pt1[0] : pt2[0]] = res


def draw_progress_bar(img, elapsed, required, x=30, y=430, w=580, h=24):
    progress = min(1.0, elapsed / required)
    cv2.rectangle(img, (x, y), (x + w, y + h), (50, 50, 50), -1)

    fill_w = int(w * progress)
    bar_color = (
        (0, 255, 255)
        if progress < 0.5
        else (0, 255, 128) if progress < 0.9 else (0, 255, 0)
    )
    if fill_w > 0:
        cv2.rectangle(img, (x, y), (x + fill_w, y + h), bar_color, -1)

    cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 2)
    txt = f"HOLD: {elapsed:.1f}s / {required}s"
    cv2.putText(
        img,
        txt,
        (x + 15, y + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )


class Button:

    def __init__(self, x, y, w, h, label, color=(60, 60, 60)):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.label = label
        self.color = color

    def draw(self, frame):
        cv2.rectangle(
            frame,
            (self.x, self.y),
            (self.x + self.w, self.y + self.h),
            self.color,
            -1,
        )
        cv2.rectangle(
            frame,
            (self.x, self.y),
            (self.x + self.w, self.y + self.h),
            (0, 255, 255),
            2,
        )
        text_size = cv2.getTextSize(self.label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        tx = self.x + (self.w - text_size[0]) // 2
        ty = self.y + (self.h + text_size[1]) // 2
        cv2.putText(
            frame,
            self.label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    def is_clicked(self, mx, my):
        return self.x <= mx <= self.x + self.w and self.y <= my <= self.y + self.h


def get_combined_view(frame, level_data, panel_w=280):
    h, _, _ = frame.shape
    level_id = level_data["id"]
    img_path = os.path.join("images", f"{level_id}.png")

    if os.path.exists(img_path):
        pose_img = cv2.imread(img_path)
        if pose_img is not None:
            ref_panel = cv2.resize(
                pose_img, (panel_w, h), interpolation=cv2.INTER_AREA
            )
            return np.hstack((frame, ref_panel))

    ref_panel = np.zeros((h, panel_w, 3), dtype=np.uint8)
    cv2.rectangle(ref_panel, (10, 10), (panel_w - 10, h - 10), (0, 255, 255), 2)
    cv2.rectangle(ref_panel, (10, 10), (panel_w - 10, 70), (50, 50, 50), -1)

    cv2.putText(
        ref_panel,
        f"LEVEL {level_id}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        ref_panel,
        level_data["name"],
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )

    cx, cy = panel_w // 2, h // 2 - 20
    cv2.circle(ref_panel, (cx, cy - 50), 18, (0, 255, 0), 2)
    cv2.line(ref_panel, (cx, cy - 32), (cx, cy + 40), (0, 255, 0), 3)
    cv2.line(ref_panel, (cx - 35, cy), (cx + 35, cy), (0, 255, 255), 3)
    cv2.line(ref_panel, (cx, cy + 40), (cx - 20, cy + 110), (0, 255, 255), 3)
    cv2.line(ref_panel, (cx, cy + 40), (cx + 20, cy + 110), (0, 255, 255), 3)

    cv2.putText(
        ref_panel,
        "TARGET REFERENCE",
        (25, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1,
    )
    return np.hstack((frame, ref_panel))


# ---------- Global State ----------
STATE = "MENU"
IS_BEGINNER = True
game = GameState()
hold_start = None
pose_enter_time = None
last_spoken_pose = None
break_poses_done = 0
work_start_time = None
last_water_reminder = None
show_water_popup = False
WORK_DURATION_SECONDS = 2 * 60 * 60
WATER_INTERVAL_SECONDS = 30 * 60
mouse_pos = {"x": 0, "y": 0, "clicked": False}

flow_recorder = FlowRecorder(duration=10)
user_flow_sequence = collections.deque(maxlen=150)

# Menu Buttons
btn_start_game = Button(220, 130, 200, 40, "Start Game")
btn_beginner_toggle = Button(220, 180, 200, 40, "Mode: Beginner")
btn_level_select = Button(220, 230, 200, 40, "Select Level")
btn_flow_quest = Button(220, 280, 200, 40, "Flow Quest (DTW)")
btn_record_flow = Button(220, 330, 200, 40, "Record New Flow")
btn_start_work = Button(220, 380, 200, 40, "Start Work Session")
btn_back_menu = Button(20, 20, 100, 40, "< Back")

level_buttons = []
for idx in range(10):
    col = idx % 5
    row = idx // 5
    bx = 30 + col * 118
    by = 130 + row * 140
    btn = Button(bx, by, 108, 110, f"Lvl {idx+1}")
    level_buttons.append(btn)


def mouse_callback(event, x, y, flags, param):
    mouse_pos["x"], mouse_pos["y"] = x, y
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_pos["clicked"] = True


cv2.namedWindow("Yoga Quest", cv2.WINDOW_NORMAL)
try:
    cv2.setWindowProperty("Yoga Quest", cv2.WNDPROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
except Exception:
    cv2.setWindowProperty("Yoga Quest", 0, 1)

cv2.setMouseCallback("Yoga Quest", mouse_callback)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

with mp_pose.Pose(
    min_detection_confidence=0.5, min_tracking_confidence=0.5
) as pose:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        clicked = mouse_pos["clicked"]
        mouse_pos["clicked"] = False

        if work_start_time and STATE != "BREAK_ALARM":
            elapsed_work = time.time() - work_start_time
            if elapsed_work >= WORK_DURATION_SECONDS:
                STATE = "BREAK_ALARM"
                break_poses_done = 0
                work_start_time = None
                play_sound("alarm.wav")
                speak("Time to take a break! Perform the poses to continue.")
            if last_water_reminder is None:
                last_water_reminder = time.time()
            elif time.time() - last_water_reminder >= WATER_INTERVAL_SECONDS:
                show_water_popup = True
                last_water_reminder = time.time()
                speak("Time to drink some water!")

        display_frame = frame

        # ================= MENU =================
        if STATE == "MENU":
            ANGLE_HISTORY.clear()
            VELOCITY_HISTORY.clear()
            draw_overlay_panel(frame, (100, 20), (540, 500), alpha=0.7)
            cv2.putText(
                frame,
                "YOGA QUEST",
                (170, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                (0, 255, 255),
                3,
            )
            cv2.putText(
                frame,
                f"Current Level: {game.current_level}/10",
                (200, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            btn_beginner_toggle.label = "Mode: Beginner" if IS_BEGINNER else "Mode: Pro/Strict"
            btn_beginner_toggle.color = (40, 100, 40) if IS_BEGINNER else (100, 40, 40)

            btn_start_game.draw(frame)
            btn_beginner_toggle.draw(frame)
            btn_level_select.draw(frame)
            btn_flow_quest.draw(frame)
            btn_record_flow.draw(frame)
            btn_start_work.draw(frame)

            if clicked and btn_start_game.is_clicked(
                mouse_pos["x"], mouse_pos["y"]
            ):
                if game.current_level > len(LEVELS):
                    game.current_level = 1
                STATE = "PLAYING"
                hold_start = None
                pose_enter_time = None
                last_spoken_pose = None
                session_start_time = time.time()
                SESSION_WOBBLE_TOTAL.clear()
                SESSION_JERK_TOTAL.clear()
                SESSION_TREMOR_TOTAL.clear()
            elif clicked and btn_beginner_toggle.is_clicked(
                mouse_pos["x"], mouse_pos["y"]
            ):
                IS_BEGINNER = not IS_BEGINNER
            elif clicked and btn_level_select.is_clicked(
                mouse_pos["x"], mouse_pos["y"]
            ):
                STATE = "LEVEL_SELECT"
            elif clicked and btn_flow_quest.is_clicked(
                mouse_pos["x"], mouse_pos["y"]
            ):
                STATE = "FLOW_QUEST"
                user_flow_sequence.clear()
            elif clicked and btn_record_flow.is_clicked(
                mouse_pos["x"], mouse_pos["y"]
            ):
                STATE = "RECORD_FLOW"
                flow_recorder.start()
                speak("Get ready to perform your flow. Recording started!")
            elif clicked and btn_start_work.is_clicked(
                mouse_pos["x"], mouse_pos["y"]
            ):
                work_start_time = time.time()
                last_water_reminder = time.time()
                speak("Work session started. Good luck!")

        # ================= LEVEL SELECT =================
        elif STATE == "LEVEL_SELECT":
            ANGLE_HISTORY.clear()
            VELOCITY_HISTORY.clear()
            draw_overlay_panel(frame, (15, 15), (625, 465), alpha=0.85)
            btn_back_menu.draw(frame)
            cv2.putText(
                frame,
                "SELECT A LEVEL",
                (210, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                3,
            )

            for idx, btn in enumerate(level_buttons):
                lvl_data = LEVELS[idx]
                btn.color = (
                    (40, 100, 40)
                    if idx + 1 < game.current_level
                    else (80, 80, 80) if idx + 1 == game.current_level else (40, 40, 40)
                )
                btn.draw(frame)

                cv2.putText(
                    frame,
                    lvl_data["name"][:10],
                    (btn.x + 10, btn.y + 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (200, 200, 200),
                    1,
                )

                if clicked and btn.is_clicked(mouse_pos["x"], mouse_pos["y"]):
                    game.current_level = idx + 1
                    STATE = "PLAYING"
                    hold_start = None
                    pose_enter_time = None
                    last_spoken_pose = None
                    session_start_time = time.time()
                    SESSION_WOBBLE_TOTAL.clear()
                    SESSION_JERK_TOTAL.clear()
                    SESSION_TREMOR_TOTAL.clear()

            if clicked and btn_back_menu.is_clicked(mouse_pos["x"], mouse_pos["y"]):
                STATE = "MENU"

        # ================= PLAYING =================
        elif STATE == "PLAYING":
            level = LEVELS[game.current_level - 1]

            if last_spoken_pose != level["id"]:
                speak(f"Level {level['id']}. {level['name']}. Get ready!")
                last_spoken_pose = level["id"]
                pose_enter_time = time.time()

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )
                landmarks = results.pose_landmarks.landmark

                if classifier is not None:
                    current_angles = get_all_angles(landmarks, w, h)
                    ANGLE_HISTORY.append(current_angles)
                    
                    # Compute stability and tremor metric
                    tremor_variance = calculate_rolling_angle_variance(ANGLE_HISTORY)
                    wobble_val, jerk_val = calculate_wobble_and_jerk(
                        ANGLE_HISTORY, VELOCITY_HISTORY
                    )
                    
                    head_offset = check_head_posture_and_slouch(landmarks, w, h)

                    # Accumulate session telemetry
                    SESSION_WOBBLE_TOTAL.append(wobble_val)
                    SESSION_JERK_TOTAL.append(jerk_val)
                    SESSION_TREMOR_TOTAL.append(tremor_variance)

                    features = extract_normalized_landmarks(landmarks).reshape(1, -1)
                    predicted_pose_id = str(classifier.predict(features)[0])
                    probabilities = classifier.predict_proba(features)[0]
                    confidence = max(probabilities) * 100

                    target_pose_id = str(level["id"])

                    score, feedback_msgs = score_pose(
                        current_angles,
                        level["reference_angles"],
                        wobble=wobble_val,
                        jerk=jerk_val,
                        is_beginner=IS_BEGINNER,
                    )
                    
                    is_correct_pose = (
                        (predicted_pose_id == target_pose_id)
                        and (confidence >= 60.0 if IS_BEGINNER else 75.0)
                        and (score >= 40.0 if IS_BEGINNER else 60.0)
                    )

                    in_grace_period = pose_enter_time and (time.time() - pose_enter_time < 3.0)
                    if in_grace_period:
                        is_correct_pose = True

                    color = (0, 255, 0) if is_correct_pose else (0, 0, 255)
                    draw_overlay_panel(frame, (10, 10), (450, 135), alpha=0.5)
                    cv2.putText(
                        frame,
                        f"Target: Lvl {level['id']} | Detected: {predicted_pose_id} ({int(confidence)}%)",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

                    if in_grace_period:
                        cv2.putText(
                            frame,
                            "Settling in... Find your balance.",
                            (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 255),
                            2,
                        )
                    else:
                        STABILITY_THRESHOLD = 30.0 if IS_BEGINNER else 15.0
                        if tremor_variance > STABILITY_THRESHOLD or wobble_val > (25.0 if IS_BEGINNER else 15.0):
                            cv2.putText(
                                frame,
                                f"Tremor Detected (Var: {int(tremor_variance)}) - Stabilize!",
                                (20, 105),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 165, 255),
                                2,
                            )
                        if head_offset > 50.0:
                            cv2.putText(
                                frame,
                                "Align head and center over shoulders!",
                                (20, 130),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 140, 255),
                                2,
                            )

                    if is_correct_pose:
                        if hold_start is None:
                            hold_start = time.time()
                            play_sound("hold.wav")
                            speak("Hold it right there!")

                        elapsed = time.time() - hold_start
                        draw_progress_bar(frame, elapsed, level["hold_seconds"])

                        if elapsed >= level["hold_seconds"]:
                            play_sound("success.wav")
                            speak("Great job! Level completed!")
                            game.complete_level(level["points_base"])
                            
                            avg_w = np.mean(SESSION_WOBBLE_TOTAL) if SESSION_WOBBLE_TOTAL else 0.0
                            avg_j = np.mean(SESSION_JERK_TOTAL) if SESSION_JERK_TOTAL else 0.0
                            avg_t = np.mean(SESSION_TREMOR_TOTAL) if SESSION_TREMOR_TOTAL else 0.0
                            duration = time.time() - (session_start_time or time.time())
                            log_advanced_session(game.points, game.current_level, avg_w, avg_j, avg_t, duration)
                            
                            if game.is_game_complete(len(LEVELS)):
                                STATE = "GAME_COMPLETE"
                                speak("Congratulations! You mastered all levels!")
                                log_session(game.points, game.current_level)
                            else:
                                STATE = "MENU"
                            hold_start = None
                            pose_enter_time = None
                            last_spoken_pose = None
                    else:
                        hold_start = None
                        cv2.putText(
                            frame,
                            "Adjust posture to match target!",
                            (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 165, 255),
                            1,
                        )
                else:
                    cv2.putText(
                        frame,
                        "Classifier not loaded!",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )
            else:
                ANGLE_HISTORY.clear()
                VELOCITY_HISTORY.clear()

            cv2.putText(
                frame,
                "[m] Menu",
                (w - 100, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )
            display_frame = get_combined_view(frame, level)

        # ================= FLOW QUEST (DTW) =================
        elif STATE == "FLOW_QUEST":
            draw_overlay_panel(frame, (10, 10), (450, 90), alpha=0.6)
            cv2.putText(
                frame,
                "MODE: DYNAMIC FLOW (Sun Salutation)",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )
                landmarks = results.pose_landmarks.landmark

                current_features = extract_normalized_landmarks(landmarks)
                user_flow_sequence.append(current_features)

                ref_seq = REFERENCE_FLOWS.get("sun_salutation", [])

                if len(ref_seq) > 0:
                    score, feedback = evaluate_dynamic_flow(
                        list(user_flow_sequence), ref_seq
                    )
                    cv2.putText(
                        frame,
                        f"DTW Score: {int(score)}% | {feedback}",
                        (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0) if score > 60 else (0, 165, 255),
                        2,
                    )
                else:
                    cv2.putText(
                        frame,
                        "Record or load reference template sequence first!",
                        (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                    )
            else:
                cv2.putText(
                    frame,
                    "Step into frame to begin flow...",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            cv2.putText(
                frame,
                "[m] Menu",
                (w - 100, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )
            display_frame = frame

        # ================= RECORD FLOW =================
        elif STATE == "RECORD_FLOW":
            draw_overlay_panel(frame, (10, 10), (450, 90), alpha=0.6)
            cv2.putText(
                frame,
                "RECORDING REFERENCE FLOW...",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

            finished = flow_recorder.process_frame(
                frame, results, mp_drawing, mp_pose
            )
            elapsed_rec = time.time() - flow_recorder.start_time
            draw_progress_bar(
                frame,
                elapsed_rec,
                flow_recorder.duration,
                x=20,
                y=55,
                w=400,
                h=20,
            )

            if finished:
                if flow_recorder.save("reference_flow.pkl"):
                    REFERENCE_FLOWS["sun_salutation"] = joblib.load(
                        "reference_flow.pkl"
                    )
                    speak("Recording complete and saved successfully!")
                STATE = "MENU"

            cv2.putText(
                frame,
                "[m] Cancel",
                (w - 100, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )
            display_frame = frame

        # ================= BREAK ALARM =================
        elif STATE == "BREAK_ALARM":
            draw_overlay_panel(frame, (40, 20), (600, 150), alpha=0.7)
            cv2.putText(
                frame,
                "TIME TO MOVE!",
                (180, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3,
            )
            cv2.putText(
                frame,
                f"Complete {3-break_poses_done} more pose(s) to dismiss",
                (80, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            pose_for_break = LEVELS[break_poses_done % 3]

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )
                landmarks = results.pose_landmarks.landmark

                if classifier is not None:
                    current_angles = get_all_angles(landmarks, w, h)
                    ANGLE_HISTORY.append(current_angles)
                    wobble_val, jerk_val = calculate_wobble_and_jerk(
                        ANGLE_HISTORY, VELOCITY_HISTORY
                    )

                    features = extract_normalized_landmarks(landmarks).reshape(
                        1, -1
                    )
                    predicted_pose_id = str(classifier.predict(features)[0])
                    probabilities = classifier.predict_proba(features)[0]
                    confidence = max(probabilities) * 100

                    target_pose_id = str(pose_for_break["id"])
                    score, feedback_msgs = score_pose(
                        current_angles,
                        pose_for_break["reference_angles"],
                        wobble=wobble_val,
                        jerk=jerk_val,
                        is_beginner=IS_BEGINNER,
                    )
                    is_correct_pose = (
                        (predicted_pose_id == target_pose_id)
                        and (confidence >= 60.0 if IS_BEGINNER else 75.0)
                        and (score >= 40.0 if IS_BEGINNER else 60.0)
                    )

                    cv2.putText(
                        frame,
                        f"Do: {pose_for_break['name']} [{int(confidence)}%]",
                        (20, 180),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                    )
                    if is_correct_pose:
                        hold_start = hold_start or time.time()
                        elapsed = time.time() - hold_start
                        draw_progress_bar(frame, elapsed, 5)
                        if elapsed >= 5:
                            break_poses_done += 1
                            game.points += 5
                            hold_start = None
                            play_sound("success.wav")
                            speak("Break pose complete!")
                            if break_poses_done >= 3:
                                work_start_time = time.time()
                                last_water_reminder = time.time()
                                STATE = "MENU"
                                speak("Break complete! Resuming work session.")
                    else:
                        hold_start = None
            else:
                ANGLE_HISTORY.clear()
                VELOCITY_HISTORY.clear()

            display_frame = get_combined_view(frame, pose_for_break)

        # ================= GAME COMPLETE =================
        elif STATE == "GAME_COMPLETE":
            ANGLE_HISTORY.clear()
            VELOCITY_HISTORY.clear()
            draw_overlay_panel(frame, (80, 140), (560, 360), alpha=0.8)
            cv2.putText(
                frame,
                "ALL 10 POSES MASTERED!",
                (100, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                3,
            )
            cv2.putText(
                frame,
                f"Total Points: {game.points}",
                (210, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "Press 's' to Save & Share Card",
                (140, 290),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "Press 'm' to Return to Menu",
                (160, 325),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                2,
            )
            display_frame = frame

        # ---------- Water Reminder Popup ----------
        if show_water_popup:
            draw_overlay_panel(display_frame, (w // 2 - 200, 15), (w // 2 + 200, 75))
            cv2.putText(
                display_frame,
                "Drink some water! (press 'w')",
                (w // 2 - 180, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        cv2.imshow("Yoga Quest", display_frame)

        # ---------- Keyboard Event Handling ----------
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            k = chr(key).lower()
            if k == "q":
                log_session(game.points, game.current_level)
                break
            elif k == "m" and STATE in (
                "PLAYING",
                "FLOW_QUEST",
                "RECORD_FLOW",
                "GAME_COMPLETE",
                "LEVEL_SELECT",
            ):
                STATE = "MENU"
                hold_start = None
                pose_enter_time = None
                last_spoken_pose = None
            elif k == "w":
                show_water_popup = False
            elif k == "s" and STATE in ("GAME_COMPLETE", "MENU"):
                saved_path = generate_victory_card(
                    frame,
                    game.points,
                    game.current_level,
                    game.best_streak,
                    session_type=(
                        "ALL POSES MASTERED"
                        if STATE == "GAME_COMPLETE"
                        else "WORK BREAK COMPLETE"
                    ),
                )
                speak("Victory card saved to highlights folder!")
            elif k == "f":
                try:
                    is_fullscreen = (
                        cv2.getWindowProperty(
                            "Yoga Quest", cv2.WNDPROP_FULLSCREEN
                        )
                        == cv2.WINDOW_FULLSCREEN
                    )
                    new_mode = (
                        cv2.WINDOW_NORMAL
                        if is_fullscreen
                        else cv2.WINDOW_FULLSCREEN
                    )
                    cv2.setWindowProperty(
                        "Yoga Quest", cv2.WNDPROP_FULLSCREEN, new_mode
                    )
                except Exception:
                    try:
                        is_fullscreen = (
                            cv2.getWindowProperty("Yoga Quest", 0) == 1
                        )
                        new_mode = 0 if is_fullscreen else 1
                        cv2.setWindowProperty("Yoga Quest", 0, new_mode)
                    except Exception:
                        pass

cap.release()
cv2.destroyAllWindows()