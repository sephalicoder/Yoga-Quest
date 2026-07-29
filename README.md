🧘‍♂️ Yoga Quest: AI-Powered Posture Correction & Wellness Engine
An enterprise-grade, real-time computer vision wellness application built with Python, OpenCV, MediaPipe, Scikit-Learn, and FastDTW. Yoga Quest goes beyond static alignment by incorporating temporal joint variance metrics (tremor/wobble analysis) and dynamic sequence tracking to ensure safe, controlled, and precise movement holds.

🌟 Key Features
Real-Time Pose Estimation & Classification: Leverages MediaPipe Pose for 33-point skeletal tracking combined with a custom-trained Scikit-Learn classifier to detect and validate specific yoga poses instantly.

Temporal Stability & Tremor Detection: Computes a rolling variance of joint angles across recent frames to track micro-shakes and instability, encouraging controlled holds rather than static alignment.

Dynamic Time Warping (DTW) Flow Tracking: Features a reference flow recorder and FastDTW matching engine to evaluate full-body fluid transitions (such as Sun Salutations) against a recorded template.

Ergonomic Break & Health Reminders: Built-in 2-hour work timer that triggers break alarms enforcing active yoga holds and periodic hydration reminders.

Advanced Telemetry & Analytics: Tracks wobble, jerk, and session scores over time, logging complete session history into JSON structures.

Polished UX & Automated Highlights: Non-blocking Pyttsx3 text-to-speech feedback, Pygame audio effects, and an automated victory card generator that exports branded 1080x1080 social share graphics.

🛠️ Tech Stack
Core Vision & ML: OpenCV, MediaPipe, Scikit-Learn, Joblib, FastDTW, NumPy, SciPy

Audio & Utilities: Pygame, Pyttsx3, JSON, Collections

📂 Project Structure
Plaintext
yoga-quest/
│
├── app.py                   # Main application loop and UI coordinator
├── analytics_engine.py      # Session fatigue and stability telemetry
├── extract_features.py      # Skeletal normalization and feature engineering
├── flow_recorder.py         # Dynamic flow sequence recording
├── game_state.py            # Level progression and scoring logic
├── poses_data.py            # Reference angle definitions and tolerances
├── train_model.py           # Classifier training script
├── reference_flow.pkl       # Serialized DTW flow template
├── pose_classifier.pkl      # Trained posture classification model
├── audio/                   # Sound effects and alarms
├── highlights/              # Saved victory cards and user stats
└── README.md
🚀 Getting Started
Prerequisites
Make sure you have Python 3.8+ installed. Install the required dependencies:

Bash
pip install opencv-python mediapipe scikit-learn fastdtw joblib numpy scipy pygame pyttsx3
Running the Application
Clone the repository and navigate to the project directory:

Bash
git clone https://github.com/your-username/yoga-quest.git
cd yoga-quest
Train or verify your posture classifier:

Bash
python train_model.py
Launch Yoga Quest:

Bash
python app.py
🎮 Controls & Shortcuts
m: Return to Main Menu from any active session.

q: Quit application and log session metrics.

s: Save and render victory card (available on Game Complete or Menu).

w: Dismiss water reminder popup.

f: Toggle fullscreen mode.

📈 Portfolio Architecture
[Webcam Stream] ──> [MediaPipe Pose (33 Landmarks)]
                          │
         ┌────────────────┴────────────────┐
         ▼                                 ▼
[Classifier / Angle Scoring]      [Rolling Deque History]
         │                                 │
         ▼                                 ▼
[Real-time Feedback & GUI]        [Tremor / Wobble Variance]
📜 License
Distributed under the MIT License. See LICENSE for more information.