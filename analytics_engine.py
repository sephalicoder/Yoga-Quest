import json
import os
from datetime import datetime
import numpy as np
from sklearn.ensemble import IsolationForest

def log_advanced_session(points, level_reached, avg_wobble, avg_jerk, avg_tremor, completion_time):
    session_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "final_points": points,
        "max_level": level_reached,
        "avg_wobble": round(float(avg_wobble), 2),
        "avg_jerk": round(float(avg_jerk), 2),
        "avg_tremor": round(float(avg_tremor), 2),
        "duration_seconds": round(float(completion_time), 2)
    }
    
    history = []
    if os.path.exists("session_analytics.json"):
        try:
            with open("session_analytics.json", "r") as f:
                history = json.load(f)
        except Exception:
            history = []
            
    history.append(session_data)
    
    try:
        with open("session_analytics.json", "w") as f:
            json.dump(history, f, indent=4)
    except Exception as e:
        print(f"Analytics Logging Error: {e}")

def analyze_user_fatigue_profile():
    if not os.path.exists("session_analytics.json"):
        return "Insufficient session data for profiling."
        
    try:
        with open("session_analytics.json", "r") as f:
            data = json.load(f)
            
        if len(data) < 3:
            return "Complete at least 3 sessions to generate your AI fitness profile."
            
        X = np.array([[s["avg_wobble"], s["avg_jerk"], s["avg_tremor"]] for s in data])
        
        clf = IsolationForest(contamination=0.1, random_state=42)
        preds = clf.fit_predict(X)
        
        latest_session_anomaly = preds[-1] == -1
        
        if latest_session_anomaly:
            return "AI Insight: Form degradation detected late in session. Consider shorter, more frequent stretch intervals."
        else:
            return "AI Insight: Excellent stability consistency maintained across sessions!"
            
    except Exception as e:
        return f"Profiling error: {e}"