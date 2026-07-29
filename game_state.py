import json
import os

SAVE_FILE = "progress.json"

class GameState:
    def __init__(self):
        self.current_level = 1
        self.points = 0
        self.best_streak = 0
        self.poses_completed_today = 0
        self._load()

    def _load(self):
        if os.path.exists(SAVE_FILE):
            with open(SAVE_FILE, "r") as f:
                data = json.load(f)
                self.current_level = data.get("current_level", 1)
                self.points = data.get("points", 0)
                self.best_streak = data.get("best_streak", 0)

    def save(self):
        with open(SAVE_FILE, "w") as f:
            json.dump({
                "current_level": self.current_level,
                "points": self.points,
                "best_streak": self.best_streak,
            }, f, indent=2)

    def complete_level(self, points_earned):
        self.points += points_earned
        if self.current_level > self.best_streak:
            self.best_streak = self.current_level
        self.current_level += 1
        self.poses_completed_today += 1
        self.save()

    def is_game_complete(self, total_levels):
        return self.current_level > total_levels