import os
from datetime import datetime
import cv2
import numpy as np


def generate_victory_card(
    user_frame, points, level_reached, streak, session_type="WORK BREAK COMPLETE"
):
    """Creates a branded, polished social media graphic from the user's frame and stats."""

    # 1. Resize/Crop user photo to 1080x1080 (Standard Instagram/LinkedIn post ratio)
    card = cv2.resize(user_frame, (1080, 1080))

    # 2. Add Dark Gradient / Semi-Transparent Overlay at the bottom
    overlay = card.copy()
    cv2.rectangle(overlay, (0, 650), (1080, 1080), (15, 15, 20), -1)
    card = cv2.addWeighted(overlay, 0.7, card, 0.3, 0)

    # 3. Add Top Banner
    cv2.rectangle(card, (0, 0), (1080, 120), (20, 20, 30), -1)
    cv2.putText(
        card,
        "YOGA QUEST",
        (50, 80),
        cv2.FONT_HERSHEY_DUPLEX,
        2.2,
        (0, 255, 255),
        4,
    )
    cv2.putText(
        card,
        "AI POWERED WELLNESS",
        (700, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (200, 200, 200),
        2,
    )

    # 4. Add Decorative Border
    cv2.rectangle(card, (20, 20), (1060, 1060), (0, 255, 255), 4)

    # 5. Render Session Stats
    cv2.putText(
        card,
        f"🏆 {session_type}",
        (60, 740),
        cv2.FONT_HERSHEY_DUPLEX,
        1.5,
        (0, 255, 128),
        3,
    )

    stats_text = [
        f"Points Earned: {points} PTS",
        f"Levels Mastered: {level_reached}/10",
        f"Best Streak: {streak} Days",
    ]

    for i, line in enumerate(stats_text):
        cv2.putText(
            card,
            f"• {line}",
            (70, 820 + (i * 60)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            2,
        )

    # 6. Add Call to Action / Branding Tag
    cv2.putText(
        card,
        "Built with OpenCV & MediaPipe | #YogaQuest #AIFitness",
        (180, 1020),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (180, 180, 180),
        2,
    )

    # 7. Save Image Locally
    if not os.path.exists("highlights"):
        os.makedirs("highlights")

    filename = f"highlights/YogaQuest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(filename, card)
    print(f"Victory card saved to {filename}")

    return filename