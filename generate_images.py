import os
from PIL import Image, ImageDraw, ImageFont


def create_images_folder():
    if not os.path.exists("images"):
        os.makedirs("images")


def draw_pose_diagram(filename, pose_name, level_num, instructions):
    # Canvas setup
    img_size = (300, 400)
    img = Image.new("RGB", img_size, color=(30, 30, 30))
    draw = ImageDraw.Draw(img)

    # Card border & Header background
    draw.rectangle([10, 10, 290, 390], outline=(0, 255, 255), width=2)
    draw.rectangle([10, 10, 290, 60], fill=(50, 50, 50))

    # Header text
    draw.text((20, 20), f"LEVEL {level_num}", fill=(0, 255, 255))
    draw.text((20, 38), pose_name, fill=(255, 255, 255))

    # Center Stick-Figure Placeholder / Skeleton Graphic
    cx, cy = 150, 200

    # Head
    draw.ellipse([cx - 20, cy - 80, cx + 20, cy - 40], outline=(0, 255, 0), width=3)
    # Spine / Body
    draw.line([(cx, cy - 40), (cx, cy + 40)], fill=(0, 255, 0), width=4)

    # Customize arms & legs dynamically per pose type
    if "Chair" in pose_name:
        # Arms up, knees bent
        draw.line([(cx, cy - 30), (cx - 30, cy - 70)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy - 30), (cx + 30, cy - 70)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy + 40), (cx - 30, cy + 70), (cx - 30, cy + 110)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy + 40), (cx + 30, cy + 70), (cx + 30, cy + 110)], fill=(255, 200, 0), width=3)
    elif "Warrior" in pose_name:
        # Wide stance, arms extended sideways
        draw.line([(cx - 60, cy - 20), (cx + 60, cy - 20)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy + 40), (cx - 40, cy + 80), (cx - 50, cy + 110)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy + 40), (cx + 40, cy + 110)], fill=(255, 200, 0), width=3)
    elif "Tree" in pose_name:
        # One leg bent inward, hands overhead
        draw.line([(cx, cy - 30), (cx - 15, cy - 70)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy - 30), (cx + 15, cy - 70)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy + 40), (cx, cy + 110)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy + 40), (cx - 25, cy + 70), (cx, cy + 70)], fill=(255, 200, 0), width=3)
    else:
        # Default standing pose
        draw.line([(cx - 40, cy), (cx, cy - 30), (cx + 40, cy)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy + 40), (cx - 20, cy + 110)], fill=(255, 200, 0), width=3)
        draw.line([(cx, cy + 40), (cx + 20, cy + 110)], fill=(255, 200, 0), width=3)

    # Footer Quick Instructions
    draw.rectangle([10, 330, 290, 390], fill=(40, 40, 40))
    draw.text((20, 340), "Target Reference Card", fill=(180, 180, 180))

    img.save(os.path.join("images", filename))


if __name__ == "__main__":
    create_images_folder()
    from poses_data import LEVELS

    for level in LEVELS:
        filename = f"{level['id']}.png"
        draw_pose_diagram(
            filename, level["name"], level["id"], level["description"]
        )
        print(f"Generated diagram for Level {level['id']}: {level['name']}")