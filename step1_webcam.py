import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam started. Click on the video window, then press 'q' to quit.")

frame_count = 0

while True:
    success, frame = cap.read()
    if not success:
        print("Failed to grab frame.")
        break

    frame_count += 1
    frame = cv2.flip(frame, 1)

    cv2.imshow("Webcam Feed", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print(f"Quit key pressed. Total frames shown: {frame_count}")
        break

cap.release()
cv2.destroyAllWindows()
print("Webcam released, windows closed.")