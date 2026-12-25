import csv
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from features import make_features

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)
detector = vision.HandLandmarker.create_from_options(options)
camera = cv2.VideoCapture(0)

label, count, session, next_time = None, 0, 0, 0
SAMPLES = 100

with open("data.csv", "a", newline="") as file:
    writer = csv.writer(file)
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = detector.detect_for_video(image, int(time.monotonic() * 1000))

        for hand in result.hand_landmarks:
            for p in hand:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)

        text = "Press 0-9 to record, q to quit"
        if label is not None:
            text = f"Digit {label}: {count}/{SAMPLES}"
            needed = 2 if label >= 6 else 1
            # record only after the delay, and only with the right number of hands
            if time.monotonic() >= next_time and len(result.hand_landmarks) == needed:
                writer.writerow([label, session, *make_features(result, w, h)])
                count += 1
                next_time = time.monotonic() + 0.1
            if count >= SAMPLES:
                label = None

        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Collect", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("0") <= key <= ord("9"):
            label, count = key - ord("0"), 0
            session = int(time.time())
            next_time = time.monotonic() + 2      # 2 s to get your hand ready

camera.release()
cv2.destroyAllWindows()