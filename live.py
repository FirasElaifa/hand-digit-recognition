import time
from collections import Counter, deque
import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from features import make_features, shape_features

model = joblib.load("model.joblib")
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)
detector = vision.HandLandmarker.create_from_options(options)
camera = cv2.VideoCapture(0)
history = deque(maxlen=15)

while True:
    ok, frame = camera.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = detector.detect_for_video(image, int(time.monotonic() * 1000))

    count = len(result.hand_landmarks)
    if count:
        features = make_features(result, w, h)
        hands = [shape_features(features[i * 63:(i + 1) * 63]) for i in range(count)]
        history.append(int(model.predict(np.array(hands)).sum()))
        for hand in result.hand_landmarks:
            for p in hand:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)
    else:
        history.clear()

    if history:
        number = Counter(history).most_common(1)[0][0]
        cv2.putText(frame, str(number), (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 6)

    cv2.imshow("Live - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()