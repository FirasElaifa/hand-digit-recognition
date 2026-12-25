# hand-digit-recognition
Recognizes digits 0-9 from hand signs using a webcam, MediaPipe and a Random Forest.

## Setup
1. `pip install -r requirements.txt`
2. Download [hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task) into this folder.
3. `python train.py`
4. `python live.py`

## How it works
The model reads each hand as 0-5, and two hands are added together.

## Results
82/100 correct in a live test with one user.
