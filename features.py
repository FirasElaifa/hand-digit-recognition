import numpy as np

def make_features(result, width, height):
    # Sort hands left to right so the order is always the same
    hands = sorted(result.hand_landmarks, key=lambda hand: hand[0].x)
    features = np.zeros(2 * 21 * 3)          # room for 2 hands

    for i, hand in enumerate(hands[:2]):
        points = np.array([[p.x * width, p.y * height, p.z * width] for p in hand])
        points -= points[0]                  # measure from the wrist
        points /= np.linalg.norm(points[:, :2], axis=1).max()   # remove size
        features[i * 63:(i + 1) * 63] = points.flatten()

    return features
def shape_features(hand):
    points = hand.reshape(21, 3)
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    # all 210 point pairs, divided by palm length (wrist to middle knuckle)
    return distances[np.triu_indices(21, 1)] / distances[0, 9]