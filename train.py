import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from features import shape_features

data = np.loadtxt("data.csv", delimiter=",")
labels = data[:, 0].astype(int)
sessions = data[:, 1]
raw = data[:, 2:]

one = labels <= 5
two = labels >= 6
first = np.array([shape_features(row[:63]) for row in raw])
second = np.array([shape_features(row[63:]) for row in raw[two]])

test = np.zeros(len(data), dtype=bool)
for digit in range(6):
    test |= (labels == digit) & (sessions == sessions[labels == digit].max())

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(first[one & ~test], labels[one & ~test])

pred_one = model.predict(first[test])
pred_two = model.predict(first[two]) + model.predict(second)   # add both hands

truth = np.concatenate([labels[test], labels[two]])
pred = np.concatenate([pred_one, pred_two])
print(f"One hand (0-5):  {accuracy_score(labels[test], pred_one):.1%}")
print(f"Two hands (6-9): {accuracy_score(labels[two], pred_two):.1%}")
print(confusion_matrix(truth, pred, labels=range(11)))

model.fit(first[one], labels[one])
joblib.dump(model, "model.joblib")
print("Saved model.joblib")