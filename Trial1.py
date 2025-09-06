# ============================
# Brain Tumor Classification
# Logistic Regression & SVC
# ============================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os
import cv2
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import zipfile

# ----------------------------
# Step 1: Dataset extraction
# ----------------------------
zip_path = r"D:\Python\IP Project\archive.zip"   # path to your zip file
extract_path = r"D:\Python\IP Project\archive"   # where to extract

# Extract only if not already extracted
if not os.path.exists(extract_path):
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print("Extraction complete.")
else:
    print("Dataset already extracted.")

# ----------------------------
# Step 2: Find dataset folders
# ----------------------------
classes = {'no_tumor': 0, 'pituitary_tumor': 1}

# Auto-detect root folder containing both class dirs
dataset_root = None
for root, dirs, files in os.walk(extract_path):
    if all(cls in dirs for cls in classes.keys()):
        dataset_root = root
        break

if dataset_root is None:
    raise FileNotFoundError("Could not find 'no_tumor' and 'pituitary_tumor' folders inside extracted data.")

print("Dataset root found at:", dataset_root)

# ----------------------------
# Step 3: Load images
# ----------------------------
X = []
Y = []
for cls in classes:
    pth = os.path.join(dataset_root, cls)
    print("Loading from:", pth)
    for j in os.listdir(pth):
        img = cv2.imread(os.path.join(pth, j), 0)  # grayscale
        if img is not None:
            img = cv2.resize(img, (200, 200))
            X.append(img)
            Y.append(classes[cls])

X = np.array(X)
Y = np.array(Y)

print("Dataset loaded:", X.shape, Y.shape)

# ----------------------------
# Step 4: Flatten images
# ----------------------------
X_updated = X.reshape(len(X), -1)

# ----------------------------
# Step 5: Train-test split
# ----------------------------
xtrain, xtest, ytrain, ytest = train_test_split(
    X_updated, Y, random_state=10, test_size=0.20
)

# ----------------------------
# Step 6: Feature scaling
# ----------------------------
xtrain = xtrain / 255
xtest = xtest / 255

# ----------------------------
# Step 7: Logistic Regression
# ----------------------------
lg = LogisticRegression(C=0.1, max_iter=2000)
lg.fit(xtrain, ytrain)
lg_train_score = lg.score(xtrain, ytrain)
lg_test_score = lg.score(xtest, ytest)

# ----------------------------
# Step 8: SVC
# ----------------------------
sv = SVC()
sv.fit(xtrain, ytrain)
sv_train_score = sv.score(xtrain, ytrain)
sv_test_score = sv.score(xtest, ytest)

# ----------------------------
# Step 9: Results
# ----------------------------
print("\n--- Model Evaluation ---")
print(f"Logistic Regression -> Train: {lg_train_score:.4f}, Test: {lg_test_score:.4f}")
print(f"SVC                 -> Train: {sv_train_score:.4f}, Test: {sv_test_score:.4f}")