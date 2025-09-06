import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os
import cv2
import zipfile

# ----------------------------
# Step 1: Dataset extraction
# ----------------------------
zip_path = r"D:\Pytho# ============================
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
n\IP Project\archive.zip"   # path to your zip file
extract_path = r"D:\Python\IP Project\archive"   # where to extract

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

# ----------------------------
# Step 10: Hyperparameter Tuning - Logistic Regression
# ----------------------------
print("\nTuning Logistic Regression...")
lg_params = {'C': [0.01, 0.1, 1, 10]}
lg_grid = GridSearchCV(LogisticRegression(max_iter=2000), lg_params, cv=5)
lg_grid.fit(xtrain, ytrain)
print("Best Logistic Regression Params:", lg_grid.best_params_)
print("Best Logistic Regression CV Score:", lg_grid.best_score_)

# ----------------------------
# Step 11: Hyperparameter Tuning - SVC
# ----------------------------
print("\nTuning SVC...")
sv_params = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
sv_grid = GridSearchCV(SVC(), sv_params, cv=5)
sv_grid.fit(xtrain, ytrain)
print("Best SVC Params:", sv_grid.best_params_)
print("Best SVC CV Score:", sv_grid.best_score_)

# ----------------------------
# Step 12: Train best models
# ----------------------------
best_lg = LogisticRegression(**lg_grid.best_params_, max_iter=2000)
best_lg.fit(xtrain, ytrain)
best_sv = SVC(**sv_grid.best_params_)
best_sv.fit(xtrain, ytrain)

# Evaluate best models
print("\n--- Best Models Evaluation ---")
print(f"Best Logistic Regression -> Train: {best_lg.score(xtrain, ytrain):.4f}, Test: {best_lg.score(xtest, ytest):.4f}")
print(f"Best SVC                 -> Train: {best_sv.score(xtrain, ytrain):.4f}, Test: {best_sv.score(xtest, ytest):.4f}")

# ----------------------------
# Step 13: Confusion Matrices
# ----------------------------
y_pred_lg = best_lg.predict(xtest)
y_pred_sv = best_sv.predict(xtest)

cm_lg = confusion_matrix(ytest, y_pred_lg)
cm_sv = confusion_matrix(ytest, y_pred_sv)

disp_lg = ConfusionMatrixDisplay(confusion_matrix=cm_lg, display_labels=classes.keys())
disp_sv = ConfusionMatrixDisplay(confusion_matrix=cm_sv, display_labels=classes.keys())

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
disp_lg.plot(ax=plt.gca())
plt.title("Confusion Matrix - Logistic Regression")

plt.subplot(1,2,2)
disp_sv.plot(ax=plt.gca())
plt.title("Confusion Matrix - SVC")

plt.show()

# ----------------------------
# Step 14: PCA Dimensionality Reduction
# ----------------------------
print("\nApplying PCA...")
pca = PCA(n_components=50)
X_pca = pca.fit_transform(X_updated / 255)

xtrain_pca, xtest_pca, ytrain_pca, ytest_pca = train_test_split(
    X_pca, Y, random_state=10, test_size=0.20
)

# Train Logistic Regression on PCA features
lg_pca = LogisticRegression(C=0.1, max_iter=2000)
lg_pca.fit(xtrain_pca, ytrain_pca)
print(f"Logistic Regression with PCA - Test Accuracy: {lg_pca.score(xtest_pca, ytest_pca):.4f}")

# Train SVC on PCA features
sv_pca = SVC()
sv_pca.fit(xtrain_pca, ytrain_pca)
print(f"SVC with PCA - Test Accuracy: {sv_pca.score(xtest_pca, ytest_pca):.4f}")
