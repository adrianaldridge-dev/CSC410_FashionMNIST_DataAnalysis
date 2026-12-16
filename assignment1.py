import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  #Suppress TensorFlow logging (1)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  #Disable oneDNN to avoid AVX/FMA warnings
#Keeps terminal output clean and suppresses tensorflow warnings

#Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from tensorflow.keras.datasets import fashion_mnist

from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    roc_curve,
    auc,
)

#This code takes a long time. Give it a minute or two to run at first.

#Task 1: Use Fashion MNIST Dataset

#Load the Fashion MNIST dataset
(X_train_img, y_train), (X_test_img, y_test) = fashion_mnist.load_data()

#Verifies the image has the correct shape
print("Training image shape:", X_train_img.shape)
print("Testing image shape:", X_test_img.shape)

#Confirm the dataset contains the proper dimensions
if X_train_img.shape == (60000, 28, 28) and X_test_img.shape == (10000, 28, 28):
    print("Dataset contains 60,000 training images and 10,000 test images, each 28 x 28 pixels")
else:
    print("Dataset dimensions do not match expected values")

#Create class name table
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle Boot"
]

#Convert class name table to dataframe
class_table = pd.DataFrame({
    "Label": range(10),
    "Class Name": class_names
})

print("\nFashion-MNIST Class Labels:")
print(class_table.to_string(index=False))

#Randomly select 16 images from the training set
np.random.seed(1)
random_indices = np.random.choice(len(X_train_img), 16, replace=False)

#Create 4x4 grid for the images
fig, axes = plt.subplots(4, 4, figsize=(8, 8))

#Display each randomly selected image
for ax, index in zip(axes.ravel(), random_indices):
    ax.imshow(X_train_img[index], cmap="gray")
    ax.set_title(class_names[y_train[index]])
    ax.axis("off")

#Display figure
plt.suptitle("Random Fashion-MNIST Images")
plt.tight_layout()
plt.show()

#Task 2: Vectorize Images

#Flatten each image into a 784 element vector
X_train = X_train_img.reshape(X_train_img.shape[0], 28 * 28)
X_test = X_test_img.reshape(X_test_img.shape[0], 28 * 28)

#Convert feature vectors to float32
X_train = X_train.astype("float32")
X_test = X_test.astype("float32")

#Verify resulting feature space
print("Training feature space shape:", X_train.shape)
print("Testing feature space shape :", X_test.shape)
print("Training feature data type:", X_train.dtype)
print("Testing feature data type :", X_test.dtype)

# Save feature spaces for submission
np.save("X_train_features.npy", X_train)
np.save("X_test_features.npy", X_test)

np.save("y_train_labels.npy", y_train)
np.save("y_test_labels.npy", y_test)

#Task 3: Build model pipeline

#Create a stratified 10,000 image subset of the training data
X_train_subset, _, y_train_subset, _ = train_test_split(
    X_train,
    y_train,
    train_size=10000,
    stratify=y_train,
    random_state=1
)

#Verify the subset
print("\nSVM training subset shape:", X_train_subset.shape)
print("SVM training labels shape:", y_train_subset.shape)

#Create the preprocessing and SVM pipeline
svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=8, random_state=1)),
    ("svm", SVC(C=10, gamma="scale", random_state=1))
])

#Task 4: Train the model

#Training
#Added print lines to verify it's actually working in the background.
print("Training baseline SVM...")
svm_pipeline.fit(X_train_subset, y_train_subset)
print("Training complete.")

#Predict the classes of the test images
print("\nPredicting test classes...")
y_pred = svm_pipeline.predict(X_test)
print("Prediction complete.")

#Generate confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
#Printing class names alongside the matrix to make it easier to read
print(pd.DataFrame(
    conf_matrix,
    index=class_names,
    columns=class_names
))

# Display confusion matrix as a heatmap
plt.figure(figsize=(10, 8))
plt.imshow(conf_matrix, interpolation="nearest")
plt.title("Fashion-MNIST Confusion Matrix")
plt.colorbar()

plt.xticks(
    np.arange(len(class_names)),
    class_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    np.arange(len(class_names)),
    class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()
plt.show()

#Task 5: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

#Calculate macro-averaged precision and recall
precision_macro = precision_score(
    y_test,
    y_pred,
    average="macro"
)

recall_macro = recall_score(
    y_test,
    y_pred,
    average="macro"
)

#Calculate weighted-averaged precision and recall
precision_weighted = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall_weighted = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

#Print performance score
print("\nPerformance Scores:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision_macro:.4f}")
print(f"Weighted Precision: {precision_weighted:.4f}")
print(f"Macro Recall: {recall_macro:.4f}")
print(f"Weighted Recall: {recall_weighted:.4f}")

#Print classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=class_names
))

#Examine PCA Variance
pca = svm_pipeline.named_steps["pca"]
explained_variance = pca.explained_variance_ratio_
print("\nPCA Explained Variance Ratio:")

for i, variance in enumerate(explained_variance, start=1):
    print(f"Principal Component {i}: {variance:.6f}")

#Calculate total variance
total_variance = explained_variance.sum()

print(f"\nTotal variance explained by 8 components: {total_variance:.6f}")
print(f"Percentage of variance explained: {total_variance * 100:.2f}%")

#Calculate ROC curve
#Convert test labels to binary form for one-vs-rest ROC analysis
y_test_binary = label_binarize(
    y_test,
    classes=np.arange(10)
)

# Get SVM decision scores
y_score = svm_pipeline.decision_function(X_test)

# Calculate ROC curves and AUC for each class
fpr = {}
tpr = {}
roc_auc = {}

for i in range(10):
    fpr[i], tpr[i], _ = roc_curve(
        y_test_binary[:, i],
        y_score[:, i]
    )

    roc_auc[i] = auc(
        fpr[i],
        tpr[i]
    )

# Plot ROC curves
plt.figure(figsize=(10, 8))

for i in range(10):
    plt.plot(
        fpr[i],
        tpr[i],
        label=f"{class_names[i]} (AUC = {roc_auc[i]:.2f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for Fashion-MNIST SVM")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# Precision, Recall, and F1-Score Plot
report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    output_dict=True
)

precision_values = [
    report[class_name]["precision"]
    for class_name in class_names
]

recall_values = [
    report[class_name]["recall"]
    for class_name in class_names
]

f1_values = [
    report[class_name]["f1-score"]
    for class_name in class_names
]

x = np.arange(len(class_names))
width = 0.25

plt.figure(figsize=(12, 7))

plt.bar(
    x - width,
    precision_values,
    width,
    label="Precision"
)

plt.bar(
    x,
    recall_values,
    width,
    label="Recall"
)

plt.bar(
    x + width,
    f1_values,
    width,
    label="F1-score"
)

plt.xlabel("Class")
plt.ylabel("Score")
plt.title("Precision, Recall, and F1-Score by Class")

plt.xticks(
    x,
    class_names,
    rotation=45,
    ha="right"
)

plt.ylim(0, 1)
plt.legend()

plt.tight_layout()
plt.show()