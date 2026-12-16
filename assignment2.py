import os

# Set TensorFlow environment variables to reduce logging and disable oneDNN optimizations
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2" 
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Import necessary libraries 
import numpy as np
import pandas as pd
from tensorflow.keras.datasets import fashion_mnist
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# This code takes a while to run due to the size of the dataset and the complexity of the models
# Give the training of the models a few minutes, it took around 5 minutes on my machine
# Define the class names for the Fashion-MNIST dataset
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
    "Ankle Boot",
]

# Function to create a PCA pipeline with a given classifier and number of components
def make_pca_pipeline(classifier, components):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=components, random_state=1)),
        ("classifier", classifier),
    ])

# Function to evaluate a model and return accuracy, precision, recall, and confusion matrix
def evaluate_model(model, X, y):
    predictions = model.predict(X)
    scores = {
        "Accuracy": accuracy_score(y, predictions),
        "Macro Precision": precision_score(y, predictions, average="macro"),
        "Macro Recall": recall_score(y, predictions, average="macro"),
    }
    matrix = confusion_matrix(y, predictions, labels=np.arange(len(class_names)))
    matrix_percent = matrix / matrix.sum(axis=1, keepdims=True) * 100
    return scores, pd.DataFrame(
        matrix_percent,
        index=class_names,
        columns=class_names,
    ).round(2)


# Function to format the scores table for display
def formatted_scores_table(results):
    return pd.DataFrame(results).T.to_string(
        formatters={
            "Accuracy": "{:.4f}".format,
            "Macro Precision": "{:.4f}".format,
            "Macro Recall": "{:.4f}".format,
        }
    )

# Load the Fashion-MNIST dataset and preprocess the images into feature vectors
(X_train_img, y_train), (X_test_img, y_test) = fashion_mnist.load_data()
X_train = X_train_img.reshape(X_train_img.shape[0], 28 * 28).astype("float32")
X_test = X_test_img.reshape(X_test_img.shape[0], 28 * 28).astype("float32")

# Define the main models to be evaluated
main_models = {
    "Logistic Regression - No PCA": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000)),
    ]),
    "Logistic Regression - PCA (8)": make_pca_pipeline(
        LogisticRegression(max_iter=1000), 8
    ),
    "Random Forest - No PCA": RandomForestClassifier(),
    "Random Forest - PCA (8)": make_pca_pipeline(RandomForestClassifier(), 8),
}

# Initialize dictionaries to store main model scores and confusion matrices
main_scores = {}
confusion_matrices = {}

for name, model in main_models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    main_scores[name], confusion_matrices[name] = evaluate_model(
        model, X_test, y_test
    )
    print(f"Finished {name}.")

# Initialize dictionaries to store extra model scores and PCA variances
extra_scores = {}
pca_variances = {
    8: main_models["Logistic Regression - PCA (8)"]
    .named_steps["pca"]
    .explained_variance_ratio_
    .sum()
}

# Evaluate extra models with different PCA configurations
for classifier_name, classifier_factory in [
    ("Logistic Regression", lambda: LogisticRegression(max_iter=1000)),
    ("Random Forest", RandomForestClassifier),
]:
    # Loop over different PCA component configurations for the current classifier
    for components in (4, 12):
        name = f"{classifier_name} - PCA ({components})"
        model = make_pca_pipeline(classifier_factory(), components)
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        extra_scores[name], _ = evaluate_model(model, X_test, y_test)
        if classifier_name == "Logistic Regression":
            pca_variances[components] = (
                model.named_steps["pca"].explained_variance_ratio_.sum()
            )
        print(f"Finished {name}.")

# Print the results of the Fashion-MNIST assignment
print("\nFashion-MNIST Assignment Results")
print(f"Training feature space: {X_train.shape} ({X_train.dtype})")
print(f"Testing feature space:  {X_test.shape} ({X_test.dtype})")

# Print the class labels for the Fashion-MNIST dataset
print("\nFashion-MNIST Class Labels:")
print(pd.DataFrame({
    "Label": range(len(class_names)),
    "Class Name": class_names,
}).to_string(index=False))

# Print the performance scores for the four required models
print("\nPerformance Scores - Four Required Models:")
print(formatted_scores_table(main_scores))

# Print the confusion matrices for the four required models
for name, matrix in confusion_matrices.items():
    print(f"\nPercentage Confusion Matrix - {name}:")
    print(matrix)

# Print the PCA explained variance for the 8-component PCA model
print("\nPCA Explained Variance:")
eight_component_pca = main_models["Logistic Regression - PCA (8)"].named_steps["pca"]
for component, variance in enumerate(eight_component_pca.explained_variance_ratio_, 1):
    print(f"Principal Component {component}: {variance:.6f}")
print(f"Total variance retained by 8 components: {pca_variances[8]:.6f} "
      f"({pca_variances[8] * 100:.2f}%)")

# Print the top 20 feature importances for the Random Forest model without PCA
rf_importances = main_models["Random Forest - No PCA"].feature_importances_
top_pixel_indices = np.argsort(rf_importances)[-20:][::-1]
print("\nTop 20 Random Forest Pixel Importances (without PCA):")
for rank, feature_index in enumerate(top_pixel_indices, 1):
    row, column = divmod(feature_index, 28)
    print(
        f"{rank:2d}. Feature {feature_index:3d} "
        f"(Row {row}, Column {column}) - Importance: {rf_importances[feature_index]:.6f}"
    )

# Print the feature importances for the Random Forest model with PCA (8 components)
rf_pca_importances = (
    main_models["Random Forest - PCA (8)"]
    .named_steps["classifier"]
    .feature_importances_
)
print("\nRandom Forest PCA Component Importances (8 components):")
for component_index in np.argsort(rf_pca_importances)[::-1]:
    print(
        f"Principal Component {component_index + 1}: "
        f"Importance: {rf_pca_importances[component_index]:.6f}"
    )

# Print the effect of PCA on accuracy for the main models
print("\nEffect of PCA on Accuracy:")
for classifier_name in ("Logistic Regression", "Random Forest"):
    no_pca = main_scores[f"{classifier_name} - No PCA"]["Accuracy"]
    with_pca = main_scores[f"{classifier_name} - PCA (8)"]["Accuracy"]
    change = (with_pca - no_pca) * 100
    print(f"{classifier_name}: {change:+.2f} percentage points")

# Print the comparison of Random Forest vs. Logistic Regression accuracy for each PCA configuration
print("\nRandom Forest vs. Logistic Regression Accuracy:")
for suffix in ("No PCA", "PCA (8)"):
    difference = (
        main_scores[f"Random Forest - {suffix}"]["Accuracy"]
        - main_scores[f"Logistic Regression - {suffix}"]["Accuracy"]
    ) * 100
    if difference > 0:
        message = f"{difference:.2f} percentage points higher"
    elif difference < 0:
        message = f"{abs(difference):.2f} percentage points lower"
    else:
        message = "the same"
    print(f"{suffix}: Random Forest accuracy is {message}.")

# Print the comparison of PCA component scores for the main and extra models
component_scores = {
    "Logistic Regression - PCA (4)": extra_scores["Logistic Regression - PCA (4)"],
    "Logistic Regression - PCA (8)": main_scores["Logistic Regression - PCA (8)"],
    "Logistic Regression - PCA (12)": extra_scores["Logistic Regression - PCA (12)"],
    "Random Forest - PCA (4)": extra_scores["Random Forest - PCA (4)"],
    "Random Forest - PCA (8)": main_scores["Random Forest - PCA (8)"],
    "Random Forest - PCA (12)": extra_scores["Random Forest - PCA (12)"],
}
print("\nAdditional PCA Component Comparison:")
print(formatted_scores_table(component_scores))
print("\nTotal PCA Variance Retained:")
for components in (4, 8, 12):
    variance = pca_variances[components]
    print(f"{components} components: {variance:.6f} ({variance * 100:.2f}%)")
