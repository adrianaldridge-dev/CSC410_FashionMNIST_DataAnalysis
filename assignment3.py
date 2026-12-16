import os

# Set TensorFlow environment variables to reduce logging and disable oneDNN optimizations
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2" 
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Import necessary libraries 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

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

# Function to create a Random Forest classifier with specific hyperparameters
def make_random_forest():
    # n_estimators=200 improves stability; max_depth=20 and min_samples_leaf=2
    # control overfitting; sqrt reduces correlated splits; class_weight is included
    # for the class distribution; oob_score enables OOB estimates.
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        oob_score=True,
        n_jobs=-1,
        random_state=1,
    )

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

# Define the regression and classification models to be evaluated 
main_models = {
    "Logistic Regression - No PCA": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000)),
    ]),
    "Logistic Regression - PCA (8)": make_pca_pipeline(
        LogisticRegression(max_iter=1000), 8
    ),
    "Random Forest - No PCA": make_random_forest(),
    "Random Forest - PCA (8)": make_pca_pipeline(make_random_forest(), 8),
}

# Initialize dictionaries to store main model scores and confusion matrices
main_scores = {}
confusion_matrices = {}

# Train and evaluate the main models
for name, model in main_models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    main_scores[name], confusion_matrices[name] = evaluate_model(
        model, X_test, y_test
    )
    print(f"Finished {name}.")

# Split the full dataset into training, validation, and test sets for ANN evaluation
X_all = np.vstack((X_train, X_test)).astype("float32")
y_all = np.concatenate((y_train, y_test))
X_ann_train, X_ann_temp, y_ann_train, y_ann_temp = train_test_split(
    X_all,
    y_all,
    test_size=0.40,
    random_state=1,
    stratify=y_all,
)
X_ann_validation, X_ann_test, y_ann_validation, y_ann_test = train_test_split(
    X_ann_temp,
    y_ann_temp,
    test_size=0.50,
    random_state=1,
    stratify=y_ann_temp,
)

# MLPClassifier (ANN) models to be evaluated
ann_models = {
    "ANN - No PCA": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=128,
            learning_rate="adaptive",
            learning_rate_init=0.001,
            max_iter=500,
            tol=1e-4,
            n_iter_no_change=20,
            early_stopping=False,
            random_state=1,
        )),
    ]),
    "ANN - PCA (8)": make_pca_pipeline(
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=128,
            learning_rate="adaptive",
            learning_rate_init=0.001,
            max_iter=500,
            tol=1e-4,
            n_iter_no_change=20,
            early_stopping=False,
            random_state=1,
        ),
        8,
    ),
}

# Print the split sizes for the ANN dataset
print(
    f"\nANN split sizes: training={X_ann_train.shape[0]}, "
    f"validation={X_ann_validation.shape[0]}, test={X_ann_test.shape[0]}"
)
# Train and evaluate the ANN models
for name, model in ann_models.items():
    print(f"Training {name}...")
    model.fit(X_ann_train, y_ann_train)
    # The separate validation set is retained and evaluated before the test set.
    validation_predictions = model.predict(X_ann_validation)
    validation_accuracy = accuracy_score(y_ann_validation, validation_predictions)
    print(f"{name} validation accuracy: {validation_accuracy:.4f}")
    main_scores[name], confusion_matrices[name] = evaluate_model(
        model, X_ann_test, y_ann_test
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
    ("Random Forest", make_random_forest),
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

# Evaluate ANN models with different PCA configurations
for components in (4, 12):
    name = f"ANN - PCA ({components})"
    model = make_pca_pipeline(
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=128,
            learning_rate="adaptive",
            learning_rate_init=0.001,
            max_iter=500,
            tol=1e-4,
            n_iter_no_change=20,
            early_stopping=False,
            random_state=1,
        ),
        components,
    )
    print(f"Training {name}...")
    model.fit(X_ann_train, y_ann_train)
    extra_scores[name], _ = evaluate_model(model, X_ann_test, y_ann_test)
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

# Print the performance scores for all six main models
print("\nPerformance Scores - Six Main Models:")
print(formatted_scores_table(main_scores))

# Print the confusion matrices for all six main models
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
rf_importances = (
    main_models["Random Forest - No PCA"].feature_importances_
)
top_pixel_indices = np.argsort(rf_importances)[-20:][::-1]
print("\nTop 20 Random Forest Pixel Importances (without PCA):")
for rank, feature_index in enumerate(top_pixel_indices, 1):
    row, column = divmod(feature_index, 28)
    # Report zero-based image coordinates and one-based display coordinates.
    print(
        f"{rank:2d}. Feature {feature_index:3d} "
        f"(0-based Row {row}, Column {column}; "
        f"1-based Row {row + 1}, Column {column + 1}) "
        f"- Importance: {rf_importances[feature_index]:.6f}"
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

# Out-of-bag error for several forest sizes.
tree_counts = (50, 100, 200, 300)
oob_errors = []
print("\nRandom Forest OOB Error (without PCA):")
for tree_count in tree_counts:
    oob_model = RandomForestClassifier(
        n_estimators=tree_count,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        oob_score=True,
        n_jobs=-1,
        random_state=1,
    )
    print(f"Training RF with {tree_count} trees...")
    oob_model.fit(X_train, y_train)
    oob_error = 1.0 - oob_model.oob_score_
    oob_errors.append(oob_error)
    print(f"{tree_count} trees: OOB error = {oob_error:.6f}")

plt.figure(figsize=(8, 5))
plt.plot(tree_counts, oob_errors, marker="o")
plt.xlabel("Number of Trees")
plt.ylabel("Out-of-Bag Error")
plt.title("Random Forest OOB Error vs. Number of Trees")
plt.grid(True)
plt.tight_layout()
plt.savefig("random_forest_oob_error.png", dpi=150)
print("Saved OOB plot as random_forest_oob_error.png")

# Evaluate Random Forest models with PCA features and report OOB error over the same tree counts.
rf_pca_model = main_models["Random Forest - PCA (8)"].named_steps["classifier"]
print("\nRandom Forest PCA OOB Score:")
print(f"8 principal components: {rf_pca_model.oob_score_:.6f}")

pca_model = main_models["Random Forest - PCA (8)"].named_steps["pca"]
pca_train = pca_model.transform(
    main_models["Random Forest - PCA (8)"].named_steps["scaler"].transform(X_train)
)
print("\nRandom Forest PCA OOB Error vs. Number of Trees:")
pca_oob_errors = []
for tree_count in tree_counts:
    oob_pca_model = RandomForestClassifier(
        n_estimators=tree_count,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        oob_score=True,
        n_jobs=-1,
        random_state=1,
    )
    oob_pca_model.fit(pca_train, y_train)
    oob_error = 1.0 - oob_pca_model.oob_score_
    pca_oob_errors.append(oob_error)
    print(f"{tree_count} trees: OOB error = {oob_error:.6f}")

plt.figure(figsize=(8, 5))
plt.plot(tree_counts, pca_oob_errors, marker="o")
plt.xlabel("Number of Trees")
plt.ylabel("Out-of-Bag Error")
plt.title("PCA Random Forest OOB Error vs. Number of Trees")
plt.grid(True)
plt.tight_layout()
plt.savefig("random_forest_pca_oob_error.png", dpi=150)
print("Saved PCA OOB plot as random_forest_pca_oob_error.png")

# Print the comparison of PCA component scores for the main and extra models
component_scores = {
    "Logistic Regression - PCA (4)": extra_scores["Logistic Regression - PCA (4)"],
    "Logistic Regression - PCA (8)": main_scores["Logistic Regression - PCA (8)"],
    "Logistic Regression - PCA (12)": extra_scores["Logistic Regression - PCA (12)"],
    "Random Forest - PCA (4)": extra_scores["Random Forest - PCA (4)"],
    "Random Forest - PCA (8)": main_scores["Random Forest - PCA (8)"],
    "Random Forest - PCA (12)": extra_scores["Random Forest - PCA (12)"],
    "ANN - PCA (4)": extra_scores["ANN - PCA (4)"],
    "ANN - PCA (8)": main_scores["ANN - PCA (8)"],
    "ANN - PCA (12)": extra_scores["ANN - PCA (12)"],
}
print("\nAdditional PCA Component Comparison:")
print(formatted_scores_table(component_scores))
print("\nTotal PCA Variance Retained:")
for components in (4, 8, 12):
    variance = pca_variances[components]
    print(f"{components} components: {variance:.6f} ({variance * 100:.2f}%)")
