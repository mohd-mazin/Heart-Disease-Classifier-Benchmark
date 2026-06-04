"""
Heart Disease Classifier Benchmark

This beginner-friendly Python entrypoint imports separate modules for
loading data, preprocessing, creating models, and evaluating results.
"""

from data_loader import load_heart_disease_dataset
from evaluation import evaluate_cross_validation, evaluate_model
from models import create_models
from preprocessing import build_preprocessing_pipeline
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def main():
    X, y = load_heart_disease_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    preprocessor = build_preprocessing_pipeline()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    models = create_models()

    print("\n--- Model Comparison on Test Set ---")
    for name, model in models:
        evaluate_model(name, model, X_train_processed, X_test_processed, y_train, y_test)

    print("\n--- Cross-Validation Results ---")
    for name, model in models:
        evaluate_cross_validation(name, Pipeline([("preprocessor", preprocessor), ("model", model)]), X, y)

    print(
        "\nSummary: Logistic Regression is usually the most stable model for this dataset,"
        " KNN is flexible but sensitive to scaling, and Decision Tree can overfit without regularisation."
    )


if __name__ == "__main__":
    main()
