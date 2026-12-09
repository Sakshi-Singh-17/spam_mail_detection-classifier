"""Train and activate a Random Forest spam classifier.

Run ``python train_random_forest.py`` to train the model, report held-out
accuracy, and save it to the artifact paths used by the Streamlit app.
"""

import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score

import train_model as training


def main():
    """Train a Random Forest and persist its evaluation and model artifacts."""
    raw_df = training.load_and_inspect(training.DATA_PATH)
    df = training.prepare_data(raw_df)
    X_train, X_test, y_train, y_test = training.split_data(df)
    vectorizer, X_train_tfidf, X_test_tfidf = training.build_tfidf_features(
        X_train, X_test
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=training.RANDOM_STATE,
        n_jobs=-1,
    )
    print("\nTraining Random Forest classifier ...")
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    cv_f1 = cross_val_score(
        model, X_train_tfidf, y_train, cv=5, scoring="f1", n_jobs=-1
    ).mean()

    result = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "cv_f1": round(float(cv_f1), 4),
    }

    # Persist the new classifier in the locations consumed by app.py.
    joblib.dump(model, training.MODEL_PATH)
    joblib.dump(vectorizer, training.VECTOR_PATH)

    # Keep prior model comparisons, when available, and add this model's
    # held-out metrics. The active model is explicitly the Random Forest.
    if training.os.path.exists(training.METRICS_PATH):
        with open(training.METRICS_PATH, encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
    else:
        metrics = {
            "model_results": {},
            "dataset_info": {
                "total": int(len(df)),
                "ham": int((df["label"] == 0).sum()),
                "spam": int((df["label"] == 1).sum()),
                "train": int(len(X_train)),
                "test": int(len(X_test)),
            },
        }

    metrics.setdefault("model_results", {})["Random Forest"] = result
    metrics["best_model_name"] = "Random Forest"
    with open(training.METRICS_PATH, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    # Refresh the confusion matrix so the dashboard matches the active model.
    training.plot_confusion_matrix(y_test, y_pred, "Random Forest")

    print("\nRandom Forest evaluation on the held-out test set")
    print(f"  Accuracy : {result['accuracy']:.4f}")
    print(f"  Precision: {result['precision']:.4f}")
    print(f"  Recall   : {result['recall']:.4f}")
    print(f"  F1 score : {result['f1']:.4f}")
    print(f"  5-fold CV F1: {result['cv_f1']:.4f}")
    print("\nRandom Forest is now the active model for the Streamlit app.")
    print("Run: streamlit run app.py")


if __name__ == "__main__":
    main()
