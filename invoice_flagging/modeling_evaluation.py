from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier


def train_logistic_regression(X_train, y_train):
    """Fit a balanced logistic regression baseline."""
    lr = LogisticRegression(random_state=42, class_weight="balanced", max_iter=1000)
    lr.fit(X_train, y_train)
    return lr


def train_decision_tree(X_train, y_train):
    """Fit a balanced decision tree classifier."""
    dt = DecisionTreeClassifier(random_state=42, class_weight="balanced")
    dt.fit(X_train, y_train)
    return dt


def train_random_forest(X_train, y_train):
    """Fit a balanced random forest classifier."""
    rf = RandomForestClassifier(
        random_state=42,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    return rf


def evaluate_classifier(
    model,
    X_test,
    y_test,
    model_name: str,
    X_all=None,
    y_all=None,
) -> dict:
    """Evaluate a classifier on test data and optional stratified 5-fold CV."""
    preds = model.predict(X_test)

    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    report = classification_report(y_test, preds, zero_division=0)

    metrics = {
        "model_name": model_name,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }

    if hasattr(model, "predict_proba") and y_test.nunique() > 1:
        probs = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = float(roc_auc_score(y_test, probs))

    print(f"\n{model_name} Performance")
    print(f"Accuracy : {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1 Score : {f1:.3f}")
    if "roc_auc" in metrics:
        print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")

    if X_all is not None and y_all is not None and y_all.nunique() > 1 and int(y_all.value_counts().min()) >= 5:
        cv = cross_validate(
            model,
            X_all,
            y_all,
            cv=5,
            scoring=("f1", "roc_auc"),
        )
        cv_f1 = float(cv["test_f1"].mean())
        cv_auc = float(cv["test_roc_auc"].mean())
        metrics["cv_f1"] = cv_f1
        metrics["cv_roc_auc"] = cv_auc
        print(f"5-Fold CV F1: {cv_f1:.4f} | CV ROC-AUC: {cv_auc:.4f}")

    print(report)
    return metrics
