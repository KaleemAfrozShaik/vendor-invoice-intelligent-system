from pathlib import Path
import joblib

try:
    from .data_preprocessing import (
        apply_labels,
        load_invoice_data,
        scale_features,
        split_data,
    )
    from .modeling_evaluation import (
        evaluate_classifier,
        train_decision_tree,
        train_logistic_regression,
        train_random_forest,
    )
except ImportError:
    from data_preprocessing import (
        apply_labels,
        load_invoice_data,
        scale_features,
        split_data,
    )
    from modeling_evaluation import (
        evaluate_classifier,
        train_decision_tree,
        train_logistic_regression,
        train_random_forest,
    )


FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "days_po_to_invoice",
    "total_item_quantity",
    "total_item_dollars",
    "avg_receiving_delay",
]

TARGET = "flag_invoice"


def main(db_path: str | Path | None = None, model_dir: str | Path | None = None):
    """Train candidate invoice risk classifiers, select highest F1, and save artifacts."""
    base_dir = Path(__file__).resolve().parents[1]
    resolved_db = Path(db_path) if db_path else base_dir / "data" / "inventory.db"
    resolved_model_dir = Path(model_dir) if model_dir else base_dir / "models"
    resolved_model_dir.mkdir(parents=True, exist_ok=True)

    df = load_invoice_data(resolved_db)
    df = apply_labels(df)

    X_train, X_test, y_train, y_test = split_data(df, FEATURES, TARGET)

    X_train_scaled, X_test_scaled = scale_features(
        X_train, X_test, resolved_model_dir / "scaler.pkl"
    )

    candidates = {
        "Logistic Regression": train_logistic_regression(X_train_scaled, y_train),
        "Decision Tree Classifier": train_decision_tree(X_train_scaled, y_train),
        "Random Forest Classifier": train_random_forest(X_train_scaled, y_train),
    }

    results = [
        evaluate_classifier(
            model,
            X_test_scaled,
            y_test,
            name,
            X_all=X_train_scaled,
            y_all=y_train,
        )
        for name, model in candidates.items()
    ]

    best_info = max(results, key=lambda x: x.get("cv_f1", x["f1"]))
    best_name = best_info["model_name"]
    best_model = candidates[best_name]

    model_path = resolved_model_dir / "predict_flag_invoice.pkl"
    joblib.dump(best_model, model_path)
    score_label = f"CV F1: {best_info['cv_f1']:.4f}" if "cv_f1" in best_info else f"F1: {best_info['f1']:.3f}"
    print(f"\nBest classifier saved: {best_name} ({score_label})")
    return best_name, model_path


if __name__ == "__main__":
    main()
