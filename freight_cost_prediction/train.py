from pathlib import Path
import joblib

try:
    from .data_preprocessing import load_vendor_invoice_data, prepare_features, split_data
    from .model_evaluation import (
        evaluate_model,
        train_decision_tree,
        train_linear_regression,
        train_random_forest,
    )
except ImportError:
    from data_preprocessing import load_vendor_invoice_data, prepare_features, split_data
    from model_evaluation import (
        evaluate_model,
        train_decision_tree,
        train_linear_regression,
        train_random_forest,
    )


def main(db_path: str | Path | None = None, model_dir: str | Path | None = None):
    """Train candidate freight cost models, select lowest MAE, and save artifact."""
    base_dir = Path(__file__).resolve().parents[1]
    resolved_db = Path(db_path) if db_path else base_dir / "data" / "inventory.db"
    resolved_model_dir = Path(model_dir) if model_dir else base_dir / "models"
    resolved_model_dir.mkdir(parents=True, exist_ok=True)

    df = load_vendor_invoice_data(resolved_db)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    candidates = {
        "Linear Regression": train_linear_regression(X_train, y_train),
        "Decision Tree Regression": train_decision_tree(X_train, y_train),
        "Random Forest Regression": train_random_forest(X_train, y_train),
    }

    results = [
        evaluate_model(model, X_test, y_test, name, x_all=X, y_all=y)
        for name, model in candidates.items()
    ]

    best_model_info = min(results, key=lambda x: x["mae"])
    best_model_name = best_model_info["model_name"]
    best_model = candidates[best_model_name]

    model_path = resolved_model_dir / "predict_freight_model.pkl"
    joblib.dump(best_model, model_path)

    print(f"\nBest model saved: {best_model_name}")
    print(f"Model path: {model_path}")
    return best_model_name, model_path


if __name__ == "__main__":
    main()
