import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeRegressor


def train_linear_regression(x_train, y_train):
    """Fit a linear regression model."""
    model = LinearRegression()
    model.fit(x_train, y_train)
    return model


def train_decision_tree(x_train, y_train, max_depth: int = 4):
    """Fit a bounded-depth decision tree regressor."""
    model = DecisionTreeRegressor(
        max_depth=max_depth,
        random_state=42,
    )
    model.fit(x_train, y_train)
    return model


def train_random_forest(x_train, y_train, max_depth: int = 4):
    """Fit a bounded-depth random forest regressor."""
    model = RandomForestRegressor(
        max_depth=max_depth,
        random_state=42,
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test, model_name: str, x_all=None, y_all=None) -> dict:
    """Evaluate a regression model on test data and optional k-fold CV."""
    preds = model.predict(x_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = r2_score(y_test, preds)

    metrics = {
        "model_name": model_name,
        "mae": float(mae),
        "rmse": rmse,
        "r2": float(r2),
    }

    print(f"\n{model_name} Performance:")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.4f}")

    if x_all is not None and y_all is not None and len(x_all) >= 5:
        n_splits = min(5, len(x_all))
        cv = cross_validate(
            model,
            x_all,
            y_all,
            cv=n_splits,
            scoring=("neg_mean_absolute_error", "r2"),
        )
        cv_mae = float(-cv["test_neg_mean_absolute_error"].mean())
        cv_r2 = float(cv["test_r2"].mean())
        metrics["cv_mae"] = cv_mae
        metrics["cv_r2"] = cv_r2
        print(f"{n_splits}-Fold CV MAE: {cv_mae:.2f} | CV R²: {cv_r2:.4f}")

    return metrics
