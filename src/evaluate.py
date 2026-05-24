import matplotlib.pyplot as plt
import os
import pandas as pd


def plot_model_comparison(rf_r2, ann_r2, xgb_r2):
    os.makedirs("outputs/images", exist_ok=True)

    models = ["Random Forest", "ANN", "XGBoost"]
    scores = [rf_r2, ann_r2, xgb_r2]

    plt.figure()
    plt.bar(models, scores)
    plt.title("Model Comparison (R2 Score)")
    plt.ylabel("R2 Score")
    plt.savefig("outputs/images/model_comparison.png")
    plt.close()

    print(" Model comparison plot saved!")


# =========================
# PREDICTION PLOTS
# =========================
def plot_predictions(y_true, y_pred, model_name):
    os.makedirs("outputs/images", exist_ok=True)

    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(f"{model_name} Predictions")
    plt.savefig(f"outputs/images/{model_name}_predictions.png")
    plt.close()

    print(f" {model_name} prediction plot saved!")


# =========================
# FEATURE IMPORTANCE
# =========================
def plot_feature_importance(model, feature_names):
    os.makedirs("outputs/images", exist_ok=True)

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    print("\nTop 10 Important Features:")
    print(importance.head(10))

    plt.figure(figsize=(10, 6))
    plt.barh(importance["Feature"].head(10), importance["Importance"].head(10))
    plt.gca().invert_yaxis()
    plt.title("Top 10 Feature Importance - XGBoost")
    plt.xlabel("Importance")
    plt.savefig("outputs/images/xgboost_feature_importance.png")
    plt.close()

    print(" Feature importance plot saved!")


# =========================
# RESIDUAL PLOT
# =========================
def plot_residuals(y_true, y_pred):
    os.makedirs("outputs/images", exist_ok=True)

    residuals = y_true - y_pred

    plt.figure()
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, linestyle="--")
    plt.xlabel("Predicted Price")
    plt.ylabel("Residuals")
    plt.title("Residual Plot - XGBoost")
    plt.savefig("outputs/images/residual_plot.png")
    plt.close()

    print(" Residual plot saved!")