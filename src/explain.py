import shap
import matplotlib.pyplot as plt
import pandas as pd
import os


def generate_shap_summary(model, X, feature_names):
    os.makedirs("outputs/images", exist_ok=True)

    X_df = pd.DataFrame(X, columns=feature_names)

    explainer = shap.Explainer(model)
    shap_values = explainer(X_df)

    shap.summary_plot(shap_values, X_df, show=False)
    plt.savefig("outputs/images/shap_summary.png", bbox_inches="tight")
    plt.close()

    print(" SHAP summary plot saved!")