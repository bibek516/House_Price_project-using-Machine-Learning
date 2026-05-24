import pandas as pd
import numpy as np   

from sklearn.metrics import r2_score

from src.preprocessing import clean_data, feature_engineering, encode_features, scale_features
from src.models import split_data, train_random_forest, train_ann, train_xgboost
from src.evaluate import plot_model_comparison, plot_predictions, plot_feature_importance, plot_residuals
from src.explain import generate_shap_summary

# 1. LOAD
df = pd.read_csv("data/train.csv")

# 2. CLEAN
df = clean_data(df)

# 3. FEATURE ENGINEERING
df = feature_engineering(df)

# 4. ENCODING
df = encode_features(df)

# 5. SCALING (THIS CREATES X, y)
X, y, feature_names = scale_features(df)
# 6. SPLIT (NOW X, y EXIST)
X_train, X_test, y_train, y_test = split_data(X, y)

# 7. TRAIN
rf_model, rf_preds = train_random_forest(X_train, X_test, y_train, y_test)
ann_model, ann_preds = train_ann(X_train, X_test, y_train, y_test)
xgb_model, xgb_preds = train_xgboost(X_train, X_test, y_train, y_test)

import joblib
import os
from sklearn.metrics import mean_absolute_error

os.makedirs("outputs/models", exist_ok=True)
joblib.dump(xgb_model, "outputs/models/xgboost_model.pkl")

print(" Model saved!")

# convert back from log scale
y_test_real = np.expm1(y_test)
xgb_preds_real = np.expm1(xgb_preds)

mae = mean_absolute_error(y_test_real, xgb_preds_real)
print("\n Real-world MAE (in Lacs):", mae)

# 8. EVALUATION
rf_r2 = r2_score(y_test, rf_preds)
ann_r2 = r2_score(y_test, ann_preds)
xgb_r2 = r2_score(y_test, xgb_preds)

print("\nFINAL COMPARISON")
print("RF:", rf_r2)
print("ANN:", ann_r2)
print("XGB:", xgb_r2)

# 9. PLOTS
plot_model_comparison(rf_r2, ann_r2, xgb_r2)
plot_predictions(y_test, rf_preds, "random_forest")
plot_predictions(y_test, ann_preds, "ann")
plot_predictions(y_test, xgb_preds, "xgboost")

plot_residuals(y_test, xgb_preds)
plot_feature_importance(xgb_model, feature_names)
generate_shap_summary(xgb_model, X_test,feature_names)