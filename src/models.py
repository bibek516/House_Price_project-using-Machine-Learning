import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from xgboost import XGBRegressor


# 1. SPLIT DATA
def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42)


# 2. RANDOM FOREST
def train_random_forest(X_train, X_test, y_train, y_test):
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    preds = rf.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n Random Forest Results:")
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    return rf, preds


# 3. ANN MODEL
def train_ann(X_train, X_test, y_train, y_test):
    model = Sequential([
        Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        Dense(32, activation='relu'),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')

    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)

    preds = model.predict(X_test).flatten()

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n ANN Results:")
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    return model, preds


# 4. XGBOOST MODEL
def train_xgboost(X_train, X_test, y_train, y_test):
    from xgboost import XGBRegressor
    import numpy as np
    from sklearn.metrics import mean_squared_error, r2_score

    xgb = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="reg:squarederror"
    )

    xgb.fit(X_train, y_train)

    preds = xgb.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n XGBoost Results:")
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    return xgb, preds