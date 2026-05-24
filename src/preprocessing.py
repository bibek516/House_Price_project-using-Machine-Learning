import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# 1. BASIC EDA
def basic_eda(df):
    print("\n===== BASIC INFO =====")
    print(df.info())

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())

    print("\n===== NUMERICAL SUMMARY =====")
    print(df.describe())

    print("\n===== CATEGORICAL COLUMNS =====")
    cat_cols = df.select_dtypes(include=['object']).columns
    print(cat_cols)

    return cat_cols


# 2. CLEAN DATA
def clean_data(df):
    df = df.drop(columns=["ADDRESS"])

    # Remove outliers
    df = df[df["SQUARE_FT"] < 10000]
    df = df[df["TARGET(PRICE_IN_LACS)"] < 1000]

    # Log transform target
    df["TARGET(PRICE_IN_LACS)"] = np.log1p(df["TARGET(PRICE_IN_LACS)"])

    print("\nAfter cleaning shape:", df.shape)

    return df


# 3. FEATURE ENGINEERING 
def feature_engineering(df):
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans

    # 🔹 Location clustering
    coords = df[["LATITUDE", "LONGITUDE"]]
    kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
    df["LOCATION_CLUSTER"] = kmeans.fit_predict(coords)

    # 🔹 Basic features
    df["TOTAL_ROOMS"] = df["BHK_NO."]
    df["IS_RK"] = df["BHK_OR_RK"].apply(lambda x: 1 if x == "RK" else 0)
    df["IS_NEW"] = df["UNDER_CONSTRUCTION"]

    # 🔹 Advanced features
    df["LOG_SQFT"] = np.log1p(df["SQUARE_FT"])
    df["ROOMS_PER_SQFT"] = df["BHK_NO."] / df["SQUARE_FT"]

    df["LAT_BIN"] = pd.cut(df["LATITUDE"], bins=10, labels=False)
    df["LON_BIN"] = pd.cut(df["LONGITUDE"], bins=10, labels=False)

    df["LOCATION_DENSITY"] = df.groupby("LOCATION_CLUSTER")["LOCATION_CLUSTER"].transform("count")

    # 🔹 Clean
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    #  Remove duplicate/weak features
    df = df.drop(columns=["TOTAL_ROOMS"], errors="ignore")


    df = df.drop(columns=[
    "LAT_BIN",
    "LON_BIN",
    "IS_RK",
    "IS_NEW",
    "IS_UNDER_CONSTRUCTION",
    "ROOMS_PER_SQFT"
], errors="ignore")
    df = df.drop(columns=[
    "POSTED_BY_Owner",
    "RERA"
], errors="ignore")
    
    df = df.drop(columns=[
    "POSTED_BY_Owner",
    "RESALE"
], errors="ignore")

    return df


# 4. SAVE PLOTS
def save_plots(df):
    os.makedirs("outputs/images", exist_ok=True)

    plt.figure()
    sns.histplot(df["TARGET(PRICE_IN_LACS)"], bins=50, kde=True)
    plt.title("Price Distribution")
    plt.savefig("outputs/images/price_distribution.png")
    plt.close()

    plt.figure()
    sns.scatterplot(x=df["SQUARE_FT"], y=df["TARGET(PRICE_IN_LACS)"])
    plt.title("Square Feet vs Price")
    plt.savefig("outputs/images/sqft_vs_price.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.savefig("outputs/images/correlation_heatmap.png")
    plt.close()

    print("\n Plots saved in outputs/images/")


# 5. ENCODING
def encode_features(df):
    df = pd.get_dummies(df, columns=["POSTED_BY", "BHK_OR_RK"], drop_first=True)
    return df


# 6. SCALING
def scale_features(df):
    scaler = StandardScaler()

    X = df.drop(columns=["TARGET(PRICE_IN_LACS)"])
    y = df["TARGET(PRICE_IN_LACS)"]

    feature_names = X.columns

    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, feature_names


# MAIN EXECUTION
if __name__ == "__main__":
    df = pd.read_csv("data/train.csv")

    # Step 1: EDA
    basic_eda(df)

    # Step 2: Cleaning
    df = clean_data(df)

    #  Step 3: Feature Engineering (NEW)
    df = feature_engineering(df)

    # Step 4: Save plots
    save_plots(df)

    # Step 5: Encoding
    df = encode_features(df)

    # Step 6: Scaling
    X, y = scale_features(df)

    print("\nFinal feature shape:", X.shape)
    print("Target shape:", y.shape)
    print("Target max value:", y.max())