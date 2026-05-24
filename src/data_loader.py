import pandas as pd

def load_data():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    return train, test

if __name__ == "__main__":
    train, test = load_data()
    
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    print("\nColumns:\n", train.columns)