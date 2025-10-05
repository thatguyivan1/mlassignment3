
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from collections import Counter


def load_yeast():
    df = pd.read_csv("Data/Processed/yeast_processed.csv")
    X = df.iloc[:, :-1].values
    y = df["class"].values

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    return X, y_encoded, le.classes_


def load_glass():
    df = pd.read_csv("Data/Processed/glass_processed.csv")
    X = df.iloc[:, :-1].values
    y = df["Type"].values.astype(int)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    return X, y_encoded, np.unique(y)


def load_wine_red():
    df = pd.read_csv("Data/Processed/wine_red_processed.csv")
    X = df.iloc[:, :-1].values
    y = df["quality"].values.astype(int)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    return X, y_encoded, np.unique(y)


def print_class_distribution(y, dataset_name):
    counts = Counter(y)
    total = len(y)

    print(f"\n{dataset_name} Class Distribution:")

    for class_idx in sorted(counts.keys()):
        count = counts[class_idx]
        percentage = (count / total) * 100
        print(f"Class {class_idx}: {count:4d} samples ({percentage:5.1f}%)")

    max_count = max(counts.values())
    min_count = min(counts.values())
    print(f"Imbalance ratio: {max_count/min_count:.1f}:1")


if __name__ == "__main__":
    # testing loading all datasets

    X_yeast, y_yeast, _ = load_yeast()
    print_class_distribution(y_yeast, "Yeast")
    X_glass, y_glass, _ = load_glass()
    print_class_distribution(y_glass, "Glass")
    X_wine, y_wine, _ = load_wine_red()
    print_class_distribution(y_wine, "Wine")