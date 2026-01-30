import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ML-EdgeIIoT-dataset.csv")
DATA_TONIOT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "TON_IoT.csv")

def load_edgeiiot(path=DATA_PATH, nrows=None):
    if os.path.exists(path):
        df = pd.read_csv(path, nrows=nrows)
        print(f"[DATA] Loaded {path} shape={df.shape}")
        return df
    else:
        print("[DATA] Dataset not found at", path)
        return None
    

def load_toniot(path=DATA_TONIOT_PATH, nrows=None):
    """
    Load TON_IoT network CSV .
    """
    if os.path.exists(path):
        df = pd.read_csv(path, nrows=nrows)
        print(f"[DATA] Loaded TON_IoT dataset from {path}, shape={df.shape}")
        return df
    else:
        print("[DATA] TON_IoT dataset not found at", path)
        return None

def synthesize_small(n_samples=600, n_features=16, n_classes=2, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n_samples, n_features))
    cols = [f"f{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["Attack_label"] = rng.randint(0, n_classes, size=(n_samples,))
    print(f"[DATA] Synthesized dataset shape {df.shape}")
    return df

def normalize_toniot_labels(df):
    """
    Make TON_IoT labels compatible with our pipeline:
    - Ensure binary column 'Attack_label' exists (0 = normal/benign, 1 = attack)
    - Keep 'type' as attack type if present.
    """
    df = df.copy()

    # If there's a 'label' column like in your sample, make it Attack_label
    if "Attack_label" not in df.columns and "label" in df.columns:
        df.rename(columns={"label": "Attack_label"}, inplace=True)

    # If Attack_label is not numeric, derive from 'type'
    if df["Attack_label"].dtype == object:
        # Conservative mapping: treat 'normal', 'benign', 'background' as 0, rest as 1
        benign_tokens = {"normal", "benign", "background", "normal_traffic", "no_attack"}
        def map_label(v):
            v_str = str(v).strip().lower()
            return 0 if v_str in benign_tokens else 1
        df["Attack_label"] = df["Attack_label"].map(map_label).astype(int)

    # If there is no Attack_label but we have 'type' only (just in case)
    if "Attack_label" not in df.columns and "type" in df.columns:
        benign_tokens = {"normal", "benign", "background", "normal_traffic", "no_attack"}
        def infer_from_type(v):
            v_str = str(v).strip().lower()
            return 0 if v_str in benign_tokens else 1
        df["Attack_label"] = df["type"].map(infer_from_type).astype(int)

    print("[TON_IoT] After label normalization:", df.shape, "Attack_label unique =", df["Attack_label"].unique())
    return df

def preprocess(df, target_col="Attack_label", sample_frac=1.0, random_state=42, dataset="edgeiiot"):
    if df is None:
        print("[PREPROCESS] Received empty DataFrame!")
        return None

    df = df.copy()

    # NEW: dataset-specific normalization
    if dataset == "ton_iot":
        df = normalize_toniot_labels(df)

    df.fillna(0, inplace=True)
    print("[PREPROCESS] After fillna:", df.shape)

    if target_col not in df.columns:
        target_col = df.columns[-1]
    encoders = {}
    for c in df.columns:
        if c == target_col:
            continue
        if df[c].dtype == object or str(df[c].dtype).startswith("category"):
            le = LabelEncoder()
            df[c] = le.fit_transform(df[c].astype(str))
            encoders[c] = le
            print(f"[PREPROCESS] Label-encoded column: {c}")
    X = df.drop(columns=[target_col]).values.astype(np.float32)
    y = df[target_col].astype(int).values
    print("[PREPROCESS] Feature matrix X shape:", X.shape, "Label vector y shape:", y.shape)
    if sample_frac < 1.0:
        idx = np.random.RandomState(random_state).choice(len(X), int(len(X)*sample_frac), replace=False)
        X, y = X[idx], y[idx]
        print(f"[PREPROCESS] After fractional sampling: X.shape={X.shape}, y.shape={y.shape}")
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    print("[PREPROCESS] After scaling: X.shape=", X.shape)
    strat = y if len(np.unique(y))>1 and len(y)>20 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=strat)
    print("[PREPROCESS] Train shapes: X_train", X_train.shape, "y_train", y_train.shape)
    print("[PREPROCESS] Test shapes: X_test", X_test.shape, "y_test", y_test.shape)
    feature_names = list(df.drop(columns=[target_col]).columns)
    return X_train, X_test, y_train, y_test, feature_names, scaler
