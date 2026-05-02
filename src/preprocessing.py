"""Preprocessing module for the Network Intrusion Detection System.

Provides a single `preprocess()` function that transforms raw NSL-KDD
DataFrames into model-ready numpy arrays.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Categorical columns to one-hot encode
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# Columns to drop before feature engineering
DROP_COLS = ["difficulty_level", "num_outbound_cmds"]

# Multi-class label encoding
MULTI_CLASS_MAP = {
    "Normal": 0,
    "DoS": 1,
    "Probe": 2,
    "R2L": 3,
    "U2R": 4,
}


def preprocess(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    attack_map: dict[str, str],
) -> dict[str, np.ndarray]:
    """Preprocess raw NSL-KDD DataFrames into model-ready numpy arrays.

    Steps:
        1. Drop ``difficulty_level`` and ``num_outbound_cmds`` columns.
        2. Map raw labels to 5 attack categories using *attack_map*.
        3. One-hot encode categorical features (protocol_type, service, flag),
           fitting the encoder on train only.
        4. StandardScaler on continuous features, fitting on train only.
        5. Concatenate encoded categoricals + scaled continuous features.
        6. Produce binary labels (0=Normal, 1=Attack) and multi-class labels
           (Normal=0, DoS=1, Probe=2, R2L=3, U2R=4).

    Parameters
    ----------
    train_df : pd.DataFrame
        Raw training DataFrame with 43 columns.
    test_df : pd.DataFrame
        Raw test DataFrame with 43 columns.
    attack_map : dict[str, str]
        Mapping from raw attack label strings to one of the 5 categories.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys: ``X_train``, ``X_test``, ``y_train_binary``,
        ``y_test_binary``, ``y_train_multi``, ``y_test_multi``.

    Raises
    ------
    ValueError
        If either DataFrame is empty or a label is not in *attack_map*.
    KeyError
        If expected columns are missing from the DataFrames.
    TypeError
        If the label column contains non-string values.
    """
    # ------------------------------------------------------------------
    # Error handling (Task 2.1.8)
    # ------------------------------------------------------------------
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        raise TypeError("train_df and test_df must be pandas DataFrames")

    if train_df.empty or test_df.empty:
        raise ValueError("Empty DataFrame")

    # Check required columns exist
    required_cols = set(DROP_COLS) | set(CATEGORICAL_COLS) | {"label"}
    for name, df in [("train_df", train_df), ("test_df", test_df)]:
        missing = required_cols - set(df.columns)
        if missing:
            raise KeyError(f"Missing columns in {name}: {missing}")

    # Validate label column contains strings
    for name, df in [("train_df", train_df), ("test_df", test_df)]:
        if not pd.api.types.is_string_dtype(df["label"]) and not pd.api.types.is_object_dtype(df["label"]):
            raise TypeError(
                f"Label column in {name} must contain string values, "
                f"got {df['label'].dtype}"
            )
        # Check individual values are strings
        non_str = df["label"].apply(lambda x: not isinstance(x, str))
        if non_str.any():
            bad_val = df["label"][non_str].iloc[0]
            raise TypeError(
                f"Label column in {name} contains non-string value: "
                f"{bad_val!r} (type {type(bad_val).__name__})"
            )

    # Work on copies to avoid mutating the originals
    train = train_df.copy()
    test = test_df.copy()

    # ------------------------------------------------------------------
    # Step 1: Drop columns (Task 2.1.1)
    # ------------------------------------------------------------------
    train = train.drop(columns=DROP_COLS)
    test = test.drop(columns=DROP_COLS)

    # ------------------------------------------------------------------
    # Step 2: Map raw labels to 5 attack categories (Task 2.1.2)
    # ------------------------------------------------------------------
    for name, df in [("train", train), ("test", test)]:
        mapped = df["label"].map(attack_map)
        unmapped_mask = mapped.isna()
        if unmapped_mask.any():
            bad_labels = df["label"][unmapped_mask].unique().tolist()
            raise ValueError(
                f"Unknown labels in {name}: {bad_labels}"
            )
        df["attack_category"] = mapped

    # ------------------------------------------------------------------
    # Step 6: Produce binary and multi-class labels (Task 2.1.6)
    # ------------------------------------------------------------------
    y_train_binary = (train["attack_category"] != "Normal").astype(np.int64).values
    y_test_binary = (test["attack_category"] != "Normal").astype(np.int64).values

    y_train_multi = train["attack_category"].map(MULTI_CLASS_MAP).astype(np.int64).values
    y_test_multi = test["attack_category"].map(MULTI_CLASS_MAP).astype(np.int64).values

    # Drop label columns from feature sets
    train = train.drop(columns=["label", "attack_category"])
    test = test.drop(columns=["label", "attack_category"])

    # ------------------------------------------------------------------
    # Step 3: One-hot encode categorical features (Task 2.1.3)
    # ------------------------------------------------------------------
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(train[CATEGORICAL_COLS])

    train_cat_encoded = encoder.transform(train[CATEGORICAL_COLS])
    test_cat_encoded = encoder.transform(test[CATEGORICAL_COLS])

    # ------------------------------------------------------------------
    # Step 4: StandardScaler on continuous features (Task 2.1.4)
    # ------------------------------------------------------------------
    continuous_cols = [
        c for c in train.columns if c not in CATEGORICAL_COLS
    ]

    scaler = StandardScaler()
    scaler.fit(train[continuous_cols])

    train_cont_scaled = scaler.transform(train[continuous_cols])
    test_cont_scaled = scaler.transform(test[continuous_cols])

    # ------------------------------------------------------------------
    # Step 5: Concatenate features (Task 2.1.5)
    # ------------------------------------------------------------------
    X_train = np.concatenate([train_cat_encoded, train_cont_scaled], axis=1)
    X_test = np.concatenate([test_cat_encoded, test_cont_scaled], axis=1)

    # ------------------------------------------------------------------
    # Step 7: Return dict (Task 2.1.7)
    # ------------------------------------------------------------------
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train_binary": y_train_binary,
        "y_test_binary": y_test_binary,
        "y_train_multi": y_train_multi,
        "y_test_multi": y_test_multi,
    }
