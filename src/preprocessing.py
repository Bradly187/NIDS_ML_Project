"""Preprocessing module for the Network Intrusion Detection System.

Provides a single `preprocess()` function that transforms raw NSL-KDD
DataFrames into model-ready numpy arrays, with optional enhancements:
- Outlier clipping (IQR-based)
- RobustScaler (outlier-resistant alternative to StandardScaler)
- SMOTE oversampling for class imbalance
- Feature selection via mutual information
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif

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
    *,
    clip_outliers: bool = False,
    outlier_iqr_factor: float = 3.0,
    use_robust_scaler: bool = False,
    apply_smote: bool = False,
    smote_random_state: int = 42,
    feature_selection_k: int | None = None,
) -> dict[str, np.ndarray]:
    """Preprocess raw NSL-KDD DataFrames into model-ready numpy arrays.

    Steps:
        1. Drop ``difficulty_level`` and ``num_outbound_cmds`` columns.
        2. Map raw labels to 5 attack categories using *attack_map*.
        3. (Optional) Clip outliers in continuous features using IQR method.
        4. One-hot encode categorical features (protocol_type, service, flag),
           fitting the encoder on train only.
        5. Scale continuous features (StandardScaler or RobustScaler),
           fitting on train only.
        6. Concatenate encoded categoricals + scaled continuous features.
        7. (Optional) Feature selection via mutual information.
        8. (Optional) SMOTE oversampling on training data.
        9. Produce binary labels (0=Normal, 1=Attack) and multi-class labels
           (Normal=0, DoS=1, Probe=2, R2L=3, U2R=4).

    Parameters
    ----------
    train_df : pd.DataFrame
        Raw training DataFrame with 43 columns.
    test_df : pd.DataFrame
        Raw test DataFrame with 43 columns.
    attack_map : dict[str, str]
        Mapping from raw attack label strings to one of the 5 categories.
    clip_outliers : bool
        If True, clip continuous features at Q3 + iqr_factor * IQR (upper)
        and Q1 - iqr_factor * IQR (lower). Default False.
    outlier_iqr_factor : float
        Multiplier for IQR when clipping outliers. Default 3.0.
    use_robust_scaler : bool
        If True, use RobustScaler instead of StandardScaler. Default False.
    apply_smote : bool
        If True, apply SMOTE oversampling to training data. Default False.
    smote_random_state : int
        Random state for SMOTE reproducibility. Default 42.
    feature_selection_k : int | None
        If set, select top k features using mutual information. Default None
        (no feature selection).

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
    # Error handling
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
    # Step 1: Drop columns
    # ------------------------------------------------------------------
    train = train.drop(columns=DROP_COLS)
    test = test.drop(columns=DROP_COLS)

    # ------------------------------------------------------------------
    # Step 2: Map raw labels to 5 attack categories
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
    # Step 3: Produce binary and multi-class labels
    # ------------------------------------------------------------------
    y_train_binary = (train["attack_category"] != "Normal").astype(np.int64).values
    y_test_binary = (test["attack_category"] != "Normal").astype(np.int64).values

    y_train_multi = train["attack_category"].map(MULTI_CLASS_MAP).astype(np.int64).values
    y_test_multi = test["attack_category"].map(MULTI_CLASS_MAP).astype(np.int64).values

    # Drop label columns from feature sets
    train = train.drop(columns=["label", "attack_category"])
    test = test.drop(columns=["label", "attack_category"])

    # ------------------------------------------------------------------
    # Step 4: Identify continuous columns
    # ------------------------------------------------------------------
    continuous_cols = [
        c for c in train.columns if c not in CATEGORICAL_COLS
    ]

    # ------------------------------------------------------------------
    # Step 5: Outlier clipping (optional)
    # ------------------------------------------------------------------
    if clip_outliers:
        for col in continuous_cols:
            q1 = train[col].quantile(0.25)
            q3 = train[col].quantile(0.75)
            iqr_val = q3 - q1
            lower = q1 - outlier_iqr_factor * iqr_val
            upper = q3 + outlier_iqr_factor * iqr_val
            train[col] = train[col].clip(lower=lower, upper=upper)
            test[col] = test[col].clip(lower=lower, upper=upper)

    # ------------------------------------------------------------------
    # Step 6: One-hot encode categorical features
    # ------------------------------------------------------------------
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(train[CATEGORICAL_COLS])

    train_cat_encoded = encoder.transform(train[CATEGORICAL_COLS])
    test_cat_encoded = encoder.transform(test[CATEGORICAL_COLS])

    # ------------------------------------------------------------------
    # Step 7: Scale continuous features
    # ------------------------------------------------------------------
    if use_robust_scaler:
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()

    scaler.fit(train[continuous_cols])

    train_cont_scaled = scaler.transform(train[continuous_cols])
    test_cont_scaled = scaler.transform(test[continuous_cols])

    # ------------------------------------------------------------------
    # Step 8: Concatenate features
    # ------------------------------------------------------------------
    X_train = np.concatenate([train_cat_encoded, train_cont_scaled], axis=1)
    X_test = np.concatenate([test_cat_encoded, test_cont_scaled], axis=1)

    # ------------------------------------------------------------------
    # Step 9: Feature selection (optional)
    # ------------------------------------------------------------------
    if feature_selection_k is not None:
        selector = SelectKBest(mutual_info_classif, k=feature_selection_k)
        X_train = selector.fit_transform(X_train, y_train_multi)
        X_test = selector.transform(X_test)

    # ------------------------------------------------------------------
    # Step 10: SMOTE oversampling (optional, training data only)
    # ------------------------------------------------------------------
    if apply_smote:
        from imblearn.over_sampling import SMOTE

        # Resample using multi-class labels (handles all 5 classes)
        smote = SMOTE(random_state=smote_random_state)
        X_train, y_train_multi = smote.fit_resample(X_train, y_train_multi)
        # Derive binary labels from resampled multi-class
        y_train_binary = (y_train_multi != 0).astype(np.int64)

    # ------------------------------------------------------------------
    # Return
    # ------------------------------------------------------------------
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train_binary": y_train_binary,
        "y_test_binary": y_test_binary,
        "y_train_multi": y_train_multi,
        "y_test_multi": y_test_multi,
    }
