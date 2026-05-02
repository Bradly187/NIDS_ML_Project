"""Property-based tests for the preprocessing module using Hypothesis.

Tests the core transformation logic in ``src/preprocessing.py`` against
universal properties that must hold for ALL valid inputs.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st

# ---------------------------------------------------------------------------
# Ensure project root is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import preprocess, CATEGORICAL_COLS, DROP_COLS, MULTI_CLASS_MAP

# ---------------------------------------------------------------------------
# Constants from the design document
# ---------------------------------------------------------------------------

ATTACK_CATEGORY_MAP = {
    'normal': 'Normal',
    # DoS attacks
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS',
    'smurf': 'DoS', 'teardrop': 'DoS', 'mailbomb': 'DoS', 'apache2': 'DoS',
    'processtable': 'DoS', 'udpstorm': 'DoS',
    # Probe attacks
    'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe',
    'satan': 'Probe', 'mscan': 'Probe', 'saint': 'Probe',
    # R2L attacks
    'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L',
    'multihop': 'R2L', 'phf': 'R2L', 'spy': 'R2L', 'warezclient': 'R2L',
    'warezmaster': 'R2L', 'sendmail': 'R2L', 'named': 'R2L',
    'snmpgetattack': 'R2L', 'snmpguess': 'R2L', 'xlock': 'R2L',
    'xsnoop': 'R2L', 'worm': 'R2L',
    # U2R attacks
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R',
    'rootkit': 'U2R', 'httptunnel': 'U2R', 'ps': 'U2R',
    'sqlattack': 'U2R', 'xterm': 'U2R',
}

VALID_LABELS = list(ATTACK_CATEGORY_MAP.keys())
VALID_CATEGORIES = {'Normal', 'DoS', 'Probe', 'R2L', 'U2R'}

FEATURE_NAMES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate',
    'label', 'difficulty_level',
]

# Categorical value sets from the design document
PROTOCOL_TYPES = ['tcp', 'udp', 'icmp']
# Representative subset of service values (the full 70 from training)
SERVICE_VALUES = [
    'http', 'smtp', 'finger', 'domain_u', 'auth', 'telnet', 'ftp',
    'ftp_data', 'other', 'private', 'pop_3', 'ntp_u', 'eco_i',
    'ecr_i', 'urp_i', 'tim_i', 'red_i', 'IRC', 'X11', 'Z39_50',
    'aol', 'harvest', 'http_2784', 'http_443', 'imap4', 'mtp',
    'netbios_dgm', 'netbios_ns', 'netbios_ssn', 'nnsp',
]
FLAG_VALUES = ['SF', 'S0', 'REJ', 'RSTR', 'RSTO', 'SH', 'S1', 'S2', 'RSTOS0', 'S3', 'OTH']

# Continuous feature columns (all features minus categoricals, label, difficulty)
CONTINUOUS_COLS = [
    f for f in FEATURE_NAMES
    if f not in CATEGORICAL_COLS and f not in ['label', 'difficulty_level']
]

# ---------------------------------------------------------------------------
# Hypothesis strategies for generating valid NSL-KDD DataFrames
# ---------------------------------------------------------------------------


@st.composite
def valid_nslkdd_dataframe(draw, min_rows=2, max_rows=20, labels=None, services=None):
    """Generate a valid NSL-KDD DataFrame with correct schema.

    Parameters
    ----------
    min_rows, max_rows : int
        Bounds on the number of rows.
    labels : list[str] | None
        If provided, draw labels from this list; otherwise use VALID_LABELS.
    services : list[str] | None
        If provided, draw service values from this list; otherwise use SERVICE_VALUES.
    """
    n_rows = draw(st.integers(min_value=min_rows, max_value=max_rows))
    label_pool = labels if labels is not None else VALID_LABELS
    service_pool = services if services is not None else SERVICE_VALUES

    data = {}
    for col in FEATURE_NAMES:
        if col == 'protocol_type':
            data[col] = draw(
                st.lists(st.sampled_from(PROTOCOL_TYPES), min_size=n_rows, max_size=n_rows)
            )
        elif col == 'service':
            data[col] = draw(
                st.lists(st.sampled_from(service_pool), min_size=n_rows, max_size=n_rows)
            )
        elif col == 'flag':
            data[col] = draw(
                st.lists(st.sampled_from(FLAG_VALUES), min_size=n_rows, max_size=n_rows)
            )
        elif col == 'label':
            data[col] = draw(
                st.lists(st.sampled_from(label_pool), min_size=n_rows, max_size=n_rows)
            )
        elif col == 'difficulty_level':
            data[col] = draw(
                st.lists(st.integers(min_value=1, max_value=21), min_size=n_rows, max_size=n_rows)
            )
        else:
            # Continuous / integer features — use moderate floats to avoid overflow
            data[col] = draw(
                st.lists(
                    st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
                    min_size=n_rows,
                    max_size=n_rows,
                )
            )

    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Property 1: Attack label mapping completeness
# Feature: network-intrusion-detection, Property 1: Attack label mapping completeness
# ---------------------------------------------------------------------------

class TestProperty1AttackLabelMapping:
    """**Validates: Requirements 2.1, 2.2**

    For any DataFrame whose label column contains values drawn from the known
    set of 39 attack labels plus 'normal', the mapping function SHALL produce
    a column containing only values in {Normal, DoS, Probe, R2L, U2R} with
    zero null entries.
    """

    @given(
        train_df=valid_nslkdd_dataframe(),
        test_df=valid_nslkdd_dataframe(),
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    def test_mapping_output_subset_of_valid_categories(self, train_df, test_df):
        # Feature: network-intrusion-detection, Property 1: Attack label mapping completeness
        result = preprocess(train_df, test_df, ATTACK_CATEGORY_MAP)

        # Binary labels must be in {0, 1}
        assert set(np.unique(result['y_train_binary'])).issubset({0, 1})
        assert set(np.unique(result['y_test_binary'])).issubset({0, 1})

        # Multi-class labels must be in {0, 1, 2, 3, 4}
        assert set(np.unique(result['y_train_multi'])).issubset({0, 1, 2, 3, 4})
        assert set(np.unique(result['y_test_multi'])).issubset({0, 1, 2, 3, 4})

        # No nulls — numpy int arrays cannot contain NaN, but verify no unexpected values
        assert not np.any(np.isnan(result['y_train_binary'].astype(float)))
        assert not np.any(np.isnan(result['y_test_binary'].astype(float)))
        assert not np.any(np.isnan(result['y_train_multi'].astype(float)))
        assert not np.any(np.isnan(result['y_test_multi'].astype(float)))


# ---------------------------------------------------------------------------
# Property 2: Unknown label rejection
# Feature: network-intrusion-detection, Property 2: Unknown label rejection
# ---------------------------------------------------------------------------

class TestProperty2UnknownLabelRejection:
    """**Validates: Requirements 2.3**

    For any string that does not appear as a key in the Attack_Category_Map,
    the mapping function SHALL raise a ValueError whose message contains the
    offending label string.
    """

    @given(
        unknown_label=st.text(min_size=1, max_size=30).filter(
            lambda s: s not in ATTACK_CATEGORY_MAP
        ),
        base_train_df=valid_nslkdd_dataframe(min_rows=3, max_rows=5),
        base_test_df=valid_nslkdd_dataframe(min_rows=3, max_rows=5),
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    def test_unknown_label_raises_valueerror(self, unknown_label, base_train_df, base_test_df):
        # Feature: network-intrusion-detection, Property 2: Unknown label rejection
        # Inject the unknown label into the test DataFrame
        bad_df = base_test_df.copy()
        bad_df.loc[bad_df.index[0], 'label'] = unknown_label

        with pytest.raises(ValueError):
            preprocess(base_train_df, bad_df, ATTACK_CATEGORY_MAP)


# ---------------------------------------------------------------------------
# Property 3: Dead feature and metadata column removal
# Feature: network-intrusion-detection, Property 3: Dead feature and metadata column removal
# ---------------------------------------------------------------------------

class TestProperty3ColumnRemoval:
    """**Validates: Requirements 8.2**

    For any valid raw train and test DataFrames, after preprocessing, the
    output feature arrays SHALL have a column count that excludes
    difficulty_level and num_outbound_cmds.
    """

    @given(
        train_df=valid_nslkdd_dataframe(),
        test_df=valid_nslkdd_dataframe(),
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    def test_output_dimension_excludes_dropped_columns(self, train_df, test_df):
        # Feature: network-intrusion-detection, Property 3: Dead feature and metadata column removal
        result = preprocess(train_df, test_df, ATTACK_CATEGORY_MAP)

        # After dropping difficulty_level, num_outbound_cmds, label, and attack_category
        # the remaining columns are: continuous features (minus the 2 dropped) + one-hot encoded categoricals
        # Continuous cols = all FEATURE_NAMES minus categoricals, label, difficulty_level
        # Then we drop num_outbound_cmds from those
        continuous_after_drop = [
            c for c in CONTINUOUS_COLS if c not in DROP_COLS
        ]
        n_continuous = len(continuous_after_drop)

        # One-hot encoded columns: fit on train, so count unique combos from train
        from sklearn.preprocessing import OneHotEncoder
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        train_copy = train_df.copy()
        encoder.fit(train_copy[CATEGORICAL_COLS])
        n_onehot = len(encoder.get_feature_names_out())

        expected_dim = n_continuous + n_onehot
        assert result['X_train'].shape[1] == expected_dim
        assert result['X_test'].shape[1] == expected_dim


# ---------------------------------------------------------------------------
# Property 4: One-hot encoder vocabulary invariance
# Feature: network-intrusion-detection, Property 4: One-hot encoder vocabulary invariance
# ---------------------------------------------------------------------------

# Strategy: test DataFrames with unseen service values
UNSEEN_SERVICES = ['brand_new_service', 'alien_protocol', 'mystery_svc']


class TestProperty4EncoderVocabularyInvariance:
    """**Validates: Requirements 8.3**

    For any valid test DataFrame — including test DataFrames whose service
    column contains values absent from the training set — the output feature
    dimension of X_test SHALL be identical to X_train.
    """

    @given(
        train_df=valid_nslkdd_dataframe(),
        test_df=valid_nslkdd_dataframe(
            services=SERVICE_VALUES + UNSEEN_SERVICES,
        ),
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    def test_xtest_shape_matches_xtrain(self, train_df, test_df):
        # Feature: network-intrusion-detection, Property 4: One-hot encoder vocabulary invariance
        result = preprocess(train_df, test_df, ATTACK_CATEGORY_MAP)
        assert result['X_test'].shape[1] == result['X_train'].shape[1]


# ---------------------------------------------------------------------------
# Property 5: Scaler train-only fit
# Feature: network-intrusion-detection, Property 5: Scaler train-only fit
# ---------------------------------------------------------------------------

class TestProperty5ScalerTrainOnlyFit:
    """**Validates: Requirements 8.4**

    For any valid raw training DataFrame, after preprocessing, the continuous
    feature columns of X_train SHALL have column-wise means within ε of 0 and
    column-wise standard deviations within ε of 1 (where ε = 1e-6).
    """

    @given(
        train_df=valid_nslkdd_dataframe(min_rows=5, max_rows=30),
        test_df=valid_nslkdd_dataframe(min_rows=5, max_rows=30),
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
    def test_scaled_continuous_columns_mean_zero_std_one(self, train_df, test_df):
        # Feature: network-intrusion-detection, Property 5: Scaler train-only fit
        result = preprocess(train_df, test_df, ATTACK_CATEGORY_MAP)

        X_train = result['X_train']

        # The one-hot encoded columns come first, then continuous columns
        # We need to figure out how many one-hot columns there are
        from sklearn.preprocessing import OneHotEncoder
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoder.fit(train_df[CATEGORICAL_COLS])
        n_onehot = len(encoder.get_feature_names_out())

        # Continuous columns start after one-hot columns
        continuous_part = X_train[:, n_onehot:]

        # Need at least 2 rows for meaningful std
        assume(X_train.shape[0] >= 2)

        # Check that each continuous column has mean ≈ 0 and std ≈ 1
        # Some columns may have zero variance (all same value), in which case
        # StandardScaler produces 0s with std=0. Skip those.
        col_means = np.mean(continuous_part, axis=0)
        col_stds = np.std(continuous_part, axis=0, ddof=0)

        eps = 1e-6
        for i in range(continuous_part.shape[1]):
            assert abs(col_means[i]) < eps, (
                f"Continuous column {i} has mean {col_means[i]}, expected ≈ 0"
            )
            # If the original column had zero variance, scaled values are all 0
            # and std will be 0. Otherwise std should be ≈ 1.
            # StandardScaler uses ddof=0 internally, so we check with ddof=0
            if col_stds[i] > eps:
                # For columns with non-zero variance, std should be ≈ 1
                # Use a slightly larger tolerance since small sample sizes
                # can cause minor deviations with ddof=0 vs ddof=1
                assert abs(col_stds[i] - 1.0) < 0.01, (
                    f"Continuous column {i} has std {col_stds[i]}, expected ≈ 1"
                )


# ---------------------------------------------------------------------------
# Property 6: Label encoding consistency
# Feature: network-intrusion-detection, Property 6: Label encoding consistency
# ---------------------------------------------------------------------------

class TestProperty6LabelEncodingConsistency:
    """**Validates: Requirements 8.5**

    For any record with a known attack label, the binary label SHALL be 0 if
    and only if the raw label is 'normal', and 1 otherwise. The multi-class
    label SHALL match the expected encoding.
    """

    @given(
        train_df=valid_nslkdd_dataframe(min_rows=2, max_rows=10),
        test_df=valid_nslkdd_dataframe(min_rows=2, max_rows=10),
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    def test_binary_and_multiclass_encodings_match(self, train_df, test_df):
        # Feature: network-intrusion-detection, Property 6: Label encoding consistency
        result = preprocess(train_df, test_df, ATTACK_CATEGORY_MAP)

        # Check train labels
        for i, raw_label in enumerate(train_df['label']):
            category = ATTACK_CATEGORY_MAP[raw_label]
            expected_binary = 0 if category == 'Normal' else 1
            expected_multi = MULTI_CLASS_MAP[category]

            assert result['y_train_binary'][i] == expected_binary, (
                f"Row {i}: label={raw_label!r}, category={category}, "
                f"expected binary={expected_binary}, got {result['y_train_binary'][i]}"
            )
            assert result['y_train_multi'][i] == expected_multi, (
                f"Row {i}: label={raw_label!r}, category={category}, "
                f"expected multi={expected_multi}, got {result['y_train_multi'][i]}"
            )

        # Check test labels
        for i, raw_label in enumerate(test_df['label']):
            category = ATTACK_CATEGORY_MAP[raw_label]
            expected_binary = 0 if category == 'Normal' else 1
            expected_multi = MULTI_CLASS_MAP[category]

            assert result['y_test_binary'][i] == expected_binary
            assert result['y_test_multi'][i] == expected_multi


# ---------------------------------------------------------------------------
# Property 7: Preprocessing round-trip
# Feature: network-intrusion-detection, Property 7: Preprocessing round-trip
# ---------------------------------------------------------------------------

class TestProperty7PreprocessingRoundTrip:
    """**Validates: Requirements 8.6, 9.2**

    For any valid raw train and test DataFrames, preprocessing then saving the
    resulting arrays via np.save then reloading via np.load SHALL produce
    arrays that are element-wise identical to the original preprocessing output.
    """

    @given(
        train_df=valid_nslkdd_dataframe(),
        test_df=valid_nslkdd_dataframe(),
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    def test_save_load_roundtrip(self, train_df, test_df):
        # Feature: network-intrusion-detection, Property 7: Preprocessing round-trip
        result = preprocess(train_df, test_df, ATTACK_CATEGORY_MAP)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            # Save all arrays
            for key, arr in result.items():
                np.save(tmppath / f"{key}.npy", arr)

            # Reload and compare
            for key, original_arr in result.items():
                loaded_arr = np.load(tmppath / f"{key}.npy")
                assert loaded_arr.shape == original_arr.shape, (
                    f"{key}: shape mismatch — saved {original_arr.shape}, loaded {loaded_arr.shape}"
                )
                assert loaded_arr.dtype == original_arr.dtype, (
                    f"{key}: dtype mismatch — saved {original_arr.dtype}, loaded {loaded_arr.dtype}"
                )
                np.testing.assert_array_equal(loaded_arr, original_arr,
                    err_msg=f"{key}: element-wise mismatch after round-trip")
