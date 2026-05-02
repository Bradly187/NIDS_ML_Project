"""Example-based unit tests for the preprocessing module.

Tests the data loading, attack label mapping, feature properties,
and the preprocess() pipeline from ``src/preprocessing.py``.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import preprocess, CATEGORICAL_COLS, DROP_COLS

# ---------------------------------------------------------------------------
# Constants from the design document
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TRAIN_FILE = DATA_DIR / "KDDTrain+.txt"
TEST_FILE = DATA_DIR / "KDDTest+.txt"
HAS_DATA = TRAIN_FILE.exists() and TEST_FILE.exists()

FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty_level",
]

ATTACK_CATEGORY_MAP = {
    "normal": "Normal",
    # DoS attacks
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS",
    "processtable": "DoS", "udpstorm": "DoS",
    # Probe attacks
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L attacks
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "worm": "R2L",
    # U2R attacks
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "httptunnel": "U2R", "ps": "U2R",
    "sqlattack": "U2R", "xterm": "U2R",
}

EXPECTED_CATEGORIES = {"Normal", "DoS", "Probe", "R2L", "U2R"}


def _load_raw(filepath: Path) -> pd.DataFrame:
    """Load a raw NSL-KDD CSV file with the standard 43-column schema.

    Mirrors the ``load_raw`` function defined in the EDA notebook.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    return pd.read_csv(filepath, header=None, names=FEATURE_NAMES)


def _make_synthetic_df(n_rows: int = 5, labels=None, services=None) -> pd.DataFrame:
    """Build a small synthetic NSL-KDD DataFrame for testing.

    Parameters
    ----------
    n_rows : int
        Number of rows to generate.
    labels : list[str] | None
        Labels to cycle through. Defaults to ``["normal", "neptune"]``.
    services : list[str] | None
        Service values to cycle through. Defaults to ``["http", "smtp"]``.
    """
    if labels is None:
        labels = ["normal", "neptune"]
    if services is None:
        services = ["http", "smtp"]

    data: dict = {}
    for col in FEATURE_NAMES:
        if col == "protocol_type":
            data[col] = ["tcp"] * n_rows
        elif col == "service":
            data[col] = [services[i % len(services)] for i in range(n_rows)]
        elif col == "flag":
            data[col] = ["SF"] * n_rows
        elif col == "label":
            data[col] = [labels[i % len(labels)] for i in range(n_rows)]
        elif col == "difficulty_level":
            data[col] = [10] * n_rows
        else:
            # Continuous / integer features — use simple incrementing values
            data[col] = [float(i + 1) for i in range(n_rows)]
    return pd.DataFrame(data)


# ===================================================================
# 6.2.1 — test_load_train_shape
# ===================================================================

@pytest.mark.skipif(not HAS_DATA, reason="Raw data files not available")
def test_load_train_shape():
    """Train DataFrame has shape (125973, 43)."""
    train_df = _load_raw(TRAIN_FILE)
    assert train_df.shape == (125973, 43), f"Expected (125973, 43), got {train_df.shape}"


# ===================================================================
# 6.2.2 — test_load_test_shape
# ===================================================================

@pytest.mark.skipif(not HAS_DATA, reason="Raw data files not available")
def test_load_test_shape():
    """Test DataFrame has shape (22544, 43)."""
    test_df = _load_raw(TEST_FILE)
    assert test_df.shape == (22544, 43), f"Expected (22544, 43), got {test_df.shape}"


# ===================================================================
# 6.2.3 — test_load_missing_file
# ===================================================================

def test_load_missing_file():
    """FileNotFoundError raised for a missing file."""
    missing = Path("/tmp/nonexistent_kdd_file_12345.txt")
    with pytest.raises(FileNotFoundError):
        _load_raw(missing)


# ===================================================================
# 6.2.4 — test_attack_map_known_labels
# ===================================================================

def test_attack_map_known_labels():
    """All 39 attack labels + 'normal' map to one of the 5 categories."""
    assert len(ATTACK_CATEGORY_MAP) == 40, (
        f"Expected 40 entries in ATTACK_CATEGORY_MAP, got {len(ATTACK_CATEGORY_MAP)}"
    )
    mapped_categories = set(ATTACK_CATEGORY_MAP.values())
    assert mapped_categories == EXPECTED_CATEGORIES, (
        f"Expected categories {EXPECTED_CATEGORIES}, got {mapped_categories}"
    )
    # Every value must be one of the 5 valid categories
    for label, category in ATTACK_CATEGORY_MAP.items():
        assert category in EXPECTED_CATEGORIES, (
            f"Label {label!r} maps to unexpected category {category!r}"
        )


# ===================================================================
# 6.2.5 — test_zero_variance_num_outbound_cmds
# ===================================================================

@pytest.mark.skipif(not HAS_DATA, reason="Raw data files not available")
def test_zero_variance_num_outbound_cmds():
    """`num_outbound_cmds` has zero variance in the training set."""
    train_df = _load_raw(TRAIN_FILE)
    variance = train_df["num_outbound_cmds"].var()
    assert variance == 0.0, (
        f"Expected zero variance for num_outbound_cmds, got {variance}"
    )


# ===================================================================
# 6.2.6 — test_service_mismatch_counts
# ===================================================================

@pytest.mark.skipif(not HAS_DATA, reason="Raw data files not available")
def test_service_mismatch_counts():
    """Train has 70 unique services, test has 64."""
    train_df = _load_raw(TRAIN_FILE)
    test_df = _load_raw(TEST_FILE)
    train_services = train_df["service"].nunique()
    test_services = test_df["service"].nunique()
    assert train_services == 70, (
        f"Expected 70 unique services in train, got {train_services}"
    )
    assert test_services == 64, (
        f"Expected 64 unique services in test, got {test_services}"
    )


# ===================================================================
# 6.2.7 — test_preprocess_output_keys
# ===================================================================

def test_preprocess_output_keys():
    """`preprocess()` returns dict with 6 expected keys."""
    train_df = _make_synthetic_df(n_rows=10)
    test_df = _make_synthetic_df(n_rows=5)

    result = preprocess(train_df, test_df, ATTACK_CATEGORY_MAP)

    expected_keys = {
        "X_train", "X_test",
        "y_train_binary", "y_test_binary",
        "y_train_multi", "y_test_multi",
    }
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"
    assert set(result.keys()) == expected_keys, (
        f"Expected keys {expected_keys}, got {set(result.keys())}"
    )
    # Verify all values are numpy arrays
    for key, arr in result.items():
        assert isinstance(arr, np.ndarray), (
            f"Expected numpy array for key {key!r}, got {type(arr)}"
        )


# ===================================================================
# 6.2.8 — test_saved_npy_files_exist
# ===================================================================

def test_saved_npy_files_exist():
    """All 6 `.npy` files exist after preprocessing and saving."""
    train_df = _make_synthetic_df(n_rows=10)
    test_df = _make_synthetic_df(n_rows=5)

    result = preprocess(train_df, test_df, ATTACK_CATEGORY_MAP)

    expected_files = [
        "X_train.npy", "X_test.npy",
        "y_train_binary.npy", "y_test_binary.npy",
        "y_train_multi.npy", "y_test_multi.npy",
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        for key, arr in result.items():
            np.save(out_dir / f"{key}.npy", arr)

        for fname in expected_files:
            fpath = out_dir / fname
            assert fpath.exists(), f"Expected file {fname} not found in output directory"
            # Verify the file can be loaded back
            loaded = np.load(fpath)
            key = fname.replace(".npy", "")
            np.testing.assert_array_equal(loaded, result[key])
