"""Regenerate processed .npy files with enhanced preprocessing."""
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.preprocessing import preprocess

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
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS",
    "processtable": "DoS", "udpstorm": "DoS",
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "worm": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "httptunnel": "U2R", "ps": "U2R",
    "sqlattack": "U2R", "xterm": "U2R",
}


def main():
    train_df = pd.read_csv("data/raw/KDDTrain+.txt", header=None, names=FEATURE_NAMES)
    test_df = pd.read_csv("data/raw/KDDTest+.txt", header=None, names=FEATURE_NAMES)

    print("Running enhanced preprocessing...")
    print("  - Outlier clipping (IQR x3)")
    print("  - RobustScaler")
    print("  - SMOTE oversampling")
    print("  - Feature selection (top 50 by mutual information)")
    print()

    result = preprocess(
        train_df, test_df, ATTACK_CATEGORY_MAP,
        clip_outliers=True,
        use_robust_scaler=True,
        apply_smote=True,
        feature_selection_k=50,
    )

    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    names = ["X_train", "X_test", "y_train_binary", "y_test_binary", "y_train_multi", "y_test_multi"]
    for name in names:
        np.save(os.path.join(output_dir, f"{name}.npy"), result[name])

    print("--- Saved Array Shapes ---")
    for name in names:
        arr = result[name]
        print(f"  {name}: {arr.shape}  dtype={arr.dtype}")

    print()
    print("--- Class Distribution (Training) ---")
    binary_counts = np.bincount(result["y_train_binary"])
    multi_counts = np.bincount(result["y_train_multi"])
    print(f"  Binary: Normal={binary_counts[0]}, Attack={binary_counts[1]}")
    print(f"  Multi:  {dict(enumerate(multi_counts))}")
    print()
    print("Done! Data saved to data/processed/")


if __name__ == "__main__":
    main()
