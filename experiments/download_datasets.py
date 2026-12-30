"""Download and cache canonical real UCI Machine Learning Repository imbalanced tabular datasets.

Saves every dataset as a clean processed NPZ file under d:/Research/experiments/data/
along with a manifest.json recording exact shapes, class counts, sources, and URLs.
All subsequent experiments run 100% offline from these cached files.
Fails loudly (non-zero exit code) if any dataset download fails.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.preprocessing import LabelEncoder

DATA_DIR = Path(__file__).resolve().parent / "data"
TIMEOUT = 20


def _get_text(url: str) -> str:
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    return r.text


def _encode_features(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy()
    cat_cols = df.select_dtypes(include=["category", "object", "bool"]).columns.tolist()
    for col in cat_cols:
        df[col] = df[col].astype(str)
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=float)
    df = df.apply(pd.to_numeric, errors="coerce")
    # Preserve NaNs so SimpleImputer(strategy="median") fits strictly on train inside Pipeline.
    return df.astype(np.float32)


def _save_dataset(
    name: str,
    X_df: pd.DataFrame,
    y_raw: pd.Series,
    source: str,
    min_class_keep: int = 1,
) -> dict:
    y_str = y_raw.astype(str).str.strip()
    valid = y_str.notna() & (y_str != "") & (y_str != "nan")
    X_df = X_df.loc[valid].reset_index(drop=True)
    y_str = y_str.loc[valid].reset_index(drop=True)

    counts_raw = y_str.value_counts()
    if min_class_keep > 1:
        keep_classes = counts_raw[counts_raw >= min_class_keep].index
        mask = y_str.isin(keep_classes).to_numpy()
        dropped = {str(k): int(v) for k, v in counts_raw[counts_raw < min_class_keep].items()}
        X_df = X_df.loc[mask].reset_index(drop=True)
        y_str = y_str.loc[mask].reset_index(drop=True)
    else:
        dropped = {}

    le = LabelEncoder()
    y_enc = le.fit_transform(y_str)
    counts = pd.Series(y_enc).value_counts().sort_index()
    min_c = int(counts.min())
    max_c = int(counts.max())

    out_path = DATA_DIR / f"{name}.npz"
    np.savez_compressed(
        out_path,
        X=X_df.to_numpy(dtype=np.float32),
        y=y_enc.astype(np.int64),
        feature_names=np.array(list(X_df.columns), dtype=object),
        class_names=np.array([str(c) for c in le.classes_], dtype=object),
    )
    info = {
        "name": name,
        "source": source,
        "n_samples": int(len(X_df)),
        "n_features": int(X_df.shape[1]),
        "n_classes": int(len(le.classes_)),
        "class_counts": {str(le.classes_[int(k)]): int(v) for k, v in counts.items()},
        "dropped_tiny_classes": dropped,
        "min_class_count": min_c,
        "max_class_count": max_c,
        "imbalance_ratio": round(float(max_c / max(min_c, 1)), 2),
        "n_missing_values": int(X_df.isna().sum().sum()),
        "file": out_path.name,
    }
    drop_note = f" (dropped {dropped})" if dropped else ""
    print(
        f"[OK] {name:20s} n={len(X_df):5d} d={X_df.shape[1]:3d} K={len(le.classes_):2d} "
        f"min={min_c:4d} max={max_c:5d} IR={info['imbalance_ratio']:6.2f}{drop_note}"
    )
    return info


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    errors = []

    loaders = [
        (
            "yeast",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/yeast/yeast.data",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), sep=r"\s+", header=None)),
                (_encode_features(df.iloc[:, 1:-1]), df.iloc[:, -1]),
            )[1],
            5,
        ),
        (
            "ecoli",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli/ecoli.data",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), sep=r"\s+", header=None)),
                (_encode_features(df.iloc[:, 1:-1]), df.iloc[:, -1]),
            )[1],
            10,
        ),
        (
            "glass",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), header=None)),
                (_encode_features(df.iloc[:, 1:-1]), df.iloc[:, -1]),
            )[1],
            1,
        ),
        (
            "wine_quality_red",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), sep=";")),
                (_encode_features(df.iloc[:, :-1]), df.iloc[:, -1]),
            )[1],
            10,
        ),
        (
            "wine_quality_white",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), sep=";")),
                (_encode_features(df.iloc[:, :-1]), df.iloc[:, -1]),
            )[1],
            10,
        ),
        (
            "car",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), header=None)),
                (_encode_features(df.iloc[:, :-1]), df.iloc[:, -1]),
            )[1],
            1,
        ),
        (
            "cmc",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/cmc/cmc.data",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), header=None)),
                (_encode_features(df.iloc[:, :-1]), df.iloc[:, -1]),
            )[1],
            1,
        ),
        (
            "haberman",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/haberman/haberman.data",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), header=None)),
                (_encode_features(df.iloc[:, :-1]), df.iloc[:, -1]),
            )[1],
            1,
        ),
        (
            "balance_scale",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/balance-scale/balance-scale.data",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), header=None)),
                (_encode_features(df.iloc[:, 1:]), df.iloc[:, 0]),
            )[1],
            1,
        ),
        (
            "segment",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/segment/segment.dat",
            lambda txt: (
                (df := pd.read_csv(io.StringIO(txt), sep=r"\s+", header=None)),
                (_encode_features(df.iloc[:, :-1]), df.iloc[:, -1]),
            )[1],
            1,
        ),
    ]

    for name, url, parser, min_keep in loaders:
        try:
            txt = _get_text(url)
            X_df, y_raw = parser(txt)
            manifest.append(_save_dataset(name, X_df, y_raw, url, min_class_keep=min_keep))
        except Exception as e:
            msg = f"{name}: {e}"
            errors.append(msg)
            print(f"[ERR] {msg}", file=sys.stderr)

    try:
        u_tr = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/sat.trn"
        u_te = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/sat.tst"
        df_tr = pd.read_csv(io.StringIO(_get_text(u_tr)), sep=r"\s+", header=None)
        df_te = pd.read_csv(io.StringIO(_get_text(u_te)), sep=r"\s+", header=None)
        df = pd.concat([df_tr, df_te], ignore_index=True)
        manifest.append(
            _save_dataset(
                "satimage",
                _encode_features(df.iloc[:, :-1]),
                df.iloc[:, -1],
                "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/",
            )
        )
    except Exception as e:
        msg = f"satimage: {e}"
        errors.append(msg)
        print(f"[ERR] {msg}", file=sys.stderr)

    bc = load_breast_cancer(as_frame=True)
    manifest.append(_save_dataset("breast_cancer", _encode_features(bc.data), bc.target, "sklearn:breast_cancer"))

    digits = load_digits(as_frame=True)
    manifest.append(_save_dataset("digits", _encode_features(digits.data), digits.target, "sklearn:digits"))

    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {len(manifest)} datasets -> {manifest_path}")

    if errors:
        print(f"ERROR: {len(errors)} dataset download(s) failed.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
