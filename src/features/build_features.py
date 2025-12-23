from pathlib import Path
from typing import Dict, List, Tuple, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from ..ingest.io import load_csv_folder
from ..ingest.split import safe_time_split
from ..utils.paths import DATA_PROCESSED
from ..utils.seed import fix_seed
from .scaler import apply_scaler, fit_scaler
from .window import make_windows

DEFAULT_CHANNELS = ["i_a", "i_b", "i_c", "u_a", "u_b", "u_c", "speed", "torque"]


def clip_iqr(df: pd.DataFrame, cols: List[str], k: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        df[c] = df[c].clip(lo, hi)
    return df


def resample_to_10hz(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    # 10Hz 가정: 0.1s 간격으로 리샘플
    df = df.set_index("time")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    numeric_cols = [c for c in cols if c in df.columns]
    df_num = df[numeric_cols].resample("100ms").mean().interpolate("linear")
    label_series = df["label"].resample("100ms").ffill()
    df_res = pd.concat([df_num, label_series], axis=1).reset_index()
    for c in cols:
        if c not in df_res.columns:
            df_res[c] = np.nan
    return df_res[["time"] + cols + ["label"]]


def build_npz(
    raw_dir: Path,
    window_size: int = 100,  # 10초
    step: int = 1,  # 최대 샘플 확보
    channels: Optional[List[str]] = None,
    seed: int = 42,
    scaler_path: Optional[str] = None,
    encoder_path: Optional[str] = None,
    label_strategy: str = "any_positive",
    normal_labels: Optional[Sequence[str]] = None,
) -> str:
    fix_seed(seed)
    df = load_csv_folder(raw_dir)  # time,label 포함

    def _is_valid(col: str) -> bool:
        return (
            col in df.columns
            and pd.api.types.is_numeric_dtype(df[col])
            and df[col].notna().any()
        )

    if channels is None:
        preferred = [c for c in DEFAULT_CHANNELS if _is_valid(c)]
        extras = [
            c
            for c in df.columns
            if c not in {"time", "label"} and _is_valid(c) and c not in preferred
        ]
        channels = preferred + extras
    else:
        channels = [c for c in channels if _is_valid(c)]

    if not channels:
        raise ValueError("전처리에 사용할 유효한 수치형 채널이 없습니다.")

    # 1) IQR 클리핑(아웃라이어)
    df = clip_iqr(df, cols=channels, k=1.5)
    # 2) 10Hz 리샘플
    df = resample_to_10hz(df, cols=channels)

    # 3) 시계열 안전 분할(시간 기반 + 레이블 커버리지 보장)
    tr, va, te = safe_time_split(df, ratios=(0.6, 0.2, 0.2), label_col="label")

    # 4) 윈도우링 (라벨 전략: 기본 any_positive)
    normal_tokens = {
        str(lbl).strip().lower()
        for lbl in (normal_labels or ["F0", "normal", "0", "none", "healthy"])
    }

    def _select_label(window_labels: np.ndarray) -> object:
        if len(window_labels) == 0:
            raise ValueError("Empty label window encountered.")
        # Fast path: all labels identical
        uniques = pd.unique(window_labels)
        if len(uniques) == 1:
            return uniques[0]

        def _is_normal(lbl: object) -> bool:
            return str(lbl).strip().lower() in normal_tokens

        positives = [lbl for lbl in window_labels if not _is_normal(lbl)]
        if label_strategy == "any_positive":
            if positives:
                values, counts = np.unique(np.array(positives, dtype=object), return_counts=True)
                return values[counts.argmax()]
            return window_labels[-1]
        elif label_strategy == "mode":
            values, counts = np.unique(np.array(window_labels, dtype=object), return_counts=True)
            return values[counts.argmax()]
        elif label_strategy == "last":
            return window_labels[-1]
        else:
            raise ValueError(f"Unsupported label_strategy '{label_strategy}'")

    def to_windows(seg: pd.DataFrame):
        X = seg[channels].to_numpy(dtype=np.float32)
        y = seg["label"].to_numpy()
        W = make_windows(X, window_size, step)  # [N,L,C]
        idx = np.arange(len(X))
        W_idx = make_windows(idx[:, None], window_size, step)  # [N,L,1]
        if len(W_idx) == 0:
            return (
                np.empty((0, window_size, len(channels)), dtype=np.float32),
                np.empty((0,), object),
            )
        win_labels = []
        for window_indices in W_idx:
            y_window = y[window_indices[:, 0]]
            win_labels.append(_select_label(y_window))
        y_win = np.array(win_labels, dtype=object)
        return W, y_win

    X_tr, y_tr = to_windows(tr)
    X_va, y_va = to_windows(va)
    X_te, y_te = to_windows(te)

    # 레이블 인코딩(정렬된 고유값 기반)
    all_labels = np.concatenate([y_tr, y_va, y_te]).astype(object)
    label_names = sorted(set(all_labels.tolist()))
    label_to_idx = {label: idx for idx, label in enumerate(label_names)}

    def encode_labels(y: np.ndarray) -> np.ndarray:
        return np.array([label_to_idx[label] for label in y], dtype=np.int64)

    y_tr_idx = encode_labels(y_tr)
    y_va_idx = encode_labels(y_va)
    y_te_idx = encode_labels(y_te)

    # 5) 스케일링 (train으로만 fit)
    scaler_path = scaler_path or (DATA_PROCESSED / "scaler_train.joblib").as_posix()
    sc = fit_scaler(X_tr, scaler_path)
    X_tr_z = apply_scaler(X_tr, sc)
    X_va_z = apply_scaler(X_va, sc)
    X_te_z = apply_scaler(X_te, sc)

    # 6) LabelEncoder 저장
    encoder = LabelEncoder()
    encoder.classes_ = np.array(label_names, dtype=object)
    encoder_path = encoder_path or (DATA_PROCESSED / "label_encoder.joblib").as_posix()
    joblib.dump(encoder, encoder_path)

    # 7) 저장(npz)
    out = DATA_PROCESSED / f"pmsm_win{window_size}_step{step}.npz"
    np.savez_compressed(
        out,
        X_tr=X_tr_z,
        y_tr=y_tr,
        X_va=X_va_z,
        y_va=y_va,
        X_te=X_te_z,
        y_te=y_te,
        y_tr_idx=y_tr_idx,
        y_va_idx=y_va_idx,
        y_te_idx=y_te_idx,
        channels=np.array(channels, dtype=object),
        label_names=np.array(label_names, dtype=object),
        window_size=np.array([window_size]),
        step=np.array([step]),
    )
    return out.as_posix()
