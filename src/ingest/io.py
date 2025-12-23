import numpy as np
import pandas as pd
from pathlib import Path

from .schema import EXAMPLE_MAPPING, STANDARD_COLUMNS

ASSUMED_FS = 10.0  # Hz
_SAMPLE_PERIOD = 1.0 / ASSUMED_FS if ASSUMED_FS else 0.1


def _rename_columns(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    cols = {c: mapping.get(c, c) for c in df.columns}
    df = df.rename(columns=cols)
    return df


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    # 누락된 표준 컬럼은 생성(NA)하되, time/label이 없으면 에러
    if "time" not in df.columns or "label" not in df.columns:
        raise ValueError("필수 컬럼(time, label)이 없습니다. schema 매핑을 확인하세요.")
    for c in STANDARD_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    ordered = []
    for c in STANDARD_COLUMNS:
        if c not in ordered:
            ordered.append(c)
    for c in df.columns:
        if c not in ordered:
            ordered.append(c)
    return df[ordered]


def _parse_time(col: pd.Series) -> pd.Series:
    # ns/ms/s 등 자동 유추
    s = pd.to_numeric(col, errors="coerce")
    if s.isna().mean() < 0.9:
        # 숫자형 타임스탬프
        rng = s.dropna().quantile([0.0, 0.5, 1.0]).values
        span = rng[-1] - rng[0] if np.isfinite(rng[-1] - rng[0]) else 0.0
        if span > 1e12:  # ns
            t = pd.to_datetime(s, unit="ns")
        elif span > 1e9:  # ms
            t = pd.to_datetime(s, unit="ms")
        else:  # s (기본)
            t = pd.to_datetime(s, unit="s")
    else:
        # 문자열 datetime 파싱
        t = pd.to_datetime(col, errors="coerce")
    return t


def load_csv_folder(folder: Path) -> pd.DataFrame:
    folder = Path(folder)
    files = sorted(
        f
        for f in folder.rglob("*.csv")
        if not f.name.startswith("._")
        and "__MACOSX" not in f.parts
        and "processed_data" not in f.parts
        and "visualizations" not in f.parts
    )
    if not files:
        raise FileNotFoundError(f"CSV가 없습니다: {folder}")
    dfs = []
    time_offset = 0.0
    for f in files:
        df = pd.read_csv(f)
        df = _rename_columns(df, EXAMPLE_MAPPING)
        if "time" not in df.columns:
            # 10Hz 가정으로 의사 타임스탬프 생성
            n = len(df)
            df.insert(0, "time", time_offset + np.arange(n) * _SAMPLE_PERIOD)
            time_offset += n * _SAMPLE_PERIOD
        df = _ensure_columns(df)
        df["time"] = _parse_time(df["time"])
        df["label"] = df["label"].astype(str).str.strip()
        df = df.sort_values("time").reset_index(drop=True)
        dfs.append(df)
    # 세션 구분 없이 시간축으로 이어붙임 (필요 시 'session_id' 추가 가능)
    all_df = pd.concat(dfs, axis=0, ignore_index=True)
    all_df = all_df.dropna(subset=["time"]).reset_index(drop=True)
    return all_df
