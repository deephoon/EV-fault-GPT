import numpy as np
import pandas as pd
from typing import Tuple


def time_block_indices(n: int, ratios=(0.6, 0.2, 0.2)):
    i1 = int(n * ratios[0])
    i2 = int(n * (ratios[0] + ratios[1]))
    idx = np.arange(n)
    return idx[:i1], idx[i1:i2], idx[i2:]


def time_block_split(df: pd.DataFrame, ratios=(0.6, 0.2, 0.2)) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("time").reset_index(drop=True)
    n = len(df)
    i_tr, i_va, i_te = time_block_indices(n, ratios)
    return df.iloc[i_tr], df.iloc[i_va], df.iloc[i_te]


def stratified_time_block_split(
    df: pd.DataFrame,
    ratios=(0.6, 0.2, 0.2),
    label_col: str = "label",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("time").reset_index(drop=True)
    segs = []
    for label, grp in df.groupby(label_col, sort=False):
        idx_tr, idx_va, idx_te = time_block_indices(len(grp), ratios)
        segs.append(
            (
                grp.iloc[idx_tr],
                grp.iloc[idx_va],
                grp.iloc[idx_te],
            )
        )
    tr = pd.concat([s[0] for s in segs], ignore_index=True)
    va = pd.concat([s[1] for s in segs], ignore_index=True)
    te = pd.concat([s[2] for s in segs], ignore_index=True)
    return tr, va, te


def safe_time_split(
    df: pd.DataFrame,
    ratios=(0.6, 0.2, 0.2),
    label_col: str = "label",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr, va, te = time_block_split(df, ratios=ratios)
    labels = df[label_col].dropna().astype(str).unique()
    has_all = lambda part: set(part[label_col].dropna().astype(str).unique()) == set(labels)
    if has_all(tr) and has_all(va) and has_all(te):
        return tr, va, te
    return stratified_time_block_split(df, ratios=ratios, label_col=label_col)
