import numpy as np


def sliding_index(n_samples: int, win: int, step: int):
    if n_samples < win:
        return np.empty((0, win), dtype=int)
    n = (n_samples - win) // step + 1
    base = np.arange(win)[None, :]
    starts = (np.arange(n) * step)[:, None]
    return base + starts


def make_windows(arr: np.ndarray, win: int, step: int):
    # arr: [T, C]
    idx = sliding_index(len(arr), win, step)
    if len(idx) == 0:
        return np.empty((0, win, arr.shape[1]), dtype=arr.dtype)
    return arr[idx]
