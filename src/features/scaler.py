import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_scaler(X_train: np.ndarray, path: str):
    # X_train: [N, L, C] → 채널별 표준화 위해 C축만 통합
    N, L, C = X_train.shape
    Xflat = X_train.reshape(N * L, C)
    sc = StandardScaler().fit(Xflat)
    joblib.dump(sc, path)
    return sc


def apply_scaler(X: np.ndarray, sc) -> np.ndarray:
    N, L, C = X.shape
    Xflat = X.reshape(N * L, C)
    Zflat = sc.transform(Xflat)
    return Zflat.reshape(N, L, C)
