from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight


def _reshape_windows(X: np.ndarray) -> np.ndarray:
    return X.reshape(X.shape[0], -1)


def load_npz(npz_path: Path) -> Dict[str, np.ndarray]:
    npz = np.load(npz_path, allow_pickle=True)
    data = {k: npz[k] for k in npz.files}
    npz.close()
    return data


def _prepare_data(npz_path: Path):
    data = load_npz(npz_path)
    X_tr = _reshape_windows(data["X_tr"])
    X_va = _reshape_windows(data["X_va"])
    X_te = _reshape_windows(data["X_te"])
    y_tr = data["y_tr_idx"]
    y_va = data["y_va_idx"]
    y_te = data["y_te_idx"]
    label_names = data["label_names"]
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te), label_names


def _compute_metrics(model, splits):
    results = {}
    for name, X, y in splits:
        y_pred = model.predict(X)
        results[name] = {
            "accuracy": float(accuracy_score(y, y_pred)),
            "f1_macro": float(f1_score(y, y_pred, average="macro")),
            "f1_weighted": float(f1_score(y, y_pred, average="weighted")),
            "report": classification_report(y, y_pred, output_dict=False),
        }
    return results


def run_logreg_baseline(npz_path: Path):
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te), label_names = _prepare_data(npz_path)
    classes = np.unique(y_tr)
    class_weights = compute_class_weight("balanced", classes=classes, y=y_tr)
    class_weight_dict = {cls: w for cls, w in zip(classes, class_weights)}

    clf = LogisticRegression(
        max_iter=200,
        multi_class="multinomial",
        solver="lbfgs",
        class_weight=class_weight_dict,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)
    splits = [
        ("train", X_tr, y_tr),
        ("val", X_va, y_va),
        ("test", X_te, y_te),
    ]
    return _compute_metrics(clf, splits), label_names


def run_randomforest_baseline(npz_path: Path, n_estimators: int = 300, max_depth: int = None):
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te), label_names = _prepare_data(npz_path)
    classes = np.unique(y_tr)
    class_weights = compute_class_weight("balanced", classes=classes, y=y_tr)
    class_weight_dict = {cls: w for cls, w in zip(classes, class_weights)}

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight_dict,
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)
    splits = [
        ("train", X_tr, y_tr),
        ("val", X_va, y_va),
        ("test", X_te, y_te),
    ]
    return _compute_metrics(clf, splits), label_names


__all__ = [
    "run_logreg_baseline",
    "run_randomforest_baseline",
    "load_npz",
]
