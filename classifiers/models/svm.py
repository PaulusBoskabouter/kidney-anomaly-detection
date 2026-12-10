import json
import time
import joblib
import numpy as np

from classifiers.utils import slide_metrics
from pathlib import Path
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score


class SVMClassifier:
    def __init__(self, model_name: str, results_dir: Path, kernel: str = "rbf", C: float = 1.0,
                 gamma: float = 1.0, degree: int = 3, max_iter: int = 200_000) -> None:
        """
        SVM counterpart of LinNetwork. Outputs go to results_dir / model_name:
        model.joblib, history.json, roc_val.png.

        kernel: 'linear' | 'rbf' | 'poly'. gamma is ignored for linear, degree only used by poly.
        Standardization lives inside the pipeline, so it is fit on train only.
        """
        self.model_name = model_name
        self.config = dict(model_name=model_name, kernel=kernel, C=C, gamma=gamma,
                           degree=degree, max_iter=max_iter)
        self.pipe = make_pipeline(
            StandardScaler(),
            SVC(kernel=kernel, C=C, gamma=gamma, degree=degree, max_iter=max_iter,
                class_weight="balanced", cache_size=1000),
        )
        self.history = {}
        self.results_dir = Path(results_dir) / model_name

    @staticmethod
    def to_arrays(dataset) -> tuple[np.ndarray, np.ndarray]:
        """SlideLoader -> (X, y). Passing a ready (X, y) tuple returns it unchanged."""
        if isinstance(dataset, tuple):
            return dataset
        xs, ys = zip(*(dataset[i] for i in range(len(dataset))))
        return np.stack([x.numpy() for x in xs]), np.array(ys).astype(int)

    def train_model(self, train_set, val_set=None, save: bool = True) -> float | None:
        X_tr, y_tr = self.to_arrays(train_set)

        t0 = time.time()
        self.pipe.fit(X_tr, y_tr)
        fit_seconds = time.time() - t0

        svc = self.pipe[-1]
        n_iter = int(np.max(svc.n_iter_))          # sklearn >= 1.1
        self.history = {
            "train": self._metrics(X_tr, y_tr),
            "fit_seconds": fit_seconds,
            "n_support": int(svc.n_support_.sum()),
            "n_iter": n_iter,
            "hit_max_iter": n_iter >= self.config["max_iter"],
            "n_train": len(y_tr),
        }

        val_auroc = None
        if val_set is not None:
            X_va, y_va = self.to_arrays(val_set)
            self.history["val"] = self._metrics(X_va, y_va)
            val_auroc = self.history["val"]["auroc"]

        if save:
            self.save()
        print(f"[{self.model_name}] {fit_seconds:.1f}s | val auroc: {val_auroc}")
        return val_auroc

    def decision_function(self, X) -> np.ndarray:
        """Signed distance to the margin, higher = more likely abnormal."""
        return self.pipe.decision_function(X)

    def predict_dataset(self, dataset) -> tuple[np.ndarray, np.ndarray]:
        """(scores, labels) for a whole dataset, same return order as LinNetwork.predict_dataset."""
        X, y = self.to_arrays(dataset)
        return self.decision_function(X), y

    def _metrics(self, X, y) -> dict:
        s = self.decision_function(X)
        return {
            "auroc": float(roc_auc_score(y, s)),
            "accuracy": float(((s > 0) == (y > 0.5)).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, s > 0)),
        }

    def test_metrics(self, dataset) -> dict:
        """AUC, overall acc, and per-class acc (normal=0, abnormal=1) at the SVM's own boundary."""
        s, y = self.predict_dataset(dataset)
        return slide_metrics(y, s, thr=0.0)

    def save(self) -> None:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipe, self.results_dir / "model.joblib")
        (self.results_dir / "history.json").write_text(
            json.dumps({"config": self.config, **self.history}, indent=2))

    def load(self, folder: Path) -> None:
        folder = Path(folder)
        self.pipe = joblib.load(folder / "model.joblib")
        data = json.loads((folder / "history.json").read_text())
        self.config = data.pop("config")
        self.history = data
