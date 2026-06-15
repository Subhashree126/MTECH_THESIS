"""
models/rf_classifier.py
------------------------
Random Forest second-stage classifier for the Hybrid HMM + RF IDS.

Takes as input the combined feature vector:
    [Track A CSV features | HMM log-likelihood ratio scores]

Trains two RF models:
    1. Binary RF  — detects NORMAL vs ATTACK (primary IDS output)
    2. Multi-class RF — identifies the specific attack type

Usage:
    from models.rf_classifier import HybridRFClassifier

    clf = HybridRFClassifier()
    clf.fit(X_combined, y_binary, y_multiclass)

    binary_preds = clf.predict_binary(X_test_combined)
    mc_preds     = clf.predict_multiclass(X_test_combined)
"""

import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    RF_N_ESTIMATORS,
    RF_CLASS_WEIGHT,
    RF_RANDOM_STATE,
    RF_N_JOBS,
)


class HybridRFClassifier:
    """
    Two-model Random Forest classifier operating on combined
    Track A + HMM score features.

    Attributes:
        rf_binary     : Binary RF (NORMAL vs ATTACK).
        rf_multiclass : Multi-class RF (specific attack identification).
        feature_names : List of feature column names (set during fit).
        is_fitted     : bool, True after fit() is called.
    """

    def __init__(
        self,
        n_estimators: int = RF_N_ESTIMATORS,
        class_weight: str = RF_CLASS_WEIGHT,
        random_state: int = RF_RANDOM_STATE,
        n_jobs:       int = RF_N_JOBS,
    ):
        self.n_estimators  = n_estimators
        self.class_weight  = class_weight
        self.random_state  = random_state
        self.n_jobs        = n_jobs
        self.rf_binary     = None
        self.rf_multiclass = None
        self.feature_names = []
        self.is_fitted     = False

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(
        self,
        X:            np.ndarray,
        y_binary:     np.ndarray,
        y_multiclass: "pd.Series | np.ndarray",
        feature_names: list[str] | None = None,
        verbose:      bool = True,
    ) -> "HybridRFClassifier":
        """
        Train both RF models on the combined feature matrix.

        Args:
            X:             Combined feature matrix [Track A | HMM scores],
                           shape (n_samples, n_features).
            y_binary:      Binary labels (0=normal, 1=attack), shape (n_samples,).
            y_multiclass:  Multi-class string labels, shape (n_samples,).
            feature_names: Optional list of feature names (for importance analysis).
            verbose:       Print training summary.

        Returns:
            self (for chaining).
        """
        if feature_names is not None:
            self.feature_names = feature_names

        if verbose:
            n_attack = int(y_binary.sum())
            n_normal = int((y_binary == 0).sum())
            print(f"\n  Training Binary RF  | n_train={len(X):,}  "
                  f"attack={n_attack:,}  normal={n_normal:,}  "
                  f"trees={self.n_estimators}")

        self.rf_binary = RandomForestClassifier(
            n_estimators = self.n_estimators,
            class_weight = self.class_weight,
            random_state = self.random_state,
            n_jobs       = self.n_jobs,
        )
        self.rf_binary.fit(X, y_binary)

        if verbose:
            n_classes = len(np.unique(y_multiclass))
            print(f"  Training Multi-class RF | classes={n_classes}  "
                  f"trees={self.n_estimators}")

        self.rf_multiclass = RandomForestClassifier(
            n_estimators = self.n_estimators,
            class_weight = self.class_weight,
            random_state = self.random_state,
            n_jobs       = self.n_jobs,
        )
        self.rf_multiclass.fit(X, y_multiclass)

        self.is_fitted = True

        if verbose:
            print("  Both RF models trained successfully.")

        return self

    def predict_binary(self, X: np.ndarray) -> np.ndarray:
        """
        Binary prediction: 0 = NORMAL, 1 = ATTACK.

        Args:
            X: Combined feature matrix, shape (n_samples, n_features).

        Returns:
            Binary prediction array, shape (n_samples,).
        """
        self._check_fitted()
        return self.rf_binary.predict(X)

    def predict_proba_binary(self, X: np.ndarray) -> np.ndarray:
        """
        Binary attack probability scores (probability of class 1).

        Args:
            X: Combined feature matrix, shape (n_samples, n_features).

        Returns:
            Array of attack probabilities, shape (n_samples,).
        """
        self._check_fitted()
        return self.rf_binary.predict_proba(X)[:, 1]

    def predict_multiclass(self, X: np.ndarray) -> np.ndarray:
        """
        Multi-class prediction: returns specific attack label or NORMAL.

        Args:
            X: Combined feature matrix, shape (n_samples, n_features).

        Returns:
            Array of class label strings, shape (n_samples,).
        """
        self._check_fitted()
        return self.rf_multiclass.predict(X)

    def feature_importances(self, top_n: int = 20) -> pd.DataFrame:
        """
        Return a ranked DataFrame of feature importances from the binary RF.

        Args:
            top_n: Number of top features to return.

        Returns:
            DataFrame with columns ['feature', 'importance'], sorted descending.
        """
        self._check_fitted()

        importances = self.rf_binary.feature_importances_
        names = (
            self.feature_names
            if self.feature_names and len(self.feature_names) == len(importances)
            else [f"feature_{i}" for i in range(len(importances))]
        )

        df = pd.DataFrame({
            "feature":    names,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        return df.head(top_n)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Serialize both RF models to disk using pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"  RF classifier saved => {path}")

    @staticmethod
    def load(path: str) -> "HybridRFClassifier":
        """Load a serialized HybridRFClassifier from disk."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        print(f"  RF classifier loaded from {path}")
        return obj

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before calling predict methods.")
