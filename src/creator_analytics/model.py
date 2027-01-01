"""Performance model: predicts how a post will do relative to the creator's typical post.

Target: log(performance_index). Using a relative target means the model learns
*what* makes a post over- or under-perform (format, timing, topic, packaging)
rather than memorising which creator is biggest. The creator's own history enters only
through how earlier posts with similar titles did (see history.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import history
from .history import HISTORY_FEATURES

CATEGORICAL = ["format", "niche", "topic", "language", "time_slot", "title_length_bucket"]
NUMERIC = ["hour", "day_of_week", "title_length", *HISTORY_FEATURES]
BOOLEAN = ["is_weekend", "title_has_number", "title_is_question", "thumbnail_has_face"]
FEATURES = CATEGORICAL + NUMERIC + BOOLEAN


@dataclass
class ModelReport:
    r2: float
    baseline_r2: float
    mae_index: float
    baseline_mae_index: float
    spearman: float
    n_train: int
    n_test: int
    test_start: str
    top_fifth_index: float   # median index of the 20% of test posts the model rated highest
    other_index: float       # and of the other 80%
    importance: pd.DataFrame = field(repr=False)


class PerformanceModel:
    def __init__(self, random_state: int = 7):
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.report: ModelReport | None = None
        self.histories: dict[str, history.ChannelHistory] = {}

    def _build(self) -> Pipeline:
        pre = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5, max_categories=60), CATEGORICAL),
                ("num", "passthrough", NUMERIC + BOOLEAN),
            ],
            sparse_threshold=0.0,
        )
        reg = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=self.random_state,
        )
        return Pipeline([("prep", pre), ("reg", reg)])

    @staticmethod
    def _xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        d = df.dropna(subset=["performance_index"])
        d = d[d["performance_index"] > 0]
        X = d[FEATURES].copy()
        X[BOOLEAN] = X[BOOLEAN].astype(int)
        return X, np.log(d["performance_index"])

    def fit(self, df: pd.DataFrame, test_fraction: float = 0.2) -> ModelReport:
        """Train on the earliest (1 - test_fraction) of posts, evaluate on the latest."""
        df = df.sort_values("published_at")
        past, self.histories = history.build(df)
        df = df.assign(**past)
        split = int(len(df) * (1 - test_fraction))
        train, test = df.iloc[:split], df.iloc[split:]
        X_tr, y_tr = self._xy(train)
        X_te, y_te = self._xy(test)

        self.pipeline = self._build().fit(X_tr, y_tr)
        pred = self.pipeline.predict(X_te)
        base = np.full_like(y_te, y_tr.median(), dtype=float)

        sample = X_te.sample(min(len(X_te), 4000), random_state=self.random_state).index
        imp = permutation_importance(self.pipeline, X_te.loc[sample], y_te.loc[sample], n_repeats=5, random_state=self.random_state, scoring="r2")
        importance = (
            pd.DataFrame({"feature": X_te.columns, "importance": imp.importances_mean})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

        self.report = ModelReport(
            r2=float(r2_score(y_te, pred)),
            baseline_r2=float(r2_score(y_te, base)),
            mae_index=float(mean_absolute_error(np.exp(y_te), np.exp(pred))),
            baseline_mae_index=float(mean_absolute_error(np.exp(y_te), np.exp(base))),
            spearman=float(pd.Series(pred).corr(pd.Series(y_te.values), method="spearman")),
            n_train=len(X_tr),
            n_test=len(X_te),
            test_start=str(test["published_at"].min().date()),
            top_fifth_index=float(np.exp(y_te[pred >= np.quantile(pred, 0.8)].median())),
            other_index=float(np.exp(y_te[pred < np.quantile(pred, 0.8)].median())),
            importance=importance,
        )
        # Refit on all data for idea scoring.
        X_all, y_all = self._xy(df)
        self.pipeline = self._build().fit(X_all, y_all)
        return self.report

    def predict_index(self, drafts: pd.DataFrame) -> np.ndarray:
        """Expected performance index (1.0 = a typical post) for draft posts.

        A draft whose ``creator`` was in the training data is also compared with that creator's past titles.
        """
        if self.pipeline is None:
            raise RuntimeError("Call fit() first.")
        X = drafts.assign(**history.for_drafts(drafts, self.histories))[FEATURES].copy()
        X[BOOLEAN] = X[BOOLEAN].astype(int)
        return np.exp(self.pipeline.predict(X))
