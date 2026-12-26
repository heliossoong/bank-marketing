"""Selected project code. No data loader, training entry point or model artifacts."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx",
           "cons.conf.idx", "euribor3m", "nr.employed"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact",
               "month", "day_of_week", "poutcome"]
FEATURES = ["age", "job", "marital", "education", "default", "housing", "loan", "contact",
            "month", "day_of_week", "campaign", "pdays", "previous", "poutcome",
            "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
EXTRA = ["previously_contacted", "pdays_effective", "campaign_log1p", "previous_log1p"]


class Features(BaseEstimator, TransformerMixin):
    """Pure row-wise, label-free transformations. Never learn from a test set."""
    def __init__(self, enhanced=False):
        self.enhanced = enhanced

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        return self

    def transform(self, X):
        if list(X.columns) != FEATURES:
            raise ValueError("Unexpected input columns")
        out = X.copy()
        for col in NUMERIC:
            out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
        for col in CATEGORICAL:
            out[col] = out[col].fillna("__MISSING__").astype(str)
        if self.enhanced:
            contacted = out.pdays.ne(999) & out.pdays.notna()
            out["previously_contacted"] = contacted.astype(float)
            out["pdays_effective"] = out.pdays.where(contacted, np.nan)
            out["campaign_log1p"] = np.log1p(out.campaign)
            out["previous_log1p"] = np.log1p(out.previous)
        return out


class NativeCategories(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.categories_ = {c: sorted(X[c].dropna().unique().tolist()) for c in CATEGORICAL}
        return self

    def transform(self, X):
        out = X.copy()
        for c, values in self.categories_.items():
            out[c] = pd.Categorical(out[c], categories=values)
        return out


def make_model(spec, seed, threads):
    family, params = spec["family"], spec["params"].copy()
    nums = NUMERIC + (EXTRA if spec["enhanced"] else [])
    steps = [("features", Features(spec["enhanced"]))]
    if family == "catboost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(**params, cat_features=CATEGORICAL, loss_function="Logloss",
                                   random_seed=seed, thread_count=threads, task_type="CPU",
                                   verbose=False, allow_writing_files=False)
    else:
        if spec.get("encoding") == "lgb_native":
            steps.append(("categories", NativeCategories()))
        else:
            numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                ("scale", StandardScaler())]) if family == "logistic" else "passthrough"
            categorical = (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                           if family == "hist" else OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            prep = ColumnTransformer([("num", numeric, nums), ("cat", categorical, CATEGORICAL)],
                                     verbose_feature_names_out=False).set_output(transform="pandas")
            steps.append(("preprocess", prep))
        if family == "logistic":
            model = LogisticRegression(**params, max_iter=3000, solver="lbfgs", random_state=seed)
        elif family == "hist":
            model = HistGradientBoostingClassifier(**params, early_stopping=False,
                         categorical_features=list(range(len(nums), len(nums) + len(CATEGORICAL))),
                         random_state=seed)
        elif family == "lightgbm":
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(**params, objective="binary", random_state=seed, n_jobs=threads,
                                  verbosity=-1, deterministic=True, force_col_wise=True)
        elif family == "xgboost":
            from xgboost import XGBClassifier
            model = XGBClassifier(**params, objective="binary:logistic", eval_metric="logloss",
                                  random_state=seed, n_jobs=threads, tree_method="hist", device="cpu")
        else:
            raise ValueError(f"Unknown family: {family}")
    return Pipeline(steps + [("classifier", model)])


def partitions(X, y, count, seed):
    cv = StratifiedKFold(count, shuffle=True, random_state=seed)
    splits = list(cv.split(X, y))
    fold_ids = np.full(len(y), -1, dtype=int)
    for k, (a, b) in enumerate(splits):
        assert not set(a).intersection(b)
        assert (fold_ids[b] == -1).all()
        fold_ids[b] = k
    assert (fold_ids >= 0).all()
    return splits, fold_ids


def nested_splits(X, y):
    """Map inner positions back to original row positions before indexing."""
    outer, _ = partitions(X, y, 5, 20261110)
    for train, holdout in outer:
        inner, _ = partitions(X.iloc[train], y[train], 3, 20261111)
        yield train, holdout, [(train[a], train[b]) for a, b in inner]


def probabilities(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected finite one-dimensional probabilities in [0,1]")
    return p


def contact_count(p, policy):
    n = len(p)
    if policy["kind"] == "positive_margin":
        return min(15 * n // 100, int((p > 0.25).sum()))
    bp = policy.get("basis_points")
    if policy["kind"] != "top_fraction" or type(bp) is not int or not 0 <= bp <= 1500:
        raise ValueError("Invalid contact policy")
    return bp * n // 10000


def targets(p, policy, row_ids=None):
    p = probabilities(p)
    n = len(p)
    ids = np.arange(n) if row_ids is None else np.asarray(row_ids)
    if ids.shape != (n,) or len(np.unique(ids)) != n:
        raise ValueError("Row IDs must be unique and align with scores")
    order = np.lexsort((ids, -p))
    out = np.zeros(n, dtype=np.int8)
    out[order[:contact_count(p, policy)]] = 1
    return out


def profit(y, action):
    y, action = np.asarray(y), np.asarray(action)
    if y.shape != action.shape or y.ndim != 1:
        raise ValueError("Labels and actions must align")
    if not np.isin(y, [0, 1]).all() or not np.isin(action, [0, 1]).all():
        raise ValueError("Labels and actions must be binary")
    return int(np.sum(action * (80 * y.astype(np.int64) - 20)))


def policy_grid():
    return ([{"kind": "top_fraction", "basis_points": bp} for bp in range(0, 1501, 50)]
            + [{"kind": "positive_margin"}])


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def best_policy(p, y, fold_ids, row_ids):
    """One shared policy across three inner folds. Supply training-side OOF scores."""
    p = probabilities(p)
    if not (p.shape == y.shape == fold_ids.shape == row_ids.shape):
        raise ValueError("Fold data must align")
    if set(fold_ids) != {0, 1, 2} or not np.isin(y, [0, 1]).all() or len(set(row_ids)) != len(p):
        raise ValueError("Expected three folds, binary labels and unique row IDs")
    grids = policy_grid()
    fold_values = [[] for _ in grids]
    contacts = [[] for _ in grids]
    for f in sorted(np.unique(fold_ids)):
        ix = np.flatnonzero(fold_ids == f)
        order = np.lexsort((row_ids[ix], -p[ix]))
        n = len(ix)
        cumulative = np.r_[0, np.cumsum(80 * y[ix][order].astype(np.int64) - 20)]
        scores = p[ix]
        for j, policy in enumerate(grids):
            k = contact_count(scores, policy)
            fold_values[j].append(float(cumulative[k] / n))
            contacts[j].append(k)
    strategies = [{"policy": policy,
                   "total_profit_8000": float(8000 * np.mean(vals)),
                   "std_profit_8000": float(8000 * np.std(vals, ddof=1)),
                   "fold_profit_per_client": vals, "fold_contacts": cnt}
                  for policy, vals, cnt in zip(grids, fold_values, contacts)]
    strategies.sort(key=lambda s: (-s["total_profit_8000"], s["std_profit_8000"],
                                   sum(s["fold_contacts"]), digest(s["policy"])))
    return strategies[0]
