"""Model definitions shared by training, experiments and prediction.

All models take the raw cleaned columns (features.FEATURES) and predict the asking price in
JOD. Internally they work on log(price), so errors are relative and estimates stay positive.
Engineered features are added by the first pipeline step, so the saved model is the whole
preprocessing + model chain.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder
from sklearn.linear_model import Ridge

from features import CATEGORICAL, NUMERIC, add_features

SEED = 42
LOW_CARD = [c for c in CATEGORICAL if c not in ("make", "model")]
NUM_V1 = NUMERIC + ["mileage_200k_plus"]

# v2 Ridge: one-hot categories + combinations, numeric extras, and per-group depreciation slopes.
RIDGE_CATS = CATEGORICAL + ["make_fuel", "model_fuel", "fuel_agebin"]
RIDGE_NUMS = NUM_V1 + ["log_km", "km_per_year", "age_x_logkm", "collection_year"]
RIDGE_SLOPES = [("make", "age"), ("model", "age"), ("fuel_type", "age"), ("body_type", "age")]
TREE_HIGH = ["make", "model", "model_fuel"]          # target-encoded inside each fit
TREE_NUMS = NUM_V1 + ["log_km", "km_per_year", "collection_year"]


class GroupSlopes(BaseEstimator, TransformerMixin):
    """One column per (category value, numeric) pair: indicator x standardised numeric.

    With Ridge this gives every make / model / fuel / body type its own depreciation slope,
    shrunk towards the shared slope when a group has little data.
    """

    def __init__(self, pairs=(), min_frequency=2):
        self.pairs = pairs
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        self.encoders_, self.stats_ = {}, {}
        for cat, num in self.pairs:
            enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=self.min_frequency)
            self.encoders_[(cat, num)] = enc.fit(X[[cat]])
            v = X[num].astype(float)
            self.stats_[(cat, num)] = (float(v.mean()), float(v.std()) + 1e-9)
        return self

    def transform(self, X):
        blocks = []
        for cat, num in self.pairs:
            mu, sd = self.stats_[(cat, num)]
            z = ((X[num].astype(float) - mu) / sd).to_numpy()
            blocks.append(sp.csr_matrix(self.encoders_[(cat, num)].transform(X[[cat]]).multiply(z[:, None])))
        return sp.hstack(blocks).tocsr()

    def get_feature_names_out(self, input_features=None):
        names = []
        for cat, num in self.pairs:
            for c in self.encoders_[(cat, num)].get_feature_names_out([cat]):
                names.append(f"{c}*{num}")
        return np.array(names, dtype=object)


def engineered():
    return FunctionTransformer(add_features, validate=False)


def log_target(model):
    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)


def ridge_v1():
    """The original DriveMyCar model (Ridge on log price, original features), kept as baseline."""
    pre = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3), CATEGORICAL),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_V1),
    ])
    return log_target(make_pipeline(pre, Ridge(alpha=1.0)))


def gbm_v1(**kw):
    """The original pipeline's gradient boosting on the original features (used by its filter)."""
    params = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=15,
                  l2_regularization=1.0, random_state=SEED)
    params.update(kw)
    pre = ColumnTransformer([
        ("target", TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=SEED)),
         ["make", "model"]),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                   encoded_missing_value=np.nan), LOW_CARD),
        ("numeric", "passthrough", NUM_V1),
    ])
    cat = list(range(2, 2 + len(LOW_CARD)))
    return log_target(make_pipeline(pre, HistGradientBoostingRegressor(categorical_features=cat, **params)))


def ridge_v2(alpha=1.5):
    pre = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), RIDGE_CATS),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), RIDGE_NUMS),
        ("slopes", GroupSlopes(RIDGE_SLOPES, min_frequency=2), ["make", "model", "fuel_type", "body_type", "age"]),
    ])
    return log_target(make_pipeline(engineered(), pre, Ridge(alpha=alpha)))


def _tree_pre(impute):
    num = SimpleImputer(strategy="median") if impute else "passthrough"
    missing = -1 if impute else np.nan
    return ColumnTransformer([
        ("target", TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=SEED)), TREE_HIGH),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=missing,
                                   encoded_missing_value=missing), LOW_CARD),
        ("numeric", num, TREE_NUMS),
    ])


def random_forest(n_estimators=150, min_samples_leaf=2, max_features=0.7):
    rf = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                               max_features=max_features, n_jobs=-1, random_state=SEED)
    return log_target(make_pipeline(engineered(), _tree_pre(True), rf))


def extra_trees(n_estimators=300, min_samples_leaf=1, max_features=0.7):
    et = ExtraTreesRegressor(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                             max_features=max_features, n_jobs=-1, random_state=SEED)
    return log_target(make_pipeline(engineered(), _tree_pre(True), et))


def gradient_boosting(**kw):
    params = dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=10,
                  l2_regularization=10.0, max_features=0.5, random_state=SEED)
    params.update(kw)
    cat = list(range(len(TREE_HIGH), len(TREE_HIGH) + len(LOW_CARD)))
    return log_target(make_pipeline(engineered(), _tree_pre(False),
                                    HistGradientBoostingRegressor(categorical_features=cat, **params)))


class LogBlend(BaseEstimator, RegressorMixin):
    """Weighted geometric mean of member models (a weighted average in log-price space)."""

    def __init__(self, members=None, weights=None):
        self.members = members
        self.weights = weights

    def fit(self, X, y):
        self.members_ = {name: clone(m).fit(X, y) for name, m in self.members.items()}
        return self

    def predict_log_parts(self, X):
        return {name: np.log(m.predict(X)) for name, m in self.members_.items()}

    def predict(self, X):
        parts = self.predict_log_parts(X)
        return np.exp(sum(self.weights[n] * parts[n] for n in parts))


class MonotoneInMileage(BaseEstimator, RegressorMixin):
    """Wraps a fitted model so the estimate never rises with mileage.

    Asking prices are noisy, and the learned mileage effect can wiggle (a forest is a step
    function). For each car this also prices the same car at every higher mileage band, and at
    200,000+ km, and returns the highest of those prices: so 0 km is never priced below 50,000 km.
    Training is unchanged; only predict() differs.
    """

    BANDS = [b * 10_000 + 9_999 for b in range(20)]          # the data's 10,000 km bands

    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y):
        self.model_ = clone(self.model).fit(X, y)
        return self

    def predict(self, X):
        X = X.reset_index(drop=True)
        best = self.model_.predict(X)
        under = X["mileage_200k_plus"].to_numpy() == 0
        if not under.any():
            return best
        rows = X[under]
        km = rows["mileage"].astype(float).to_numpy()
        variants = []
        for band in self.BANDS:
            v = rows.copy()
            v["mileage"] = np.maximum(km, band)
            variants.append(v)
        v = rows.copy()
        v["mileage"], v["mileage_200k_plus"] = 230_000.0, 1
        variants.append(v)
        preds = self.model_.predict(pd.concat(variants, ignore_index=True)).reshape(len(variants), -1)
        best[under] = np.maximum(best[under], preds.max(axis=0))
        return best

    @property
    def inner_(self):
        return self.model_


BLEND_WEIGHTS = {"ridge": 0.7, "forest": 0.3}


def blend():
    return LogBlend({"ridge": ridge_v2(), "forest": random_forest()}, dict(BLEND_WEIGHTS))


def candidates():
    """Every model compared in train.py (all chosen settings come from experiments.py)."""
    return {
        "Median baseline": DummyRegressor(strategy="median"),
        "Original Ridge (v1)": ridge_v1(),
        "Ridge v2 (depreciation slopes)": MonotoneInMileage(ridge_v2()),
        "Random forest": random_forest(),
        "Extra trees": extra_trees(),
        "Gradient boosting (HGB)": gradient_boosting(),
        "Blend: 0.7 Ridge v2 + 0.3 forest": MonotoneInMileage(blend()),
    }
