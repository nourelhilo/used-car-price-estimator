"""Detecting asking prices that are not real full prices (down payments, placeholders).

Three layers, applied after the rule-based cleaning in features.hard_clean():

1. Rule: a car from RULE_YEAR or newer listed under RULE_PRICE JOD. In 2024 Jordan no such car
   sells for that little; these are almost all round placeholders (1,000 JOD on a 2023 Camry,
   a 2024 BMW X5 or a G-Class) or deposits. This rule needs no model, which matters: in models
   with few ads the placeholders would otherwise drag the "typical price" down and make the
   genuine asks look like outliers (the original pipeline's failure mode).
2. Too cheap: the ask is below 1/FACTOR of what comparable cars list for, according to BOTH a
   robust gradient-boosting model and the Ridge v2 model, each judging the ad out-of-fold
   (from models that never saw it).
3. Too expensive: the ask is above FACTOR x the comparable price by both models, and the model
   of car has at least MIN_ADS_HIGH ads, so a genuinely rare car (Bentley, classic) is kept.
   This catches 99,999 / 100,000 / 133,333 placeholders on ordinary cars, which the original
   pipeline kept.

Two independent models must agree before an ad is dropped, and every dropped ad is written to
results/flagged_listings.csv with its reason so the decisions can be reviewed.

For evaluation, the flaggers are fitted on the training rows only and then *applied* to the
untouched test rows, so test rows never influence which rows are judged as junk.
"""

import math

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

from features import FEATURES, TARGET
from models import SEED, gbm_v1, gradient_boosting, ridge_v2

RULE_YEAR, RULE_PRICE = 2016, 3000
FACTOR = 3.0
MIN_ADS_HIGH = 10

REASON_RULE = f"rule: {RULE_YEAR}+ car under {RULE_PRICE:,} JOD"
REASON_LOW = f"ask below 1/{FACTOR:g} of comparable cars (both models agree)"
REASON_HIGH = f"ask above {FACTOR:g}x comparable cars (both models agree)"


def robust_gbm():
    """Absolute-error boosting follows the median ask, so junk does not pull it around."""
    return gradient_boosting(loss="absolute_error", max_iter=600, learning_rate=0.05,
                             l2_regularization=1.0, max_features=1.0, min_samples_leaf=15)


def rule_flags(df):
    return (df["year"] >= RULE_YEAR) & (df[TARGET] < RULE_PRICE)


def _judge(price, est_a, est_b, model_counts):
    lim = math.log(FACTOR)
    la, lb = np.log(price / est_a), np.log(price / est_b)
    low = (la < -lim) & (lb < -lim)
    high = (la > lim) & (lb > lim) & (model_counts >= MIN_ADS_HIGH)
    return low, high


def _oof(df):
    folds = KFold(5, shuffle=True, random_state=SEED)
    a = cross_val_predict(robust_gbm(), df[FEATURES], df[TARGET], cv=folds)
    b = cross_val_predict(ridge_v2(), df[FEATURES], df[TARGET], cv=folds)
    return pd.Series(a, index=df.index), pd.Series(b, index=df.index)


def flag_training_rows(df):
    """Reasons ('' = keep) and the two comparable-price estimates for every row of df."""
    reason = pd.Series("", index=df.index, dtype=object)
    reason[rule_flags(df)] = REASON_RULE
    rest = df[reason == ""]
    counts = rest["model"].map(rest["model"].value_counts())

    est_a, est_b = _oof(rest)
    low, high = _judge(rest[TARGET], est_a, est_b, counts)
    keep = rest[~(low | high)]
    # Second pass: re-estimate without the first pass's junk, so it cannot bias the comparison.
    a2, b2 = _oof(keep)
    est_a.loc[keep.index], est_b.loc[keep.index] = a2, b2
    low2, high2 = _judge(keep[TARGET], a2, b2, counts.loc[keep.index])
    low.loc[keep.index], high.loc[keep.index] = low2, high2

    reason[low[low].index] = REASON_LOW
    reason[high[high].index] = REASON_HIGH
    return reason, est_a.reindex(df.index), est_b.reindex(df.index)


class Flagger:
    """Flaggers fitted on clean training rows, for judging rows they have never seen."""

    def fit(self, clean_train):
        self.a_ = robust_gbm().fit(clean_train[FEATURES], clean_train[TARGET])
        self.b_ = ridge_v2().fit(clean_train[FEATURES], clean_train[TARGET])
        self.counts_ = clean_train["model"].value_counts()
        return self

    def reasons(self, df):
        reason = pd.Series("", index=df.index, dtype=object)
        a = self.a_.predict(df[FEATURES])
        b = self.b_.predict(df[FEATURES])
        counts = df["model"].map(self.counts_).fillna(0).to_numpy()
        low, high = _judge(df[TARGET].to_numpy(), a, b, counts)
        reason[low] = REASON_LOW
        reason[high] = REASON_HIGH
        reason[rule_flags(df)] = REASON_RULE
        return reason


def original_low_side_filter(df):
    """The v1 pipeline's filter (one robust model, low side only), kept for the baseline."""
    folds = KFold(5, shuffle=True, random_state=SEED)
    robust = gbm_v1(loss="absolute_error")
    limit = -math.log(FACTOR)
    oof = pd.Series(cross_val_predict(robust, df[FEATURES], df[TARGET], cv=folds), index=df.index)
    flagged = np.log(df[TARGET]) - np.log(oof) < limit
    keep = df.loc[~flagged]
    oof2 = pd.Series(cross_val_predict(robust, keep[FEATURES], keep[TARGET], cv=folds), index=keep.index)
    flagged.loc[keep.index] = np.log(keep[TARGET]) - np.log(oof2) < limit
    return flagged
