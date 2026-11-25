"""Reliability levels and calibrated price ranges.

A level is decided only from how much comparable data the model has seen, never from the
prediction itself:

* high:   at least 50 ads of this model, at least 10 of them within 2 model years, and the
          year is inside the range of years seen for this model.
* medium: at least 10 ads of this model and at least 3 within 2 model years.
* low:    anything thinner, a year outside the model's observed range, or a model the
          training data has never seen.

train.py calibrates one price range per level with split-conformal prediction on
out-of-fold errors, then checks on the untouched test set that each range holds what it
claims. So "low reliability" is not a label we made up: it comes with a measurably wider range.
"""

import numpy as np
import pandas as pd

LEVELS = ["high", "medium", "low"]
NEAR_YEARS = 2


class Catalogue:
    """Counts of training ads per model and model-year, used to grade new inputs."""

    def __init__(self, df):
        self.model_counts = df["model"].value_counts().to_dict()
        years = df.groupby("model")["year"]
        self.year_min = years.min().to_dict()
        self.year_max = years.max().to_dict()
        self.year_counts = df.groupby(["model", "year"]).size().to_dict()

    def comparables(self, model, year):
        return sum(self.year_counts.get((model, float(y)), 0)
                   for y in range(int(year) - NEAR_YEARS, int(year) + NEAR_YEARS + 1))

    def assess(self, model, year):
        """(level, reasons) for one car."""
        n = self.model_counts.get(model, 0)
        if n == 0:
            return "low", ["This model does not appear in the training data."]
        near = self.comparables(model, year)
        in_range = self.year_min[model] <= year <= self.year_max[model]
        reasons = [f"{n:,} ads of this model in the data, {near:,} within {NEAR_YEARS} model years."]
        if not in_range:
            reasons.append(f"Year is outside the {int(self.year_min[model])}–{int(self.year_max[model])} "
                           "range seen for this model, so the estimate extrapolates.")
        if n >= 50 and near >= 10 and in_range:
            return "high", reasons
        if n >= 10 and near >= 3 and (in_range or near >= 10):
            return "medium", reasons
        return "low", reasons

    def levels(self, df):
        return pd.Series([self.assess(m, y)[0] for m, y in zip(df["model"], df["year"])], index=df.index)


def conformal_bands(log_residuals, levels, coverage=0.8):
    """Per-level (low, high) multipliers in log space from signed out-of-fold residuals.

    Split-conformal with the finite-sample correction: with n residuals, the lower bound is the
    floor(alpha/2 * (n+1))-th smallest residual and the upper bound the ceil((1-alpha/2)(n+1))-th.
    """
    alpha = 1 - coverage
    out = {}
    res = pd.Series(log_residuals)
    lev = pd.Series(levels, index=res.index)
    for level in LEVELS:
        r = np.sort(res[lev == level].to_numpy())
        n = len(r)
        if n < 20:          # too few to calibrate on their own: fall back to all residuals
            r = np.sort(res.to_numpy())
            n = len(r)
        lo_k = max(int(np.floor(alpha / 2 * (n + 1))) - 1, 0)
        hi_k = min(int(np.ceil((1 - alpha / 2) * (n + 1))) - 1, n - 1)
        out[level] = (float(r[lo_k]), float(r[hi_k]), int((lev == level).sum()))
    return out
