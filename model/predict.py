"""Fit on past games, predict upcoming ones, and turn means into chances."""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import RidgeCV

from model.features import CORE

SETTINGS = dict(objective="tweedie", tweedie_variance_power=1.3, learning_rate=.03,
                num_leaves=15, min_data_in_leaf=150, feature_fraction=.6,
                bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, seed=1,
                deterministic=True, force_row_wise=True)
ROUNDS = 350
# Players listed as questionable who do play finish at 91% of their prediction,
# and between .91 and .92 whichever seasons it is measured on.
QUESTIONABLE = 0.91
# Big favorites stop throwing once they lead. High passing predictions run too
# high for them: 267 yards against 278 predicted, 93 games in 2022-26.
BIG_FAVORITE, HIGH_PASSING = 6.5, 265

# Per market: positions, who is worth predicting, and the matchup signals that
# held up on held-out seasons.
MARKETS = {
    "rec": {"pos": ("WR", "TE", "RB"), "use": ("tgt_8", 2.5),
            "signals": ["vs_rec", "cb_out", "coverage_edge", "wind", "rain"],
            "steps": (1, 2, 3, 4, 5, 6, 7, 8)},
    "ry": {"pos": ("WR", "TE", "RB"), "use": ("tgt_8", 2.5),
           "signals": ["vs_ry", "cb_out", "wind", "rain"],
           "steps": (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100)},
    "car": {"pos": ("RB",), "use": ("car_8", 5),
            "signals": ["d_carries", "vs_ruy"], "steps": (5, 8, 10, 12, 14, 15, 16, 18, 20)},
    "ruy": {"pos": ("RB",), "use": ("car_8", 5),
            "signals": ["vs_ruy", "d_run_yards", "ol_out", "front_out"],
            "steps": (15, 20, 25, 30, 40, 50, 60, 70, 80, 100)},
    "py": {"pos": ("QB",), "use": ("att_8", 15),
           "signals": ["d_pass_yards", "cb_out", "wind", "rain", "easy_win"],
           "steps": (125, 150, 175, 200, 225, 250, 275, 300)},
    "td": {"pos": ("RB", "WR", "TE"), "use": ("dk_8", 5),
           "signals": [], "steps": (1, 2)},
    "dk": {"pos": ("QB", "RB", "WR", "TE"), "use": ("dk_8", 0),
           "signals": ["vs_dk", "cb_out", "wind", "rain"], "steps": ()},
}


def _rows(frame, market):
    spec = MARKETS[market]
    rows = frame[frame.pos.isin(spec["pos"]) & (frame.games_played >= 3)]
    if market == "py":                           # skip relief appearances
        rows = rows[rows.att.isna() | (rows.att >= 10)]
    return rows


def _worth(frame, market):
    column, least = MARKETS[market]["use"]
    return frame[column] >= least


def _base(train, test, market):
    """Average of a boosted-tree model and a linear model on the same inputs."""
    y = train[market].clip(lower=0)
    trees = lgb.train(SETTINGS, lgb.Dataset(train[CORE], y), ROUNDS)
    middle, spread = train[CORE].median(), train[CORE].std().replace(0, np.nan)

    def scaled(frame):
        # The clip stops an unusual input from running away with the result.
        return ((frame[CORE].fillna(middle) - middle) / spread).fillna(0).clip(-4, 4)

    linear = RidgeCV(np.logspace(1, 5, 9)).fit(scaled(train), y)
    return (trees.predict(test[CORE]) + linear.predict(scaled(test)).clip(0)) / 2


def _set_base(rows, base, market):
    """Store the base prediction and the one signal that depends on it."""
    rows["base"] = base
    if market == "py":
        excess = (rows.base - HIGH_PASSING).clip(lower=0) / rows.base
        rows["easy_win"] = excess * (rows.favoured_by >= BIG_FAVORITE)


class Matchup:
    """Small linear correction for the matchup signals, fitted on held-out misses."""

    def __init__(self, held_out, market):
        self.signals = MARKETS[market]["signals"]
        if not self.signals:
            return
        x = held_out[self.signals]
        self.middle, self.spread = x.median(), x.std().replace(0, 1)
        z = self._scale(x)
        share = (held_out[market] / held_out.base.clip(lower=.1) - 1).clip(-1, 4)
        weight = held_out.base.clip(lower=.1)    # noise grows with the mean
        a = np.c_[np.ones(len(z)), z] * np.sqrt(weight.values)[:, None]
        penalty = np.eye(a.shape[1]) * weight.mean() * 100
        penalty[0, 0] = 0
        self.weights = np.linalg.solve(a.T @ a + penalty, a.T @ (share * np.sqrt(weight)).values)

    def _scale(self, x):
        return ((x.fillna(self.middle) - self.middle) / self.spread).clip(-3, 3).values

    def effects(self, frame):
        """Percentage effect of each signal, one column per signal."""
        if not self.signals:
            return pd.DataFrame(index=frame.index)
        return pd.DataFrame(self._scale(frame[self.signals]) * self.weights[1:],
                            index=frame.index, columns=self.signals)

    def apply(self, frame, base):
        if not self.signals:
            return base
        change = self.weights[0] + self.effects(frame).sum(axis=1)
        return base * (1 + change.clip(-.35, .35))


def walk_forward(frame, market, first=2021):
    """Predict each season using only earlier ones."""
    rows = _rows(frame, market)
    known = rows[rows[market].notna()]
    parts = []
    for season in sorted(s for s in known.season.unique() if s >= first):
        test = known[(known.season == season) & _worth(known, market)].copy()
        if len(test):
            _set_base(test, _base(known[known.season < season], test, market), market)
            parts.append(test)
    out = pd.concat(parts)
    out["mean"] = out.base
    for season in sorted(out.season.unique())[1:]:
        now = out.season == season
        fix = Matchup(out[out.season < season], market)
        out.loc[now, "mean"] = fix.apply(out[now], out[now].base)
    return out


def past_results(tested, market):
    """Past predictions and results, for ``chance``.

    League-wide yardage drifts: passers beat the model by 7% in 2022 and fell 5%
    short in 2025. Each season's yards are scaled to its own level, so an
    unusual year doesn't tilt every future chance.
    """
    results = tested[market]
    if market in ("ry", "ruy", "py"):
        by = tested.groupby("season")
        results = results * by["mean"].transform("sum") / by[market].transform("sum")
    return tested["mean"].values, results.values


def chance(history_mean, history_result, mean, least, neighbours=700):
    """How often similar past predictions reached ``least``."""
    distance = np.abs(np.log(history_mean + .05) - np.log(mean + .05))
    width = np.sort(distance)[min(neighbours, len(distance)) - 1] + 1e-9
    weight = np.clip(1 - (distance / width) ** 2, 0, None)
    # Compare results as a multiple of their own prediction, so neighbours
    # slightly above or below this one don't tilt the answer.
    scaled = history_result * (mean / history_mean) if least >= 10 else history_result
    return float((weight * (scaled >= least)).sum() / weight.sum())


def predict(frame, market, tested):
    """Predictions for rows with no result yet."""
    rows = _rows(frame, market)
    known = rows[rows[market].notna()]
    ahead = rows[rows[market].isna() & _worth(rows, market)].copy()
    if ahead.empty:
        return ahead, None
    _set_base(ahead, _base(known, ahead, market), market)
    fix = Matchup(tested, market)
    ahead["mean"] = fix.apply(ahead, ahead.base)
    if "questionable" in ahead:
        ahead["mean"] *= np.where((ahead.questionable == 1) & (ahead.pos != "QB"),
                                  QUESTIONABLE, 1)
    return ahead, fix.effects(ahead)
