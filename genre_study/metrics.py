"""Per-game ranking metrics, selective policies and paired bootstrap."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Policy:
    threshold: float
    calibration_precision: float
    calibration_recall: float
    calibration_tags: int


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Select at most k genres, breaking ties in declared genre order."""
    if not 1 <= k <= scores.shape[1]:
        raise ValueError("k must fit the genre vocabulary.")
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    result = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(result, order, True, axis=1)
    return result


def safe_div(numerator, denominator, fill=0.0):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), fill, dtype=float),
                     where=np.asarray(denominator) != 0)


def pick_policy(scores, y, target_precision=0.80, min_tags=20, eligible=None):
    """Find the maximum calibration recall with minimum support and target precision."""
    if not 0 < target_precision <= 1 or min_tags < 1:
        raise ValueError("Target precision must be in (0, 1] and min_tags positive.")
    candidates = np.flatnonzero(eligible.ravel()) if eligible is not None else np.arange(scores.size)
    if not len(candidates):
        return None
    candidate_scores = scores.ravel()[candidates]
    order = np.argsort(-candidate_scores, kind="stable")
    sorted_scores = candidate_scores[order]
    end = np.flatnonzero(np.r_[np.diff(sorted_scores) != 0, True])
    hits = np.cumsum(y.ravel()[candidates[order]])[end]
    precision = hits / (end + 1)
    eligible = np.flatnonzero((precision >= target_precision) & (end + 1 >= min_tags))
    if not len(eligible):
        return None
    # Increasing coverage at a fixed recall is unnecessary, so choose the first tied point.
    i = int(eligible[np.argmax(hits[eligible])])
    return Policy(float(sorted_scores[end[i]]), float(precision[i]), float(hits[i] / y.sum()), int(end[i] + 1))


def bootstrap_counts(n_games: int, draws: int, seed: int) -> np.ndarray:
    """Return one row of unit weights and shared resampled game counts for all models."""
    if not 0 < draws or not 1 < n_games:
        raise ValueError("Bootstrap needs at least two games and a positive number of draws.")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_games, np.full(n_games, 1 / n_games), size=draws)
    return np.vstack([np.ones((1, n_games), dtype=int), weights])


def ranking_metrics(scores, y, weights):
    """Compute P@1, P@3, macro-game R@3 and AP for weighted test samples."""
    n = weights.sum(axis=1)
    hits = (top_k(scores, 3) & y).sum(axis=1)
    return {
        "p_at_1": weights @ (top_k(scores, 1) & y).sum(axis=1) / n,
        "p_at_3": weights @ hits / n / 3,
        "r_at_3": weights @ (hits / y.sum(axis=1)) / n,
        "map": genre_ap(scores, y, weights).mean(axis=1),
    }


def genre_ap(scores, y, weights):
    """Compute AP by grouping exact score ties and summing precision at recall steps."""
    metrics = []
    for column in range(y.shape[1]):
        order = np.argsort(-scores[:, column], kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(scores[order, column]) != 0])
        group_total = np.add.reduceat(weights[:, order], starts, axis=1)
        group_true = np.add.reduceat(weights[:, order] * y[order, column], starts, axis=1)
        cumulative_total = group_total.cumsum(axis=1)
        cumulative_true = group_true.cumsum(axis=1)
        precision = safe_div(cumulative_true, cumulative_total)
        metrics.append(safe_div((precision * group_true).sum(axis=1), cumulative_true[:, -1]))
    return np.column_stack(metrics)


def label_metrics(pred, y, weights):
    """Summarize micro P/R/F1, macro F1 and fraction of games receiving any tag."""
    tp = weights @ (pred & y)
    n_pred = weights @ pred
    n_true = weights @ y
    n = weights.sum(axis=1)
    return {
        "precision_micro": safe_div(tp.sum(axis=1), n_pred.sum(axis=1), fill=np.nan),
        "recall_micro": safe_div(tp.sum(axis=1), n_true.sum(axis=1)),
        "f1_micro": safe_div(2 * tp.sum(axis=1), n_pred.sum(axis=1) + n_true.sum(axis=1)),
        "f1_macro": safe_div(2 * tp, n_pred + n_true).mean(axis=1),
        "game_coverage": weights @ pred.any(axis=1) / n,
        "tags_per_game": n_pred.sum(axis=1) / n,
    }


def interval(values):
    """Return point and 95% percentile interval conditional on the fitted policy."""
    bootstrap = values[1:][np.isfinite(values[1:])]
    lower, upper = np.quantile(bootstrap, [0.025, 0.975]) if len(bootstrap) else [np.nan, np.nan]
    return {"estimate": values[0], "lower_95": lower, "upper_95": upper, "valid_draws": len(bootstrap)}
