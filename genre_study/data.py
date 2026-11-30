"""Read an authorized data snapshot and align score files by Steam app ID."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .metrics import top_k


GENRES = (
    "Action", "Adventure", "Casual", "Massively Multiplayer", "RPG", "Racing",
    "Simulation", "Sports", "Strategy",
)
SEED = 42
VLM = "vlm_qwen3vl2b"


@dataclass(frozen=True)
class Dataset:
    ids: np.ndarray
    truth: np.ndarray
    calibration: np.ndarray
    test: np.ndarray
    indie: np.ndarray | None = None


@dataclass(frozen=True)
class Scores:
    rank: np.ndarray
    decisions: np.ndarray
    list_only: bool = False
    eligible: np.ndarray | None = None


def index_split(n: int):
    """Recover the original fixed 20/80 split for the saved manifest row order."""
    return train_test_split(np.arange(n), test_size=0.8, random_state=SEED)


def read_manifest(path: Path) -> Dataset:
    """Read order-preserving CSV. Required columns are appid and pipe-delimited genres."""
    raw = pd.read_csv(path, dtype={"appid": "int64", "genres": "string"})
    if not {"appid", "genres"} <= set(raw) or len(raw) < 10:
        raise ValueError("Manifest needs appid and genres, with at least ten games.")
    if raw.appid.duplicated().any() or (raw.appid <= 0).any():
        raise ValueError("Steam app IDs must be positive and unique.")
    label_sets = [set(tags.split("|")) if isinstance(tags, str) else set() for tags in raw.genres]
    if any(not labels or labels - set(GENRES) for labels in label_sets):
        raise ValueError("Provide at least one recognized genre for every game.")
    truth = np.array([[label in labels for label in GENRES] for labels in label_sets], dtype=bool)
    if "split" in raw:
        if not raw.split.isin(["calibration", "test"]).all():
            raise ValueError("split must contain only calibration and test.")
        cal, test = (np.flatnonzero(raw.split == name) for name in ("calibration", "test"))
    else:
        cal, test = index_split(len(raw))
    if min(len(cal), len(test)) < 2:
        raise ValueError("Calibration and test each require at least two games.")
    indie = None
    if "is_indie" in raw:
        indicator = raw.is_indie.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
        if indicator.isna().any():
            raise ValueError("is_indie must be boolean when provided.")
        indie = indicator.to_numpy(dtype=bool)
    return Dataset(raw.appid.to_numpy(), truth, cal, test, indie)


def read_scores(path: Path, ids: np.ndarray) -> Scores:
    """Load scores with explicit ID matching and deterministic column order."""
    with np.load(path, allow_pickle=False) as archive:
        cached = archive["appids"]
        rank = archive["S"]
        decisions = archive["prob"] if "prob" in archive else rank
        eligible = archive["eligible"] if "eligible" in archive else None
        if "genres" in archive and tuple(archive["genres"]) != GENRES:
            raise ValueError(f"Genre order mismatch in {path.name}.")
    if cached.ndim != 1 or not np.issubdtype(cached.dtype, np.integer):
        raise ValueError(f"Invalid app IDs in {path.name}.")
    if len(set(cached)) != len(cached) or set(cached) != set(ids):
        raise ValueError(f"App IDs must match the manifest exactly in {path.name}.")
    if any(array.shape != (len(cached), len(GENRES)) or not np.isfinite(array).all() for array in (rank, decisions)):
        raise ValueError(f"Expected a finite game-by-genre matrix in {path.name}.")
    if eligible is not None and (eligible.shape != rank.shape or eligible.dtype != np.bool_):
        raise ValueError(f"Expected a boolean eligibility matrix in {path.name}.")
    if eligible is None and path.stem.endswith(("+jina_m0", "+qwen3vl_rr")):
        # All legacy cascades placed exactly five reranked candidates above excluded genres.
        eligible = top_k(rank, 5)
    row_map = dict(zip(cached, range(len(cached))))
    order = [row_map[appid] for appid in ids]
    return Scores(rank[order], decisions[order], path.stem == VLM,
                  eligible[order] if eligible is not None else None)


def demo_data() -> tuple[Dataset, dict[str, Scores]]:
    """Generate synthetic labels and scores solely to exercise evaluation."""
    rng = np.random.default_rng(SEED)
    n = 160
    truth = rng.random((n, len(GENRES))) < np.linspace(0.55, 0.12, len(GENRES))
    truth[np.arange(n), rng.integers(len(GENRES), size=n)] = True
    cal, test = index_split(n)
    dataset = Dataset(np.arange(1, n + 1), truth, cal, test, rng.random(n) < 0.5)
    scores = rng.normal(0, 1, truth.shape) + 1.4 * truth
    return dataset, {"synthetic_ranker": Scores(scores, scores)}


def prior_baseline(dataset: Dataset) -> Scores:
    """Estimate genre frequencies on the calibration split only."""
    frequencies = dataset.truth[dataset.calibration].mean(axis=0)
    scores = np.broadcast_to(frequencies, dataset.truth.shape)
    return Scores(scores, scores)
