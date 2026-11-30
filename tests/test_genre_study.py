import numpy as np
from numpy.testing import assert_allclose
from PIL import Image
import pytest
from sklearn.metrics import average_precision_score

from genre_study.data import Dataset, GENRES, Scores, prior_baseline, read_manifest, read_scores
from genre_study.inference import cascade, load_image, parse_genres
from genre_study.metrics import bootstrap_counts, genre_ap, label_metrics, pick_policy, ranking_metrics, top_k


def test_manifest_and_cache_are_aligned_by_id(tmp_path):
    csv = tmp_path / "games.csv"
    csv.write_text("appid,genres,split\n" + "".join(f"{n},RPG|Action,{('calibration' if n < 7 else 'test')}\n" for n in range(5, 15)))
    data = read_manifest(csv)
    assert data.truth.sum() == 20
    assert data.ids[data.test[0]] == 7
    path = tmp_path / "model.npz"
    scores = np.repeat(data.ids[:, None], len(GENRES), axis=1)
    np.savez(path, appids=data.ids[::-1], S=scores[::-1], genres=GENRES)
    assert_allclose(read_scores(path, data.ids).rank, scores)
    np.savez(path, appids=data.ids[::-1], S=scores[::-1], genres=GENRES[::-1])
    with pytest.raises(ValueError, match="Genre order"):
        read_scores(path, data.ids)


def test_prior_uses_the_calibration_rows():
    truth = np.array([[True, False], [False, True], [False, True]])
    data = Dataset(np.arange(3), truth, np.array([0]), np.array([1, 2]))
    assert_allclose(prior_baseline(data).rank, [[1, 0]] * 3)


def test_average_precision_respects_ties_and_matches_weighted_sklearn():
    s = np.array([[0.4, 0.6], [0.8, 0.1], [0.4, 0.05], [0.2, 0.9]])
    y = np.array([[1, 1], [0, 1], [1, 0], [0, 0]], dtype=bool)
    weights = np.array([[1, 1, 1, 1], [3, 0, 2, 0], [0, 3, 1, 0]])
    ap = genre_ap(s, y, weights)
    expected = [[average_precision_score(y[:, g], s[:, g], sample_weight=w) for g in range(2)] for w in weights]
    assert_allclose(ap, expected)


def test_target_may_be_unreachable_and_policy_abstains():
    decisions = np.array([[0.9, 0.8], [0.55, 0.5], [0.6, 0.3]])
    truth = np.array([[1, 0], [0, 1], [0, 0]], dtype=bool)
    assert pick_policy(decisions, truth, 0.8, min_tags=2) is None
    policy = pick_policy(decisions, truth, 0.8, min_tags=1)
    assert policy.threshold == 0.9
    mask = decisions >= policy.threshold
    stats = label_metrics(mask, truth, np.ones((1, 3)))
    assert stats["game_coverage"][0] == 1 / 3
    assert stats["precision_micro"][0] == 1.0


def test_paired_resamples_give_identical_models_no_difference():
    weights = bootstrap_counts(3, 40, 42)
    assert_allclose(weights.sum(axis=1), 3)
    s = np.tile([0.9, 0.5, 0.3], (3, 1))
    y = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1]], dtype=bool)
    first = ranking_metrics(s, y, weights)
    second = ranking_metrics(s.copy(), y, weights)
    assert_allclose(first["r_at_3"] - second["r_at_3"], 0)
    assert first["p_at_1"][0] == 1 / 3


def test_cascade_cannot_promote_an_outside_genre():
    base = np.array([[0.7, 0.9, 0.1], [0.6, 0.8, 0.1]])
    rerank = np.array([[0.4, 0.2, 0.9], [0.1, 0.4, 0.99]])
    matched = cascade(Scores(base, base), Scores(rerank, rerank), k=2)
    assert_allclose(matched.decisions[:, 2], 0)
    assert_allclose(top_k(matched.rank, 1), [[True, False, False], [False, True, False]])
    truth = np.array([[True, True, True], [True, True, True]])
    policy = pick_policy(matched.decisions, truth, target_precision=1.0, min_tags=1, eligible=matched.eligible)
    assert policy.calibration_tags == 4
    assert policy.calibration_recall == 4 / 6


def test_generated_labels_and_image_mode(tmp_path):
    assert parse_genres('```json\n{"genres":["rpg", "Action", "RPG", "unknown", null]}\n```') == ["RPG", "Action"]
    assert parse_genres("Unstructured text mentioning Action") == []
    assert parse_genres('["RPG"]') == []
    path = tmp_path / "fixture.png"
    Image.new("RGBA", (16, 20), (0, 64, 180, 128)).save(path)
    im = load_image(path)
    assert im.mode == "RGB" and im.size == (16, 20)
