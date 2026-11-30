"""Evaluate zero-shot ranking and selective tagging on a shared game split."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import GENRES, SEED, demo_data, prior_baseline, read_manifest, read_scores
from .metrics import (
    bootstrap_counts, genre_ap, interval, label_metrics, pick_policy, ranking_metrics, safe_div, top_k,
)


COMPARISONS = (
    ("qwen3vl_rr_all", "popularity", "r_at_3"),
    ("qwen3vl_rr_all", "clip_large", "r_at_3"),
    ("qwen3vl_rr_all", "jina_m0_all", "r_at_3"),
    ("qwen3vl_rr_all", "jina_m0_all", "map"),
    ("vlm_qwen3vl2b", "qwen3vl_rr_all", "p_at_1"),
    ("synthetic_ranker", "popularity", "r_at_3"),
)


def per_genre_rows(name, y, pred, ap):
    hits = (pred & y).sum(axis=0)
    n_pred, support = pred.sum(axis=0), y.sum(axis=0)
    for index, label in enumerate(GENRES):
        yield {
            "model": name, "genre": label, "support": support[index],
            "ap": ap[index], "tagged": n_pred[index], "true_positive": hits[index],
            "false_negative": support[index] - hits[index], "false_positive": n_pred[index] - hits[index],
            "precision": safe_div(hits, n_pred)[index], "recall": safe_div(hits, support)[index],
            "f1": safe_div(2 * hits, n_pred + support)[index],
        }


def analyze(dataset, models, draws, target, min_tags):
    """Keep threshold fitting separate from paired, test-only uncertainty estimates."""
    cal, test = dataset.calibration, dataset.test
    y = dataset.truth[test]
    weights = bootstrap_counts(len(test), draws, SEED)
    metric_rows, policy_rows, genre_rows, subgroup_rows, row_predictions = [], [], [], [], []
    all_stats = {}
    for name, scores in models.items():
        rank = scores.rank[test]
        one = top_k(rank, 1)
        policy = None
        if scores.list_only:
            suggested = scores.decisions[test] > 0
            stats = {"p_at_1": weights @ (one & suggested & y).sum(axis=1) / weights.sum(axis=1)}
            selected = suggested
            status = "fixed_list"
            ap = np.full(len(GENRES), np.nan)
        else:
            suggested = top_k(rank, 3)
            stats = ranking_metrics(rank, y, weights)
            eligible = scores.eligible
            subset = eligible[cal] if eligible is not None else None
            policy = pick_policy(scores.decisions[cal], dataset.truth[cal], target, min_tags, subset)
            selected = scores.decisions[test] >= policy.threshold if policy is not None else np.zeros_like(y)
            if eligible is not None:
                selected &= eligible[test]
            status = "eligible" if policy is not None else "no_eligible_threshold"
            ap = genre_ap(rank, y, weights[:1])[0]
        all_stats[name] = stats
        sets = label_metrics(suggested, y, weights)
        selective = label_metrics(selected, y, weights)
        stats.update({f"suggestions_{k}": v for k, v in sets.items()})
        stats.update({f"policy_{k}": v for k, v in selective.items()})
        metric_rows.extend({"model": name, "metric": metric, **interval(values)} for metric, values in stats.items())
        policy_rows.append({
            "model": name, "status": status, "threshold": policy.threshold if policy else np.nan,
            "calibration_precision": policy.calibration_precision if policy else np.nan,
            "calibration_recall": policy.calibration_recall if policy else np.nan,
            "calibration_tags": policy.calibration_tags if policy else 0,
        })
        genre_rows.extend(per_genre_rows(name, y, suggested, ap))
        if dataset.indie is not None:
            indie = dataset.indie[test]
            for group_name, member in {"indie": indie, "other": ~indie}.items():
                if member.any():
                    subgroup_rows.append({
                        "model": name, "group": group_name, "games": member.sum(),
                        "p_at_1": (one[member] & suggested[member] & y[member]).sum(axis=1).mean(),
                        "r_at_3": np.nan if scores.list_only else ((suggested[member] & y[member]).sum(axis=1)
                                                                    / y[member].sum(axis=1)).mean(),
                    })
        ranked = np.argsort(-rank, axis=1, kind="stable")
        for i, appid in enumerate(dataset.ids[test]):
            row_predictions.append({
                "model": name, "appid": appid,
                "genres": "|".join(GENRES[col] for col in ranked[i] if suggested[i, col]),
                "selected": "|".join(label for col, label in enumerate(GENRES) if selected[i, col]),
            })

    paired = []
    for candidate, reference, metric in COMPARISONS:
        if candidate in all_stats and reference in all_stats:
            diff = all_stats[candidate][metric] - all_stats[reference][metric]
            paired.append({"candidate": candidate, "reference": reference, "metric": metric, **interval(diff)})
    return {
        "metrics": pd.DataFrame(metric_rows), "policies": pd.DataFrame(policy_rows),
        "by_genre": pd.DataFrame(genre_rows), "subgroups": pd.DataFrame(subgroup_rows),
        "paired_differences": pd.DataFrame(paired, columns=["candidate", "reference", "metric", "estimate", "lower_95", "upper_95", "valid_draws"]),
        "predictions": pd.DataFrame(row_predictions),
    }


def plot(metrics, output, source):
    labels = {
        "clip_large": "CLIP ViT-L/14", "siglip2_so400m": "SigLIP 2 So400m",
        "qwen3vl_rr_all": "Qwen reranker · all genres", "jina_m0_all": "Jina m0 · all genres",
        "jina_clip_v2": "Jina CLIP v2", "jina_emb_v4": "Jina Embeddings v4",
        "vlm_qwen3vl2b": "Qwen3-VL Instruct", "random": "Random ranking",
        "popularity": "Genre-frequency baseline", "synthetic_ranker": "Synthetic ranker",
        "jina_clip_v2+jina_m0": "Jina CLIP v2 + Jina m0",
        "jina_clip_v2+qwen3vl_rr": "Jina CLIP v2 + Qwen reranker",
        "jina_emb_v4+jina_m0": "Jina Embeddings v4 + Jina m0",
        "jina_emb_v4+qwen3vl_rr": "Jina Embeddings v4 + Qwen reranker",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, max(3.5, metrics.model.nunique() * 0.33)), layout="constrained")
    for ax, metric, title in zip(axes, ["r_at_3", "p_at_1"], ["Recall@3 (mean across games)", "Top prediction matches a reference genre"]):
        rows = metrics[metrics.metric == metric].sort_values("estimate")
        if source == "synthetic_demo" and metric == "p_at_1":
            title = "Top prediction matches a fixture label"
        names = rows.model.map(lambda name: labels.get(name, name))
        colors = np.where(rows.model.isin(["popularity", "random"]), "#74818c", "#236992")
        ax.barh(names, rows.estimate, height=0.68, color=colors)
        ax.hlines(names, rows.lower_95, rows.upper_95, color="#19212a", linewidth=1.8)
        ax.set(xlim=(0, 1), title=title)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Synthetic demo (pipeline check)" if source == "synthetic_demo" else "Cached or local inference · 95% game bootstrap intervals")
    fig.savefig(output / "ranking.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Local CSV of authorized game records.")
    parser.add_argument("--scores", type=Path, help="Directory of local NPZ model score files.")
    parser.add_argument("--output", type=Path, default=Path("runs/genre-study"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--target-precision", type=float, default=0.80)
    parser.add_argument("--min-tags", type=int, default=20)
    parser.add_argument("--save-predictions", action="store_true", help="Write private per-game predictions into output.")
    args = parser.parse_args()
    if bool(args.manifest) != bool(args.scores):
        parser.error("Provide both --manifest and --scores, or neither for the synthetic demo.")
    if args.manifest:
        dataset = read_manifest(args.manifest)
        models = {p.stem: read_scores(p, dataset.ids) for p in sorted(args.scores.glob("*.npz"))}
        if not models:
            parser.error("The score directory has no NPZ files.")
        source = "local_manifest_and_scores"
    else:
        dataset, models = demo_data()
        source = "synthetic_demo"
    models["popularity"] = prior_baseline(dataset)
    tables = analyze(dataset, models, args.bootstrap, args.target_precision, args.min_tags)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        if name == "predictions":
            if args.save_predictions:
                frame.to_csv(args.output / "predictions.private.csv", index=False)
        elif name != "subgroups" or dataset.indie is not None:
            frame.to_csv(args.output / f"{name}.csv", index=False, float_format="%.7g")
    metadata = {"source": source, "seed": SEED, "calibration_games": len(dataset.calibration), "test_games": len(dataset.test),
                "target_precision": args.target_precision, "min_calibration_tags": args.min_tags,
                "bootstrap_draws": args.bootstrap, "python": platform.python_version(),
                "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest() if args.manifest else None}
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    plot(tables["metrics"], args.output, source)
    cols = tables["metrics"].pivot(index="model", columns="metric", values="estimate")
    print(f"{source}: {len(dataset.calibration)} calibration, {len(dataset.test)} test games")
    print(cols[["p_at_1", "r_at_3", "map", "policy_game_coverage"]].round(3).to_string())


if __name__ == "__main__":
    main()
