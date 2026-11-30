# Zero-Shot Game Genre Classification

Can a game cover suggest useful genre tags to a catalogue moderator? This study compares zero-shot vision-language models on a historical Steam snapshot of **500 games and nine overlapping genres**. On 400 test games, the Qwen3-VL reranker recovered **72.5%** of each game's reference genres on average in three suggestions, versus **49.8%** for the genre-frequency baseline. The paired difference was **+22.7 percentage points** (95% game-bootstrap interval 19.3 to 25.9). [Ranking metrics](reports/cache-replay/metrics.csv) · [Paired differences](reports/cache-replay/paired_differences.csv)

![Recall at three and top prediction hit rate across archived models](reports/cache-replay/ranking.png)

## Data and protocol

SteamSpy owner estimates provided a round-robin shortlist of popular titles across nine categories. The Steam Store `appdetails` response supplied header images and genre descriptors. The snapshot excluded software and used nine fixed labels. The games have an average of 2.67 labels, including overlapping genres such as Simulation and Strategy. Indie is available as a subgroup indicator. The labels are catalogue metadata, and a game can have several valid genres. [SteamSpy API](https://steamspy.com/api.php) · [Input format and rights](data/README.md)

- The original split placed 100 games in calibration and 400 in test. Encoder prompt selection, score transformation and decision thresholds use only calibration labels. Known cached scores are matched to the manifest by app ID before evaluation.
- The comparison covers CLIP ViT-L/14, Jina CLIP v2, Jina Embeddings v4 and SigLIP 2 as embedding rankers. It also covers the Jina m0 and Qwen3-VL rerankers on all labels or on an encoder's top-five shortlist. Qwen3-VL Instruct generates a genre list. The reference runs include random and genre-frequency baselines.
- Recall@3 averages per-game recall. Precision@1 tests whether the first prediction occurs in the reference set. Average precision is measured per genre and averaged across the fixed vocabulary. Supported modes also report micro precision/recall/F1, macro F1 and per-genre false positives and negatives. A generated list is evaluated as a set and at its first prediction. It does not supply a full score vector for ranking all genres.
- The selective policy takes the calibration threshold with greatest recall among candidates with at least 20 emitted tags and 80% empirical micro precision. It can abstain on any game. Resampling entire games preserves dependence between a game's tags. Model differences use the same 1,000 bootstrap resamples. Intervals condition on the original split, cached predictions and fitted thresholds. The comparisons were retrospectively chosen and have no multiplicity correction.

## What the comparison shows

| Model | Recall@3 | Precision@1 | Macro AP |
| --- | ---: | ---: | ---: |
| Genre-frequency baseline | 0.498 | 0.605 | 0.299 |
| CLIP ViT-L/14 | 0.594 | 0.588 | 0.456 |
| Jina m0 reranker, all genres | 0.701 | 0.753 | 0.631 |
| Qwen3-VL reranker, all genres | 0.725 | 0.773 | 0.635 |
| Qwen3-VL Instruct generated list | — | 0.823 | — |

- The Qwen reranker improved Recall@3 by 13.1 points over CLIP (95% interval 10.2 to 16.0). The difference against Jina m0 was +2.5 points, with an interval of −0.3 to +5.2 points. This comparison leaves the relative ranking of the two rerankers uncertain. [Paired results](reports/cache-replay/paired_differences.csv)
- Under the new selective policy, the full Qwen reranker reached 83.2% test micro precision (95% interval 77.2% to 89.1%) and 10.6% micro recall while tagging 29.8% of games. The sample leaves the 80% target uncertain, and most reference genres remain untagged. The result motivates evaluating a moderator-facing shortlist in a new sample. [Operating points](reports/cache-replay/policies.csv) · [Test metrics](reports/cache-replay/metrics.csv)
- At three suggestions, the full Qwen reranker averaged 0.681 Recall@3 for titles marked Indie and 0.773 for the other titles. This is descriptive. Cover styles, genre mix and number of labels may all contribute. Per-genre counts help locate frequent false positives and omissions. [Subgroups](reports/cache-replay/subgroups.csv) · [Per-genre results](reports/cache-replay/by_genre.csv)

The sample over-represents popular games. Steam genre annotations can be ambiguous or incomplete, and the dataset has no designated primary genre. Related titles may have similar artwork, which a game-level bootstrap can miss. Overlap between Steam images and pretraining data is unknown. The original latency measurements were specific to the T4 environment and included different work across model families. Moderator time saved, operating costs and live deployment impact remain unmeasured. [Original evidence and changes](reports/historical-summary.md)

## Run the evaluation

Use Python 3.12. Create `.venv`, then activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```bash
python -m venv .venv
# Activate .venv using your shell's command before proceeding.
python -m pip install -r requirements.txt
python -m genre_study --bootstrap 100 --output runs/demo
python -m pytest -q
```

The default sample and scores are **synthetic** and require only a CPU. For an authorized local snapshot and scores, use the same evaluator. Output includes aggregate ranking metrics, confidence intervals, selective thresholds, genre/subgroup reports and the comparison figure. Add `--save-predictions` for a separate, private per-game CSV.

```bash
python -m genre_study --manifest data/private/dataset.csv --scores data/private/scores --output runs/replay
```

Windows verification includes installation, tests, the demo, the score-only cascade and a replay of all 13 cached model variants. Archived P@1, Recall@3 and macro AP values were recovered within 0.0005 of the rounded source CSV. The replay recomputes the metrics and paired intervals from cached predictions. Fresh checkpoint inference on all 500 covers remains unverified. [Report metadata](reports/cache-replay/run.json)

### Optional inference

For existing authorized covers, install a compatible PyTorch and torchvision build for your platform, then `python -m pip install -r requirements-inference.txt`. The CPU dependency check used PyTorch 2.7.1 and torchvision 0.22.1. The optional CLI defaults to previously cached weights. Choose `--download` when you want to fetch the public checkpoint specified by its revision. A small sample can use CPU for CLIP. For a full run, plan for a CUDA device with memory consistent with your selected model and batch size. The original experiments used a T4 with 14.6 GB and measured peak allocations up to 10.32 GB. [PyTorch installation](https://pytorch.org/get-started/locally/) · [Model inputs and score format](data/README.md)

```bash
python -m genre_study.inference clip_large --manifest data/private/dataset.csv --images data/private/covers --output-dir data/private/scores
python -m genre_study.inference --help
```

The Jina adapters use custom upstream Python and require explicit `--trust-reviewed-code` with a pinned checkpoint. The original Jina Embeddings v4 cache did not record its commit, so fresh inference requires a reviewed commit supplied through `--revision`. Refer to the model cards for model-specific permissions. Jina CLIP v2 and m0 list CC BY-NC 4.0. The current Jina Embeddings v4 card specifies the Qwen Research License. Qwen lists Apache 2.0 for the reranker and Instruct checkpoints. Cover rights are a separate question. [Jina CLIP v2](https://huggingface.co/jinaai/jina-clip-v2) · [Jina m0](https://huggingface.co/jinaai/jina-reranker-m0) · [Jina Embeddings v4](https://huggingface.co/jinaai/jina-embeddings-v4#license) · [Qwen reranker](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) · [Qwen Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

## Attribution

Based on the original student notebook by **Andrey Chernov**. The portfolio revision used AI assistance to extract a standalone evaluation and inference workflow, replay archived scores, add paired comparisons and replace forced tagging with a selective decision policy. Model and dataset names identify external sources. The project is an independent academic study. [Original Qwen reranker implementation and paper](https://github.com/QwenLM/Qwen3-VL-Embedding/)
