# Local inputs and permissions

The evaluator uses a local snapshot instead of regenerating labels from live APIs. For historical reconstruction, the original notebook used SteamSpy's `genre` endpoint to rank titles by the lower bound of estimated owners, interleaved categories, and joined metadata by Steam app ID. The original snapshot and the downloaded covers are private inputs. A new query against a changing catalogue yields a new sample and should have a new report. Use authorized images and metadata and verify any redistribution rights before sharing real inputs or derived outputs. [Steam terms](https://store.steampowered.com/agreement/?l=english) · [SteamSpy API](https://steamspy.com/api.php)

Place local inputs under `data/private/`, which Git ignores.

| Input | Contract |
| --- | --- |
| `dataset.csv` | Required columns `appid` (unique positive integer) and `genres` (case-sensitive, pipe-delimited reference labels). Optional `is_indie` is boolean, and optional `split` contains `calibration` or `test`. Without `split`, the evaluator uses the original seed-42 20/80 partition for the manifest's order. Preserve exact row order when replaying the historical `dataset.csv`. Original extra columns are ignored. |
| `covers/` | Optional `<appid>.jpg` image files for inference. The loader applies EXIF orientation and converts to RGB. The model processor determines resolution and normalization. |
| `scores/` | One NPZ per model with `appids` and `S` of shape `(number of games, 9)`. Optional `prob` supplies the decision score matrix, `genres` names the columns, and `eligible` is a boolean shortlist for a cascade. Legacy NPZ omits `genres` and assumes the fixed order below. New inference writes it explicitly. For `vlm_qwen3vl2b.npz`, positive `prob` identifies emitted genres and `S` supplies their order. |

Genre order is `Action`, `Adventure`, `Casual`, `Massively Multiplayer`, `RPG`, `Racing`, `Simulation`, `Sports`, `Strategy`. The original coursework used none of the omitted rare categories above its minimum frequency threshold. For top-five cascades, generate or import the encoder and full reranker NPZ first, then run the following with their shared manifest.

```bash
python -m genre_study.inference qwen3vl_rr_all --manifest data/private/dataset.csv --base-scores data/private/scores/jina_clip_v2.npz --reranker-scores data/private/scores/qwen3vl_rr_all.npz --output-dir data/private/scores
```

Per-game predictions, cached API responses, cover art and model weights belong outside version control. Aggregates derived from the private snapshot are attributed in the report and require rights review before publication. Synthetic evaluation needs no data files.
