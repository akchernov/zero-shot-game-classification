"""Optional local inference and top-five reranking on authorized cover files."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .data import GENRES, SEED, VLM, Scores, read_manifest, read_scores
from .metrics import genre_ap, top_k


@dataclass(frozen=True)
class Model:
    repository: str
    revision: str | None
    kind: str
    remote_code: bool = False


MODELS = {
    "clip_large": Model("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41", "encoder"),
    "siglip2_so400m": Model("google/siglip2-so400m-patch14-384", "e8e487298228002f3d8a82e0cd5c8ea9c567f57f", "encoder"),
    "jina_clip_v2": Model("jinaai/jina-clip-v2", "e10d47f5691d0454a0fb5d13f46f2199b74cb436", "encoder", True),
    "jina_emb_v4": Model("jinaai/jina-embeddings-v4", None, "encoder", True),
    "jina_m0_all": Model("jinaai/jina-reranker-m0", "94bfe0aeb2d4dd7978362699cddd5893d4e0adc8", "reranker", True),
    "qwen3vl_rr_all": Model("Qwen/Qwen3-VL-Reranker-2B", "4bd860ac4f15ad1897a214615cccc700f8f71818", "reranker"),
    VLM: Model("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203", "list"),
}
TEMPLATES = ("a {} video game", "cover art of a {} video game", "the Steam store banner of a {} game")
DESCRIPTORS = tuple({"Massively Multiplayer": "massively multiplayer online (MMO)",
                     "RPG": "role-playing (RPG)"}.get(genre, genre.lower()) for genre in GENRES)


def load_image(path):
    """Decode one cover, apply orientation metadata and release the file handle."""
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def parse_genres(response):
    """Parse JSON or a single fenced JSON block and preserve the generated order."""
    text = response.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.removeprefix("```").removesuffix("```").strip()
        text = text.removeprefix("json").strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("genres"), list):
        return []
    canon = {g.lower(): g for g in GENRES}
    labels = [canon[label.strip().lower()] for label in payload["genres"]
              if isinstance(label, str) and label.strip().lower() in canon]
    return list(dict.fromkeys(labels))[:4]


def l2_normalize(values):
    values = np.asarray(values, dtype=float)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or np.any(norm == 0):
        raise ValueError("Embedding rows must be finite and nonzero.")
    return values / norm


def choose_prompt(image_vectors, text_vectors, dataset):
    """Compare candidate prompts and an embedding ensemble on calibration games."""
    text = [l2_normalize(vectors) for vectors in text_vectors]
    text.append(l2_normalize(np.mean(text, axis=0)))
    images = l2_normalize(image_vectors)
    variants = [images @ matrix.T for matrix in text]
    cal = dataset.calibration
    y_cal = dataset.truth[cal]
    weights = np.ones((1, len(cal)))
    winner = int(np.argmax([genre_ap(matrix[cal], y_cal, weights).mean() for matrix in variants]))
    scores = variants[winner]
    spread = np.maximum(scores.std(axis=1, keepdims=True), 1e-9)
    z = (scores - scores.mean(axis=1, keepdims=True)) / spread
    mapping = LogisticRegression(C=1e4, max_iter=1000).fit(z[cal].reshape(-1, 1), y_cal.ravel())
    return Scores(scores, expit(mapping.coef_[0, 0] * z + mapping.intercept_[0]))


def cascade(base: Scores, reranker: Scores, k: int = 5) -> Scores:
    """Keep base order outside the shortlist and allow tags only within it."""
    shortlist = top_k(base.rank, k)
    below = base.rank - base.rank.max() + reranker.rank.min() - 1.0
    return Scores(np.where(shortlist, reranker.rank, below), np.where(shortlist, reranker.decisions, 0.0),
                  eligible=shortlist)


def _as_numpy(value):
    if isinstance(value, (list, tuple)):
        return np.stack([_as_numpy(row) for row in value])
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    for key in ("image_embeds", "text_embeds", "pooler_output"):
        if getattr(value, key, None) is not None:
            return _as_numpy(getattr(value, key))
    return np.asarray(value)


def encode(name, model, processor, paths, device, dtype, batch_size, dataset):
    """Compute model-specific embeddings and evaluate the calibration templates."""
    def group(batch):
        if name == "jina_clip_v2":
            return model.encode_image(batch, truncate_dim=None)
        if name == "jina_emb_v4":
            return model.encode_image(images=batch, task="retrieval", batch_size=len(batch))
        pixels = processor(images=batch, return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
        return model.get_image_features(pixel_values=pixels)

    def prompts(text):
        if name == "jina_clip_v2":
            return model.encode_text(text, task="retrieval.query", truncate_dim=None)
        if name == "jina_emb_v4":
            return model.encode_text(texts=text, task="retrieval", prompt_name="query", batch_size=len(text))
        options = {"padding": True}
        if name == "siglip2_so400m":
            text = [p.lower() for p in text]
            options = {"padding": "max_length", "max_length": 64, "truncation": True}
        return model.get_text_features(**processor(text=text, return_tensors="pt", **options).to(device))

    images = np.concatenate([_as_numpy(group([load_image(path) for path in paths[start : start + batch_size]]))
                             for start in range(0, len(paths), batch_size)])
    texts = [_as_numpy(prompts([pattern.format(desc) for desc in DESCRIPTORS])) for pattern in TEMPLATES]
    return choose_prompt(images, texts, dataset)


def qwen_rerank(model, processor, paths, device):
    """Use the yes/no last-token convention of the Qwen reranker model card."""
    system = ('Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
              'Note that the answer can only be "yes" or "no".')
    instructions = "Given a video game genre, judge whether the video game cover image matches this genre."
    vocab = processor.tokenizer.get_vocab()
    head = model.lm_head.weight
    projection = head[vocab["yes"]].float() - head[vocab["no"]].float()
    prompts = [processor.apply_chat_template([
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "text", "text": f"<Instruct>: {instructions}<Query>:a {desc} video game\n<Document>:"}, {"type": "image"}]},
    ], tokenize=False, add_generation_prompt=True) for desc in DESCRIPTORS]
    rows = []
    for path in paths:
        inputs = processor(text=prompts, images=[load_image(path)] * len(GENRES),
                           padding=True, return_tensors="pt").to(device)
        hidden = model.model(**inputs).last_hidden_state[:, -1].float()
        rows.append(_as_numpy((hidden @ projection).sigmoid()))
    return np.asarray(rows)


def qwen_lists(model, processor, paths, device, batch_size):
    prompt = processor.apply_chat_template([{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "This is the Steam store header image of a video game. "
        f"Which of these genres does the game belong to: {', '.join(GENRES)}? "
        'Choose 1 to 4 genres from this list only, the most likely first. Answer only with JSON like {"genres": ["Action", "RPG"]}.'},
    ]}], tokenize=False, add_generation_prompt=True)
    result = np.zeros((len(paths), len(GENRES)))
    for start in range(0, len(paths), batch_size):
        covers = [load_image(path) for path in paths[start : start + batch_size]]
        inputs = processor(text=[prompt] * len(covers), images=covers, padding=True, return_tensors="pt").to(device)
        tokens = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        texts = processor.batch_decode(tokens[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, response in enumerate(texts, start):
            labels = parse_genres(response)
            for rank, label in enumerate(labels):
                result[i, GENRES.index(label)] = len(labels) - rank
    return Scores(result, (result > 0).astype(float), list_only=True)


def run_inference(args, dataset):
    spec = MODELS[args.model]
    revision = args.revision or spec.revision
    if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Supply a full 40-character model commit via --revision.")
    if spec.remote_code and not args.trust_reviewed_code:
        raise ValueError("Review upstream model code at the pinned commit before opting into --trust-reviewed-code.")
    paths = [args.images / f"{appid}.jpg" for appid in dataset.ids]
    missing = sum(not p.is_file() for p in paths)
    if missing:
        raise ValueError(f"{missing} of {len(paths)} authorized local covers are missing.")

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoProcessor, CLIPModel, Qwen3VLForConditionalGeneration

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use --device cpu for small authorized inputs.")
    torch.manual_seed(SEED)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    options = dict(revision=revision, local_files_only=not args.download)
    cls = Qwen3VLForConditionalGeneration if args.model in (VLM, "qwen3vl_rr_all") else CLIPModel if args.model == "clip_large" else AutoModel
    if cls == Qwen3VLForConditionalGeneration:
        options["attn_implementation"] = "sdpa"
    model = cls.from_pretrained(spec.repository, torch_dtype=dtype, use_safetensors=True,
                                trust_remote_code=spec.remote_code, **options).to(args.device).eval()
    options.pop("attn_implementation", None)
    processor = None
    if args.model == "qwen3vl_rr_all":
        reference = MODELS[VLM]
        processor = AutoProcessor.from_pretrained(reference.repository, revision=reference.revision,
                                                   local_files_only=not args.download, padding_side="left")
        template = hf_hub_download(spec.repository, "chat_template.jinja", **options)
        processor.chat_template = Path(template).read_text(encoding="utf-8")
    elif not spec.remote_code:
        processor = AutoProcessor.from_pretrained(spec.repository, **options)
        if spec.kind == "list":
            processor.tokenizer.padding_side = "left"
    if args.model == "jina_emb_v4":
        loaded = any("lora_B" in name and "retrieval" in name and parameter.detach().abs().sum().item() > 0
                     for name, parameter in model.named_parameters())
        if not loaded:
            raise RuntimeError("Jina v4 retrieval LoRA weights did not load.")
    with torch.inference_mode():
        if spec.kind == "encoder":
            return encode(args.model, model, processor, paths, args.device, dtype, args.batch_size, dataset)
        if spec.kind == "list":
            return qwen_lists(model, processor, paths, args.device, args.batch_size)
        if spec.remote_code:
            queries = [TEMPLATES[0].format(desc) for desc in DESCRIPTORS]
            rank = np.array([model.compute_score([[query, str(path)] for query in queries],
                                                 max_length=1024, doc_type="image") for path in paths])
            if rank.min() < 0 or rank.max() > 1:
                rank = expit(rank)
        else:
            rank = qwen_rerank(model, processor, paths, args.device)
        return Scores(rank, rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--revision")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--trust-reviewed-code", action="store_true")
    parser.add_argument("--base-scores", type=Path, help="Existing encoder NPZ for a top-five cascade.")
    parser.add_argument("--reranker-scores", type=Path, help="Existing full reranker NPZ for a top-five cascade.")
    args = parser.parse_args()
    dataset = read_manifest(args.manifest)
    name = args.model
    if args.base_scores or args.reranker_scores:
        if not (args.base_scores and args.reranker_scores and MODELS[name].kind == "reranker"):
            parser.error("A cascade requires a reranker model and both score files.")
        scores = cascade(read_scores(args.base_scores, dataset.ids), read_scores(args.reranker_scores, dataset.ids))
        name = f"{args.base_scores.stem}+{name.removesuffix('_all')}"
    else:
        if args.images is None or args.batch_size < 1:
            parser.error("Local inference requires --images and a positive batch size.")
        scores = run_inference(args, dataset)
    if scores.rank.shape != dataset.truth.shape or any(not np.isfinite(s).all() for s in (scores.rank, scores.decisions)):
        raise ValueError("Inference must return one finite score for each game and genre.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {"appids": dataset.ids, "genres": np.array(GENRES), "S": scores.rank, "prob": scores.decisions}
    if scores.eligible is not None:
        arrays["eligible"] = scores.eligible
    np.savez_compressed(args.output_dir / f"{name}.npz", **arrays)


if __name__ == "__main__":
    main()
