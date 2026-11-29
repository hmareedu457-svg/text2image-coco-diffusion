"""Milestone 3 benchmark: paired generation across models/settings + distribution metrics.

Design rules (they exist because of problems seen in Milestone 2):
  * every image has its own row in ONE log, written immediately (crash-safe) and never duplicated
  * the scheduler is built once per loaded pipeline and a hash of its config is logged,
    so a setting can never silently leak from one run into the next
  * seeds are paired: prompt i always gets seed ``base_seed + i`` in every configuration,
    so models/settings are compared on identical initial noise
  * heavy libraries (torch, diffusers, torchmetrics) are imported lazily, so the bookkeeping
    code can be unit-tested on a machine without a GPU
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image

# NOTE: the original stabilityai/stable-diffusion-2-1-base repo has been removed from Hugging Face (404).
# sd2-community hosts a mirror of that release (not affiliated with Stability AI).
MODELS = {
    "sd15": dict(
        model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        name="SD 1.5",
        text_encoder="OpenAI CLIP ViT-L/14",
    ),
    "sd21": dict(
        model_id="sd2-community/stable-diffusion-2-1-base",
        name="SD 2.1-base",
        text_encoder="OpenCLIP ViT-H/14",
    ),
}
CFG_VALUES = (3.0, 5.0, 7.5, 10.0, 12.0)
CLIP_SCORERS = {  # B/32 is "neutral": neither SD version conditions on it
    "clip_b32": "openai/clip-vit-base-patch32",
    "clip_l14": "openai/clip-vit-large-patch14",  # same encoder SD 1.5 uses (continuity with M1/M2)
}
LOG_FIELDS = [
    "config_id", "model_key", "cfg", "clip_skip", "steps", "image_id", "seed",
    "prompt", "seconds", "scheduler_hash", "path", "note",
]


# ----------------------------------------------------------------------------- configs
@dataclass(frozen=True)
class RunConfig:
    model_key: str
    cfg: float = 7.5
    clip_skip: Optional[int] = None  # diffusers semantics: 1 = use the pre-final CLIP layer
    steps: int = 30

    @property
    def cid(self) -> str:
        skip = f"_skip{self.clip_skip}" if self.clip_skip else ""
        return f"{self.model_key}{skip}_cfg{self.cfg:g}".replace(".", "p")

    @property
    def label(self) -> str:
        skip = f", CLIP-skip {self.clip_skip}" if self.clip_skip else ""
        return f"{MODELS[self.model_key]['name']}{skip} (CFG {self.cfg:g})"


def build_plan(main_cfg: float = 7.5, cfg_values: Sequence[float] = CFG_VALUES,
               sweep_models: Sequence[str] = ("sd15", "sd21")):
    """Return (main_configs, sweep_configs).

    main  : the model / embedding comparison at the reference guidance scale
    sweep : the *other* guidance scales for each model (the reference scale comes from main)
    """
    main = [RunConfig("sd15", main_cfg), RunConfig("sd15", main_cfg, clip_skip=1), RunConfig("sd21", main_cfg)]
    sweep = [RunConfig(m, c) for m in sweep_models for c in cfg_values if c != main_cfg]
    return main, sweep


def curve_configs(model_key: str, main: Sequence[RunConfig], sweep: Sequence[RunConfig]) -> list[RunConfig]:
    """All plain (no CLIP-skip) configs of one model, sorted by guidance scale."""
    cfgs = [c for c in list(main) + list(sweep) if c.model_key == model_key and not c.clip_skip]
    return sorted(cfgs, key=lambda c: c.cfg)


# ------------------------------------------------------------------------------- data
def select_eval_items(metadata: list[dict], n: int, splits: Sequence[str] = ("test",),
                      seed: int = 42, base_seed: int = 1000) -> list[dict]:
    """Deterministic list of (image_id, prompt, real image file, generation seed).

    The order is a seeded shuffle, so the first k items are a random subset -
    sweeps can reuse a prefix of the main set and stay paired with it.
    """
    rows = sorted((dict(r) for r in metadata if r["split"] in splits), key=lambda r: r["image_id"])
    random.Random(seed).shuffle(rows)
    items = []
    for i, r in enumerate(rows[:n]):
        items.append(dict(image_id=int(r["image_id"]), prompt=r["caption"], real_file=r["file"],
                          seed=base_seed + i))
    return items


def items_from_prompt_file(path: str | Path) -> list[dict]:
    """The 5 fixed qualitative prompts from Milestone 1 (prompts/test_prompts.json)."""
    raw = json.loads(Path(path).read_text())
    return [dict(image_id=f"fixed{int(p['id']):02d}", prompt=p["prompt"], seed=int(p["seed"])) for p in raw]


# ------------------------------------------------------------------------- generation
def get_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def scheduler_hash(pipe) -> str:
    """Hash of the sampler settings that matter.

    Private keys (``_use_default_values``, ``_class_name`` ...) are ignored: diffusers stores
    ``_use_default_values`` as a list built from a set, so its order changes between Python
    sessions and used to make identical samplers hash differently.
    """
    cfg = {k: v for k, v in dict(pipe.scheduler.config).items() if not str(k).startswith("_")}
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def load_sd(model_key: str, device: str, safety_checker: bool = False):
    """Load one SD pipeline with DPM-Solver++ built ONCE from the model's own config."""
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    kw = dict(torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    if not safety_checker:
        kw.update(safety_checker=None, requires_safety_checker=False)
    pipe = StableDiffusionPipeline.from_pretrained(MODELS[model_key]["model_id"], **kw)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++")
    pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def unload(pipe) -> None:
    import torch
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def append_log(log_path: str | Path, row: dict) -> None:
    log_path = Path(log_path)
    new = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def image_path(out_dir: str | Path, config: RunConfig, image_id) -> Path:
    return Path(out_dir) / config.cid / f"{image_id}.png"


def _final_layer_norm(text_encoder):
    """Find the text encoder's final LayerNorm by name.

    transformers 5 reorganised ``CLIPTextModel`` (``text_model`` no longer exists), which breaks
    diffusers' own ``clip_skip`` path, so we locate the module by name instead of a fixed path.
    """
    found = [m for n, m in text_encoder.named_modules() if n.split(".")[-1] == "final_layer_norm"]
    if not found:
        raise AttributeError("no final_layer_norm found in the text encoder")
    return found[-1]


def clip_skip_embeds(pipe, prompt: str, clip_skip: int):
    """(conditional, unconditional) prompt embeddings with CLIP-skip, built without diffusers' clip_skip.

    Mirrors diffusers' semantics: the conditional embedding is the hidden state ``clip_skip`` layers
    before the last, passed through the final LayerNorm; the unconditional (empty-prompt) embedding
    stays at the last layer, exactly as in diffusers.
    """
    import torch

    tok, enc = pipe.tokenizer, pipe.text_encoder

    def ids(text):
        return tok([text], padding="max_length", max_length=tok.model_max_length, truncation=True,
                   return_tensors="pt").input_ids.to(enc.device)

    with torch.no_grad():
        out = enc(ids(prompt), output_hidden_states=True)
        cond = _final_layer_norm(enc)(out.hidden_states[-(clip_skip + 1)])
        uncond = enc(ids(""))[0]
    return cond, uncond


def generate_images(pipe, config: RunConfig, items: Sequence[dict], out_dir: str | Path,
                    log_path: str | Path, generator_factory: Optional[Callable[[int], object]] = None,
                    resume: bool = True, size: int = 512, note: str = "", sched_hash: str = "",
                    progress: bool = True, embed_fn: Optional[Callable] = None) -> int:
    """Generate one image per item. Existing files are skipped (resume), so reruns are safe."""
    if generator_factory is None:
        import torch
        generator_factory = lambda s: torch.Generator(device="cpu").manual_seed(int(s))  # noqa: E731
    (Path(out_dir) / config.cid).mkdir(parents=True, exist_ok=True)
    todo = [it for it in items if not (resume and image_path(out_dir, config, it["image_id"]).exists())]
    iterator: Iterable = todo
    if progress and todo:
        try:
            from tqdm.auto import tqdm
            iterator = tqdm(todo, desc=config.label)
        except Exception:
            pass
    for it in iterator:
        kwargs = dict(num_inference_steps=config.steps, guidance_scale=float(config.cfg),
                      height=size, width=size, generator=generator_factory(it["seed"]))
        if config.clip_skip:
            cond, uncond = (embed_fn or clip_skip_embeds)(pipe, it["prompt"], config.clip_skip)
            kwargs.update(prompt_embeds=cond, negative_prompt_embeds=uncond)
        else:
            kwargs["prompt"] = it["prompt"]
        t0 = time.perf_counter()
        img = pipe(**kwargs).images[0]
        dt = time.perf_counter() - t0
        path = image_path(out_dir, config, it["image_id"])
        img.save(path)
        append_log(log_path, dict(
            config_id=config.cid, model_key=config.model_key, cfg=config.cfg,
            clip_skip=config.clip_skip or "", steps=config.steps, image_id=it["image_id"],
            seed=it["seed"], prompt=it["prompt"], seconds=round(dt, 2), scheduler_hash=sched_hash,
            path=str(path), note=note))
    return len(todo)


def mean_seconds(log_path: str | Path) -> dict[str, float]:
    """Mean seconds per image per config (qualitative-panel rows excluded)."""
    df = pd.read_csv(log_path)
    df = df[df["note"].fillna("") != "qualitative_panel"]
    return df.groupby("config_id")["seconds"].mean().round(2).to_dict()


def estimate_hours(n_images: dict[str, int], sec_per_image: dict[str, float]) -> float:
    """n_images: config model_key -> image count."""
    return sum(n * sec_per_image[m] for m, n in n_images.items()) / 3600


# ----------------------------------------------------------------------------- images
def load_images(paths: Sequence[str | Path]) -> list[Image.Image]:
    return [Image.open(p).convert("RGB") for p in paths]


def to_uint8_tensor(images: Sequence[Image.Image]):
    import torch
    arr = np.stack([np.asarray(im.convert("RGB")) for im in images])  # N,H,W,3
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()      # N,3,H,W uint8


# ----------------------------------------------------------------------------- metrics
def _chunks(t, n):
    for i in range(0, len(t), n):
        yield t[i:i + n]


class MetricSuite:
    """FID / KID / Inception Score against ONE fixed real image set.

    Real-image statistics are computed once. NOTE: with fewer than 2048 images the Inception
    covariance is rank-deficient, so FID is biased upward and only comparable between runs that
    use the same N and the same real set. KID is added because it is unbiased for small N.
    """

    def __init__(self, real_u8, device: str, kid_subset: int = 50, kid_subsets: int = 50,
                 is_splits: int = 5, batch: int = 50, seed: int = 0):
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance

        self.device, self.batch, self.seed = device, batch, seed
        n = len(real_u8)
        self.n_real = n
        self.is_splits = max(1, min(is_splits, n // 2))
        self.fid = FrechetInceptionDistance(feature=2048, reset_real_features=False, normalize=False).to(device)
        self.kid = KernelInceptionDistance(subset_size=max(2, min(kid_subset, n - 1)), subsets=kid_subsets,
                                           reset_real_features=False, normalize=False).to(device)
        for b in _chunks(real_u8, batch):
            self.fid.update(b.to(device), real=True)
            self.kid.update(b.to(device), real=True)

    def evaluate(self, fake_u8, n_subsamples: int = 5, frac: float = 0.8) -> dict:
        from torchmetrics.image.inception import InceptionScore

        n = len(fake_u8)
        self.fid.reset()
        self.kid.reset()
        for b in _chunks(fake_u8, self.batch):
            self.fid.update(b.to(self.device), real=False)
            self.kid.update(b.to(self.device), real=False)
        fid = float(self.fid.compute())
        kid_m, kid_s = self.kid.compute()

        is_metric = InceptionScore(splits=self.is_splits, normalize=False).to(self.device)
        for b in _chunks(fake_u8, self.batch):
            is_metric.update(b.to(self.device))
        is_m, is_s = is_metric.compute()

        subs = []
        rng = np.random.default_rng(self.seed)
        for _ in range(n_subsamples):
            idx = torch_tensor(rng.choice(n, size=max(2, int(frac * n)), replace=False))
            self.fid.reset()
            for b in _chunks(fake_u8[idx], self.batch):
                self.fid.update(b.to(self.device), real=False)
            subs.append(float(self.fid.compute()))
        self.fid.reset()
        self.kid.reset()
        return dict(
            n_images=n, FID=fid,
            FID_sub_mean=float(np.mean(subs)) if subs else np.nan,
            FID_sub_std=float(np.std(subs, ddof=1)) if len(subs) > 1 else np.nan,
            IS_mean=float(is_m), IS_std=float(is_s),
            KID_mean=float(kid_m), KID_std=float(kid_s),
        )


def torch_tensor(x):
    import torch
    return torch.as_tensor(np.asarray(x), dtype=torch.long)


def clip_score_array(images, prompts, model, processor) -> np.ndarray:
    """Per-image CLIPScore = 100 * max(cos, 0) (same definition as Milestones 1-2)."""
    from .evaluate import clip_scores
    return np.asarray(clip_scores(list(images), list(prompts), model, processor), dtype=float)


# ---------------------------------------------------------------------------- statistics
def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 10000,
                          seed: int = 0, alpha: float = 0.05) -> dict:
    """Bootstrap CI of mean(a - b) over prompts (a and b are paired by prompt)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 1
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return dict(mean_diff=float(d.mean()), ci_low=float(lo), ci_high=float(hi),
                excludes_zero=bool(lo > 0 or hi < 0), n=len(d))


# -------------------------------------------------------------------------------- tables
def assemble_table(configs: Sequence[RunConfig], metrics: dict[str, dict],
                   clip: dict[str, dict[str, np.ndarray]], seconds: dict[str, float]) -> pd.DataFrame:
    rows = []
    for c in configs:
        m = metrics[c.cid]
        row = dict(config_id=c.cid, label=c.label, model=MODELS[c.model_key]["name"],
                   text_encoder=MODELS[c.model_key]["text_encoder"], cfg=c.cfg,
                   clip_skip=c.clip_skip or 0, **m)
        for scorer, arrs in clip.items():
            if c.cid in arrs:
                row[f"{scorer}_mean"] = float(np.mean(arrs[c.cid]))
                row[f"{scorer}_sem"] = float(np.std(arrs[c.cid], ddof=1) / np.sqrt(len(arrs[c.cid])))
        row["sec_per_image"] = seconds.get(c.cid, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------- orchestration
def run_generation(main, sweep, items_main, items_sweep, panel_items, images_dir, panel_dir, log_path,
                   device: str, run_models: Sequence[str] = ("sd15", "sd21"), safety_checker: bool = False,
                   load_fn=None, unload_fn=None, hash_fn=None, generator_factory=None, size: int = 512,
                   embed_fn=None) -> dict:
    """Generate everything for the models in ``run_models``; one pipeline in memory at a time.

    Returns {model_key: scheduler_hash}. Safe to re-run: finished images are skipped.
    """
    load_fn, unload_fn, hash_fn = load_fn or load_sd, unload_fn or unload, hash_fn or scheduler_hash
    hashes = {}
    for mk in run_models:
        pipe = load_fn(mk, device, safety_checker)
        sh = hash_fn(pipe)
        hashes[mk] = sh
        jobs = [(c, items_main) for c in main if c.model_key == mk] + \
               [(c, items_sweep) for c in sweep if c.model_key == mk]
        for c, items in jobs:
            generate_images(pipe, c, items, images_dir, log_path, generator_factory, size=size, sched_hash=sh,
                            embed_fn=embed_fn)
            generate_images(pipe, c, panel_items, panel_dir, log_path, generator_factory, size=size,
                            sched_hash=sh, note="qualitative_panel", embed_fn=embed_fn)
        unload_fn(pipe)
    return hashes


def missing_images(configs_n: Sequence[tuple], items: Sequence[dict], images_dir) -> list[str]:
    """configs_n = [(RunConfig, n)]. Returns the paths that should exist but do not."""
    return [str(image_path(images_dir, c, it["image_id"])) for c, n in configs_n for it in items[:n]
            if not image_path(images_dir, c, it["image_id"]).exists()]


def evaluate_distribution(configs: Sequence[RunConfig], items: Sequence[dict], n: int, images_dir, data_dir,
                          device: str, suite_cls=None, tensorize=None) -> dict[str, dict]:
    """FID / IS / KID of the first ``n`` images of each config vs the matching real images."""
    suite_cls, tensorize = suite_cls or MetricSuite, tensorize or to_uint8_tensor
    use = list(items[:n])
    real = tensorize(load_images([Path(data_dir) / it["real_file"] for it in use]))
    suite = suite_cls(real, device)
    out = {}
    for c in configs:
        fake = tensorize(load_images([image_path(images_dir, c, it["image_id"]) for it in use]))
        out[c.cid] = suite.evaluate(fake)
    return out


def evaluate_clip(configs_n: Sequence[tuple], items: Sequence[dict], images_dir, scorers: dict[str, str],
                  device: str, load_clip_fn=None, score_fn=None):
    """Per-image CLIPScore for every (config, n) with every scorer.

    Returns ({scorer: {config_id: array}}, long DataFrame[config_id, image_id, scorer, clipscore]).
    """
    if load_clip_fn is None:
        from .evaluate import load_clip as load_clip_fn  # noqa: N813
    score_fn = score_fn or clip_score_array
    arrays: dict[str, dict[str, np.ndarray]] = {}
    rows = []
    for scorer, model_id in scorers.items():
        model, proc = load_clip_fn(model_id, device)
        arrays[scorer] = {}
        for c, n in configs_n:
            use = list(items[:n])
            imgs = load_images([image_path(images_dir, c, it["image_id"]) for it in use])
            arr = score_fn(imgs, [it["prompt"] for it in use], model, proc)
            arrays[scorer][c.cid] = arr
            rows += [dict(config_id=c.cid, image_id=it["image_id"], scorer=scorer, clipscore=float(v))
                     for it, v in zip(use, arr)]
        del model
    return arrays, pd.DataFrame(rows)
