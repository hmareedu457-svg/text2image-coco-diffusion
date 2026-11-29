"""Figures for Milestone 3 (matplotlib only; readable labels, colour-blind-safe palette)."""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]  # Okabe-Ito


def _plt():
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path


def _wrap(s: str, width: int) -> str:
    return "\n".join(textwrap.wrap(str(s), width=width))


def plot_main_comparison(df: pd.DataFrame, path) -> Path:
    """Dot plots for FID, IS, KID and CLIPScore across the main configurations."""
    plt = _plt()
    labels = [_wrap(l, 16) for l in df["label"]]
    x = np.arange(len(df))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(df))]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))

    def dots(ax, col, err, title, better):
        # dot + error bar (not bars): a truncated bar axis would exaggerate small differences
        for xi, yi, ei, c in zip(x, df[col], df[err] if err in df else [0] * len(df), colors):
            ax.errorbar(xi, yi, yerr=None if not ei or np.isnan(ei) else ei, fmt="o", color=c,
                        markersize=9, capsize=5, elinewidth=1.6)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_xlim(-0.6, len(df) - 0.4)
        ax.margins(y=0.25)
        ax.set_title(f"{title}\n({better})", fontsize=10)

    dots(axs[0], "FID", "FID_sub_std", "FID", "lower is better; bars = subsample std")
    dots(axs[1], "IS_mean", "IS_std", "Inception Score", "higher is better; bars = split std")
    df = df.assign(KID_x1000=df["KID_mean"] * 1000, KID_std_x1000=df["KID_std"] * 1000)
    dots(axs[2], "KID_x1000", "KID_std_x1000", "KID (x1000)", "lower is better; bars = subset std")
    for j, (col, name) in enumerate([("clip_b32_mean", "CLIP B/32 (neutral)"), ("clip_l14_mean", "CLIP L/14")]):
        if col in df:
            axs[3].errorbar(x + (j - 0.5) * 0.18, df[col], yerr=df.get(col.replace("_mean", "_sem")), fmt="o",
                            markersize=8, capsize=4, label=name, color=PALETTE[3 + j])
    axs[3].set_xticks(x, labels, fontsize=8)
    axs[3].set_xlim(-0.6, len(df) - 0.4)
    axs[3].margins(y=0.25)
    axs[3].set_title("CLIPScore\n(higher is better; bars = SEM)", fontsize=10)
    axs[3].legend(fontsize=8, frameon=False)
    fig.suptitle("Model and embedding comparison at the reference guidance scale", y=1.04)
    fig.tight_layout()
    return _save(fig, path)


def plot_cfg_sensitivity(sweep: pd.DataFrame, path) -> Path:
    """Metric vs guidance scale, one line per model, plus the FID-vs-CLIPScore trade-off."""
    plt = _plt()
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
    models = list(dict.fromkeys(sweep["model"]))
    for mi, model in enumerate(models):
        d = sweep[sweep["model"] == model].sort_values("cfg")
        c = PALETTE[mi % len(PALETTE)]
        axs[0].errorbar(d["cfg"], d["FID"], yerr=d.get("FID_sub_std"), marker="o", color=c, label=model, capsize=3)
        axs[1].errorbar(d["cfg"], d["IS_mean"], yerr=d["IS_std"], marker="o", color=c, label=model, capsize=3)
        axs[2].errorbar(d["cfg"], d["clip_b32_mean"], yerr=d.get("clip_b32_sem"), marker="o", color=c,
                        label=model, capsize=3)
        axs[3].plot(d["clip_b32_mean"], d["FID"], marker="o", color=c, label=model)
        for _, r in d.iterrows():
            axs[3].annotate(f"{r['cfg']:g}", (r["clip_b32_mean"], r["FID"]), fontsize=8,
                            xytext=(4, 4), textcoords="offset points")
    for ax, t, yl in [(axs[0], "FID vs guidance scale", "FID (lower is better)"),
                      (axs[1], "Inception Score vs guidance scale", "IS (higher is better)"),
                      (axs[2], "CLIPScore (B/32) vs guidance scale", "CLIPScore (higher is better)")]:
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("guidance scale")
        ax.set_ylabel(yl)
    axs[3].set_title("Quality vs alignment trade-off\n(labels = guidance scale)", fontsize=10)
    axs[3].set_xlabel("CLIPScore B/32 (alignment, higher is better)")
    axs[3].set_ylabel("FID (lower is better)")
    axs[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def plot_clip_distributions(per_image: pd.DataFrame, labels: dict[str, str], path,
                            scorer: str = "clip_b32") -> Path:
    """Box plot of per-image CLIPScore for each configuration."""
    plt = _plt()
    order = list(labels)
    data = [per_image[(per_image.config_id == c) & (per_image.scorer == scorer)]["clipscore"].values for c in order]
    fig, ax = plt.subplots(figsize=(1.9 * len(order) + 2, 4.2))
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showmeans=True)
    for patch, c in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax.set_xticks(range(1, len(order) + 1), [_wrap(labels[c], 16) for c in order], fontsize=8)
    ax.set_ylabel("per-image CLIPScore")
    ax.set_title(f"Prompt-image alignment per image ({scorer}); triangle = mean")
    fig.tight_layout()
    return _save(fig, path)


def image_grid(paths: Sequence[Sequence[str | Path]], row_titles: Sequence[str], col_titles: Sequence[str],
               out_path, tile: float = 2.3, wrap: int = 34, suptitle: str | None = None) -> Path:
    """rows x cols grid of images; every title is real text at a readable size."""
    from PIL import Image
    plt = _plt()
    nr, nc = len(paths), len(paths[0])
    fig, axs = plt.subplots(nr, nc, figsize=(tile * nc + 2.6, tile * nr + 0.8), squeeze=False)
    for r in range(nr):
        for c in range(nc):
            ax = axs[r][c]
            p = paths[r][c]
            ax.axis("off")
            if p is not None and Path(p).exists():
                ax.imshow(Image.open(p).convert("RGB"))
            else:
                ax.text(0.5, 0.5, "missing", ha="center", va="center")
            if r == 0:
                ax.set_title(_wrap(col_titles[c], 18), fontsize=9)
            if c == 0:
                ax.text(-0.05, 0.5, _wrap(row_titles[r], wrap), transform=ax.transAxes, ha="right",
                        va="center", fontsize=8)
    if suptitle:
        fig.suptitle(suptitle, y=1.0)
    fig.tight_layout()
    return _save(fig, out_path)


def thumb(path, max_width: int = 1100):
    """Downscaled copy for display in a notebook (the full-size file stays on disk).

    Embedding full-resolution figures made the executed notebook 41 MB.
    """
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
    return im
