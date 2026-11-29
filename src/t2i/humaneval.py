"""Blind human evaluation: build the rating material, then de-blind and summarise the ratings."""
from __future__ import annotations

import glob
import random
import textwrap
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

LABELS = ["A", "B", "C", "D"]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:  # pragma: no cover - very old Pillow
        return ImageFont.load_default()


def make_human_eval(items: Sequence[dict], config_ids: Sequence[str], images_root: str | Path,
                    out_dir: str | Path, n_items: int = 20, seed: int = 0, tile: int = 384) -> pd.DataFrame:
    """Create one composite image per prompt with the models shuffled and hidden behind A/B/C.

    Writes  items/item_XX.png, key.csv (the de-blinding key - do NOT show raters) and
    ratings_TEMPLATE.csv (copy it to ratings_<name>.csv and fill it in).
    """
    assert 2 <= len(config_ids) <= len(LABELS)
    out_dir, images_root = Path(out_dir), Path(images_root)
    (out_dir / "items").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen = rng.sample(list(items), min(n_items, len(items)))
    f_big, f_txt = _font(30), _font(20)
    key_rows, tmpl_rows = [], []
    for k, it in enumerate(chosen, start=1):
        order = list(config_ids)
        rng.shuffle(order)
        header = "\n".join(textwrap.wrap(f"Prompt: {it['prompt']}", width=78))
        head_h = 34 * (header.count("\n") + 1) + 16
        W = tile * len(order) + 10 * (len(order) + 1)
        canvas = Image.new("RGB", (W, head_h + tile + 70), "white")
        d = ImageDraw.Draw(canvas)
        d.multiline_text((10, 8), header, fill="black", font=f_txt, spacing=6)
        for j, cid in enumerate(order):
            im = Image.open(images_root / cid / f"{it['image_id']}.png").convert("RGB").resize((tile, tile))
            x = 10 + j * (tile + 10)
            canvas.paste(im, (x, head_h))
            d.text((x + tile // 2 - 10, head_h + tile + 12), LABELS[j], fill="black", font=f_big)
        item_id = f"{k:02d}"
        canvas.save(out_dir / "items" / f"item_{item_id}.png")
        key_rows.append(dict(item_id=item_id, image_id=it["image_id"], prompt=it["prompt"],
                             **{LABELS[j]: cid for j, cid in enumerate(order)}))
        tmpl_rows.append(dict(item_id=item_id, prompt=it["prompt"],
                              **{f"{LABELS[j]}_score": "" for j in range(len(order))}, best="", notes=""))
    key = pd.DataFrame(key_rows)
    key.to_csv(out_dir / "key.csv", index=False)
    pd.DataFrame(tmpl_rows).to_csv(out_dir / "ratings_TEMPLATE.csv", index=False)
    return key


def analyze_human_eval(human_dir: str | Path) -> dict:
    """De-blind every ratings_<name>.csv (TEMPLATE ignored) and summarise per configuration."""
    human_dir = Path(human_dir)
    key = pd.read_csv(human_dir / "key.csv", dtype={"item_id": str})
    files = [f for f in sorted(glob.glob(str(human_dir / "ratings_*.csv"))) if "TEMPLATE" not in f]
    long_rows, win_rows = [], []
    for f in files:
        rater = Path(f).stem.replace("ratings_", "")
        r = pd.read_csv(f, dtype={"item_id": str})
        m = r.merge(key, on="item_id", suffixes=("", "_key"))
        for _, row in m.iterrows():
            for lab in LABELS:
                col = f"{lab}_score"
                if col in m.columns and lab in m.columns and pd.notna(row.get(col)) and str(row.get(col)) != "":
                    s = float(row[col])
                    if not 1 <= s <= 5:
                        raise ValueError(f"{rater}: item {row['item_id']} score {s} outside 1-5")
                    long_rows.append(dict(rater=rater, item_id=row["item_id"], config_id=row[lab], score=s))
            best = str(row.get("best", "")).strip().upper()
            if best in LABELS and best in m.columns:
                win_rows.append(dict(rater=rater, item_id=row["item_id"], winner=row[best]))
            elif best:
                win_rows.append(dict(rater=rater, item_id=row["item_id"], winner="tie"))
    if not long_rows:
        return dict(n_raters=0, scores=pd.DataFrame(), wins=pd.DataFrame())
    long = pd.DataFrame(long_rows)
    per_item = long.groupby(["config_id", "item_id"])["score"].mean().reset_index()  # average raters first
    scores = per_item.groupby("config_id")["score"].agg(mean="mean", sem=lambda s: s.std(ddof=1) / np.sqrt(len(s)),
                                                         n_items="count").reset_index()
    wins = pd.DataFrame(win_rows)
    if len(wins):
        wins = wins.groupby("winner").size().rename("n_wins").reset_index()
        wins["share"] = wins["n_wins"] / wins["n_wins"].sum()
    return dict(n_raters=long["rater"].nunique(), scores=scores, wins=wins)
