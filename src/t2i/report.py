"""Turn the computed tables into draft Results text.

Every sentence is derived from the numbers, and every ranking states whether the gap is larger
than the subsample spread. The output is a starting point for the team to edit - not a conclusion.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def df_to_markdown(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    cols = list(df.columns)
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "-" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _stable(a_val: float, b_val: float, a_std: float, b_std: float) -> str:
    gap = abs(a_val - b_val)
    spread = np.nanmax([a_std, b_std])
    if np.isnan(spread):
        return "the subsample spread was not available"
    if gap > 2 * spread:
        return f"a gap of {gap:.2f}, more than twice the subsample std ({spread:.2f})"
    return f"a gap of {gap:.2f}, within about twice the subsample std ({spread:.2f}), so treat it as a tie"


def main_comparison_text(main: pd.DataFrame) -> str:
    d = main.sort_values("FID").reset_index(drop=True)
    best, second = d.iloc[0], d.iloc[1]
    out = [f"Ranked by FID (lower is better), the order was: " +
           " < ".join(f"{r.label} ({r.FID:.1f})" for r in d.itertuples()) + ". " +
           f"The top two differ by {_stable(best.FID, second.FID, best.FID_sub_std, second.FID_sub_std)}."]
    i = main.loc[main["IS_mean"].idxmax()]
    out.append(f"The highest Inception Score was {i['IS_mean']:.2f} +/- {i['IS_std']:.2f} ({i['label']}).")
    k = main.loc[main["KID_mean"].idxmin()]
    out.append(f"The lowest KID was {k['KID_mean'] * 1000:.2f} x 10^-3 ({k['label']}); KID is unbiased at small N, "
               "so it is a useful cross-check on FID.")
    if "clip_b32_mean" in main:
        c = main.loc[main["clip_b32_mean"].idxmax()]
        out.append(f"Prompt alignment (CLIPScore with the neutral B/32 scorer) was highest for {c['label']} "
                   f"({c['clip_b32_mean']:.2f}).")
    return " ".join(out)


def cfg_text(sweep: pd.DataFrame) -> str:
    out = []
    for model, d in sweep.groupby("model", sort=False):
        d = d.sort_values("cfg")
        f = d.loc[d["FID"].idxmin()]
        s = f"{model}: FID was lowest at guidance {f['cfg']:g} ({f['FID']:.1f})"
        if "clip_b32_mean" in d:
            c = d.loc[d["clip_b32_mean"].idxmax()]
            s += f", while CLIPScore (B/32) peaked at {c['cfg']:g} ({c['clip_b32_mean']:.2f})"
            s += ("; optimising fidelity and alignment therefore pointed to the same setting."
                  if c["cfg"] == f["cfg"] else "; fidelity and alignment preferred different settings.")
        i = d.loc[d["IS_mean"].idxmax()]
        s += f" The Inception Score was highest at {i['cfg']:g} ({i['IS_mean']:.2f})."
        out.append(s)
    return " ".join(out)


def embedding_text(main: pd.DataFrame, boot: dict | None) -> str:
    last = main[(main.model == "SD 1.5") & (main.clip_skip == 0)]
    skip = main[(main.model == "SD 1.5") & (main.clip_skip > 0)]
    if last.empty or skip.empty:
        return ""
    a, b = last.iloc[0], skip.iloc[0]
    s = (f"Within SD 1.5, using the pre-final CLIP layer instead of the last layer changed FID from "
         f"{a.FID:.1f} to {b.FID:.1f} and CLIPScore (B/32) from {a['clip_b32_mean']:.2f} to {b['clip_b32_mean']:.2f}.")
    if boot and "skip_vs_last" in boot:
        r = boot["skip_vs_last"]
        s += (f" The paired CLIPScore difference (skip - last) was {r['mean_diff']:+.2f} "
              f"(95% bootstrap CI {r['ci_low']:+.2f} to {r['ci_high']:+.2f}), "
              + ("which excludes zero." if r["excludes_zero"] else "which includes zero, so the data do not show a reliable difference."))
    return s


def write_results_markdown(path, main: pd.DataFrame, sweep: pd.DataFrame, boot: dict | None = None,
                           human: dict | None = None, n_main: int | None = None, n_sweep: int | None = None) -> Path:
    cols = ["label", "n_images", "FID", "FID_sub_std", "IS_mean", "IS_std", "KID_mean", "KID_std",
            "clip_b32_mean", "clip_l14_mean", "sec_per_image"]
    main = main.assign(KID_x1000=main["KID_mean"] * 1000, KID_std_x1000=main["KID_std"] * 1000)
    cols = [c for c in cols if c not in ("KID_mean", "KID_std")]
    cols[cols.index("IS_std") + 1:cols.index("IS_std") + 1] = ["KID_x1000", "KID_std_x1000"]
    t_main = main[[c for c in cols if c in main]].copy()
    t_sweep = sweep[["label", "n_images", "cfg", "FID", "FID_sub_std", "IS_mean", "IS_std", "clip_b32_mean"]].copy()
    parts = ["# Milestone 3 - draft results (auto-generated, edit before use)\n",
             "## Model and embedding comparison\n", df_to_markdown(t_main), "", main_comparison_text(main), "",
             embedding_text(main, boot), "",
             "## Guidance-scale sensitivity\n", df_to_markdown(t_sweep), "", cfg_text(sweep), ""]
    if boot:
        parts += ["## Paired bootstrap on CLIPScore (B/32), 95% CI of the mean difference\n"]
        for name, r in boot.items():
            parts.append(f"- {name}: {r['mean_diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
                         f"({'excludes' if r['excludes_zero'] else 'includes'} 0, n={r['n']})")
        parts.append("")
    if human and human.get("n_raters", 0) > 0:
        parts += [f"## Blind human ratings ({human['n_raters']} raters, 1-5 prompt alignment)\n",
                  df_to_markdown(human["scores"]), ""]
        if len(human["wins"]):
            parts += ["Votes for 'best':", "", df_to_markdown(human["wins"]), ""]
    parts += ["## Caveats to state in the report\n",
              f"- FID uses N={n_main} generated vs {n_main} real images (sweep: N={n_sweep}); with N below 2048 "
              "FID is biased upward and only comparable within this experiment.",
              "- Subsample std is a rough stability indicator (80% resamples), not a formal confidence interval.",
              "- One seed per prompt; paired seeds reduce but do not remove sampling noise.",
              "- SD 1.5 vs SD 2.1 differ in text encoder, training data and UNet, so that comparison cannot isolate "
              "the effect of the text embedding; the CLIP-skip comparison within SD 1.5 can.",
              "- CLIPScore with CLIP L/14 favours SD 1.5, which is conditioned on that encoder; B/32 is the neutral scorer."]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts))
    return path
