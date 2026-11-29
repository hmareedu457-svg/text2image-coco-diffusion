"""Offline tests for the Milestone 3 bookkeeping (no GPU, torch or diffusers needed)."""
import json

import numpy as np
import pandas as pd
from PIL import Image

from t2i.benchmark import (
    RunConfig, append_log, assemble_table, build_plan, curve_configs, generate_images,
    image_path, mean_seconds, paired_bootstrap_diff, select_eval_items,
)
from t2i.humaneval import analyze_human_eval, make_human_eval
from t2i.plots import image_grid, plot_cfg_sensitivity, plot_clip_distributions, plot_main_comparison
from t2i.report import write_results_markdown


# ------------------------------------------------------------------------------ helpers
class StubPipe:
    """Mimics a diffusers pipeline: records call kwargs, returns a flat-colour image."""
    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        shade = int(kw["generator"]) % 255
        im = Image.new("RGB", (kw["width"], kw["height"]), (shade, 80, 120))
        return type("Out", (), {"images": [im]})()


def _items(n):
    return [dict(image_id=i, prompt=f"a photo of object number {i}", seed=1000 + i) for i in range(n)]


# ------------------------------------------------------------------------------- configs
def test_config_ids_and_labels():
    assert RunConfig("sd15", 7.5).cid == "sd15_cfg7p5"
    assert RunConfig("sd15", 10.0).cid == "sd15_cfg10"
    assert RunConfig("sd15", 7.5, clip_skip=1).cid == "sd15_skip1_cfg7p5"
    assert "CLIP-skip 1" in RunConfig("sd15", 7.5, clip_skip=1).label


def test_plan_has_no_duplicates_and_expected_size():
    main, sweep = build_plan()
    ids = [c.cid for c in main + sweep]
    assert len(ids) == len(set(ids)) == 3 + 8
    assert all(c.cfg != 7.5 for c in sweep)
    curve = curve_configs("sd21", main, sweep)
    assert [c.cfg for c in curve] == [3.0, 5.0, 7.5, 10.0, 12.0]
    assert all(not c.clip_skip for c in curve_configs("sd15", main, sweep))


# ---------------------------------------------------------------------------------- data
def test_select_items_deterministic_and_prefix_stable():
    meta = [dict(image_id=i, caption=f"cap {i}", file=f"images/{i}.jpg", split="test" if i % 2 else "train")
            for i in range(60)]
    a, b = select_eval_items(meta, 20), select_eval_items(meta, 20)
    assert a == b and len(a) == 20
    assert all(int(x["image_id"]) % 2 == 1 for x in a)             # only the test split
    assert [x["image_id"] for x in select_eval_items(meta, 10)] == [x["image_id"] for x in a[:10]]
    assert [x["seed"] for x in a] == list(range(1000, 1020))       # paired seeds by position


# ----------------------------------------------------------------------------- generation
def test_generate_logs_once_and_resumes(tmp_path):
    cfg, items, pipe = RunConfig("sd15", 7.5, clip_skip=1), _items(4), StubPipe()
    log = tmp_path / "log.csv"
    fake_embed = lambda pipe, prompt, k: (f"COND:{prompt}:{k}", "UNCOND")  # noqa: E731
    n1 = generate_images(pipe, cfg, items, tmp_path / "img", log, generator_factory=lambda s: s, size=32,
                         progress=False, sched_hash="abc", embed_fn=fake_embed)
    assert n1 == 4 and len(pipe.calls) == 4
    # CLIP-skip goes through explicit embeddings (diffusers' own clip_skip breaks on transformers 5)
    assert all(c["prompt_embeds"].startswith("COND:") and c["negative_prompt_embeds"] == "UNCOND"
               and "clip_skip" not in c and "prompt" not in c and c["guidance_scale"] == 7.5 for c in pipe.calls)
    # resume: nothing regenerated, no duplicate rows
    n2 = generate_images(pipe, cfg, items, tmp_path / "img", log, generator_factory=lambda s: s, size=32,
                         progress=False, embed_fn=fake_embed)
    assert n2 == 0 and len(pipe.calls) == 4
    df = pd.read_csv(log)
    assert len(df) == 4 and not df.duplicated(["config_id", "image_id"]).any()
    assert set(df.scheduler_hash) == {"abc"}
    # a partially finished run continues where it stopped
    image_path(tmp_path / "img", cfg, 3).unlink()
    assert generate_images(pipe, cfg, items, tmp_path / "img", log, generator_factory=lambda s: s, size=32,
                           progress=False, embed_fn=fake_embed) == 1


def test_no_clip_skip_kwarg_when_unset_and_same_seed_same_noise(tmp_path):
    pipe = StubPipe()
    for cfg in (RunConfig("sd15", 5.0), RunConfig("sd21", 5.0)):
        generate_images(pipe, cfg, _items(2), tmp_path / "img", tmp_path / "l.csv",
                        generator_factory=lambda s: s, size=16, progress=False)
    assert all("clip_skip" not in c for c in pipe.calls)
    assert [c["generator"] for c in pipe.calls] == [1000, 1001, 1000, 1001]   # paired across models


def test_mean_seconds_excludes_panel(tmp_path):
    log = tmp_path / "l.csv"
    append_log(log, dict(config_id="a", seconds=2.0, note=""))
    append_log(log, dict(config_id="a", seconds=4.0, note=""))
    append_log(log, dict(config_id="a", seconds=100.0, note="qualitative_panel"))
    assert mean_seconds(log) == {"a": 3.0}


# --------------------------------------------------------------------------------- stats
def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    b = rng.normal(27, 1, 200)
    r = paired_bootstrap_diff(b + 0.5, b)
    assert abs(r["mean_diff"] - 0.5) < 1e-9 and r["excludes_zero"]
    r0 = paired_bootstrap_diff(b + rng.normal(0, 1, 200), b)
    assert r0["ci_low"] < 0 < r0["ci_high"]


# -------------------------------------------------------------------------- tables / plots
def _fake_tables():
    main, sweep = build_plan()
    rng = np.random.default_rng(1)
    metrics, clip = {}, {}
    for i, c in enumerate(main + sweep):
        metrics[c.cid] = dict(n_images=100, FID=100 + i + c.cfg, FID_sub_mean=100.0, FID_sub_std=2.0,
                              IS_mean=10 - 0.1 * c.cfg, IS_std=0.5, KID_mean=0.02, KID_std=0.004)
        clip[c.cid] = rng.normal(27, 2, 100)
    clips = {"clip_b32": clip, "clip_l14": clip}
    secs = {c.cid: 6.5 for c in main + sweep}
    t_main = assemble_table(main, metrics, clips, secs)
    t_sweep = assemble_table([c for m in ("sd15", "sd21") for c in curve_configs(m, main, sweep)],
                             metrics, clips, secs)
    return main, sweep, t_main, t_sweep, clip


def test_tables_plots_and_report(tmp_path):
    main, sweep, t_main, t_sweep, clip = _fake_tables()
    assert len(t_main) == 3 and len(t_sweep) == 10
    for col in ("FID", "IS_mean", "KID_mean", "clip_b32_mean", "clip_l14_mean", "sec_per_image"):
        assert col in t_main
    assert plot_main_comparison(t_main, tmp_path / "a.png").stat().st_size > 5000
    assert plot_cfg_sensitivity(t_sweep, tmp_path / "b.png").stat().st_size > 5000
    per = pd.DataFrame([dict(config_id=cid, scorer="clip_b32", clipscore=v) for cid, arr in list(clip.items())[:3]
                        for v in arr])
    labels = {c.cid: c.label for c in main}
    assert plot_clip_distributions(per, labels, tmp_path / "c.png").stat().st_size > 5000
    boot = {"skip_vs_last": paired_bootstrap_diff(clip[main[1].cid], clip[main[0].cid])}
    md = write_results_markdown(tmp_path / "r.md", t_main, t_sweep, boot, None, 100, 100).read_text()
    assert "Ranked by FID" in md and "Guidance-scale sensitivity" in md and "bootstrap" in md.lower()


def test_image_grid(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (64, 64), "red").save(p)
    out = image_grid([[p, p], [p, None]], ["row one prompt", "row two"], ["col A", "col B"], tmp_path / "g.png")
    assert out.exists()


# ------------------------------------------------------------------------------ human eval
def test_human_eval_blinding_roundtrip(tmp_path):
    cids = ["m1", "m2", "m3"]
    items = _items(6)
    for cid in cids:
        (tmp_path / "img" / cid).mkdir(parents=True)
        for it in items:
            Image.new("RGB", (40, 40), "blue").save(tmp_path / "img" / cid / f"{it['image_id']}.png")
    key = make_human_eval(items, cids, tmp_path / "img", tmp_path / "human", n_items=5, seed=3, tile=64)
    assert len(key) == 5 and (tmp_path / "human" / "items" / "item_01.png").exists()
    assert all(set(r[["A", "B", "C"]]) == set(cids) for _, r in key.iterrows())   # each model shown once per item
    # fabricate a rater who always prefers m2 (score 5) and rates the others 2
    rows = []
    for _, r in key.iterrows():
        sc = {f"{lab}_score": (5 if r[lab] == "m2" else 2) for lab in "ABC"}
        best = [lab for lab in "ABC" if r[lab] == "m2"][0]
        rows.append(dict(item_id=r["item_id"], prompt=r["prompt"], **sc, best=best, notes=""))
    pd.DataFrame(rows).to_csv(tmp_path / "human" / "ratings_tester.csv", index=False)
    res = analyze_human_eval(tmp_path / "human")
    s = res["scores"].set_index("config_id")["mean"]
    assert res["n_raters"] == 1 and s["m2"] == 5 and s["m1"] == 2 and s["m3"] == 2
    w = res["wins"].set_index("winner")["n_wins"]
    assert w["m2"] == 5


def test_human_eval_rejects_bad_scores(tmp_path):
    cids, items = ["m1", "m2"], _items(2)
    for cid in cids:
        (tmp_path / "img" / cid).mkdir(parents=True)
        for it in items:
            Image.new("RGB", (40, 40)).save(tmp_path / "img" / cid / f"{it['image_id']}.png")
    key = make_human_eval(items, cids, tmp_path / "img", tmp_path / "h", n_items=2, tile=64)
    bad = pd.DataFrame([dict(item_id=key.iloc[0]["item_id"], A_score=9, B_score=1, best="A")])
    bad.to_csv(tmp_path / "h" / "ratings_x.csv", index=False)
    try:
        analyze_human_eval(tmp_path / "h")
    except ValueError as e:
        assert "outside 1-5" in str(e)
    else:
        raise AssertionError("expected ValueError")


# ------------------------------------------------------------- full dry run with stand-ins
def test_end_to_end_dry_run(tmp_path):
    """Whole Milestone 3 flow with fake pipelines / metrics / CLIP: catches wiring bugs before Colab."""
    from t2i.benchmark import (MetricSuite, evaluate_clip, evaluate_distribution, missing_images, run_generation)
    data = tmp_path / "data"
    items = []
    for i in range(12):
        rel = f"images/{i}.jpg"
        (data / "images").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (i * 9, 50, 50)).save(data / rel)
        items.append(dict(image_id=i, prompt=f"prompt {i}", real_file=rel, seed=1000 + i))
    panel = [dict(image_id="fixed01", prompt="a red bus", seed=42), dict(image_id="fixed02", prompt="a dog", seed=7)]
    main, sweep = build_plan()
    images, pdir, log = tmp_path / "images", tmp_path / "panel", tmp_path / "log.csv"

    class FakePipe(StubPipe):
        class scheduler:  # noqa: N801
            config = {"beta_start": 0.00085, "beta_schedule": "scaled_linear"}

    loaded = []

    def fake_load(mk, device, safety):
        loaded.append(mk)
        return FakePipe()

    hashes = run_generation(main, sweep, items, items[:6], panel, images, pdir, log, "cpu", load_fn=fake_load,
                            unload_fn=lambda p: None, generator_factory=lambda s: s,
                            embed_fn=lambda pipe, prompt, k: ("C", "U"))
    assert loaded == ["sd15", "sd21"] and set(hashes) == {"sd15", "sd21"}   # each pipeline loaded once
    df = pd.read_csv(log)
    assert len(df) == (3 * 12 + 8 * 6) + 11 * 2                                # images + panel rows
    assert not df.duplicated(["config_id", "image_id"]).any()
    assert df.groupby("model_key")["scheduler_hash"].nunique().max() == 1      # no scheduler leakage
    curve = [c for m in ("sd15", "sd21") for c in curve_configs(m, main, sweep)]
    need = [(c, 12) for c in main] + [(c, 6) for c in sweep]
    assert missing_images(need, items, images) == []

    class FakeSuite:
        def __init__(self, real, device):
            self.n = len(real)
        def evaluate(self, fake):
            return dict(n_images=len(fake), FID=50.0, FID_sub_mean=50.0, FID_sub_std=1.0, IS_mean=5.0,
                        IS_std=0.3, KID_mean=0.01, KID_std=0.002)

    tens = lambda ims: np.stack([np.asarray(i) for i in ims])  # noqa: E731
    m_main = evaluate_distribution(main, items, 12, images, data, "cpu", FakeSuite, tens)
    m_sweep = evaluate_distribution(curve, items, 6, images, data, "cpu", FakeSuite, tens)
    assert set(m_main) == {c.cid for c in main} and all(v["n_images"] == 12 for v in m_main.values())
    assert all(v["n_images"] == 6 for v in m_sweep.values())

    scorers = {"clip_b32": "x", "clip_l14": "y"}
    fake_clip = lambda imgs, prompts, model, proc: np.linspace(20, 30, len(imgs))  # noqa: E731
    arrs, per = evaluate_clip([(c, 12) for c in main] + [(c, 6) for c in curve if c not in main], items, images,
                              scorers, "cpu", lambda mid, dev: (object(), None), fake_clip)
    assert set(arrs) == set(scorers) and len(arrs["clip_b32"][main[0].cid]) == 12
    sweep_clip = {s: {c.cid: arrs[s][c.cid][:6] for c in curve} for s in arrs}
    t_main = assemble_table(main, m_main, arrs, {})
    t_sweep = assemble_table(curve, m_sweep, sweep_clip, {})
    assert len(t_main) == 3 and len(t_sweep) == 10 and (t_sweep["n_images"] == 6).all()
    write_results_markdown(tmp_path / "r.md", t_main, t_sweep, None, None, 12, 6)


def test_final_layer_norm_found_by_name_not_path():
    from t2i.benchmark import _final_layer_norm

    class Enc:
        def __init__(self, names):
            self.mods = [(n, object()) for n in names]
        def named_modules(self):
            return iter(self.mods)

    old_layout = Enc(["", "text_model", "text_model.encoder", "text_model.final_layer_norm"])
    new_layout = Enc(["", "embeddings", "encoder", "final_layer_norm"])   # transformers 5 style
    assert _final_layer_norm(old_layout) is old_layout.mods[-1][1]
    assert _final_layer_norm(new_layout) is new_layout.mods[-1][1]
    try:
        _final_layer_norm(Enc(["", "encoder"]))
    except AttributeError:
        pass
    else:
        raise AssertionError("expected AttributeError")


def test_scheduler_hash_ignores_private_keys_and_list_order():
    from t2i.benchmark import scheduler_hash

    def pipe(cfg):
        return type("P", (), {"scheduler": type("S", (), {"config": cfg})()})()

    a = pipe({"beta_start": 0.00085, "beta_schedule": "scaled_linear", "_use_default_values": ["x", "y", "z"]})
    b = pipe({"beta_schedule": "scaled_linear", "beta_start": 0.00085, "_use_default_values": ["z", "x", "y"],
              "_class_name": "DPMSolverMultistepScheduler"})
    c = pipe({"beta_start": 0.00085, "beta_schedule": "linear"})       # a REAL difference must change the hash
    assert scheduler_hash(a) == scheduler_hash(b)
    assert scheduler_hash(a) != scheduler_hash(c)
