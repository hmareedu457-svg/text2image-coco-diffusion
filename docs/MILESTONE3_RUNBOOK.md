# Milestone 3 runbook

Requirements: FID + Inception Score, qualitative prompt-vs-image alignment, parameter sensitivity (guidance scale,
embedding choice), visualise and compare models. Submission: evaluation notebook, tables, plots, draft report
(methods and results).

## What was verified, and what was not

Verified offline (18 tests, plus a full run of every notebook cell with stand-ins for the GPU parts): file layout,
paired seeds, resume without duplicate log rows, one sampler per model, table and figure generation, blind human-rating
round trip, results-text generation.

**Not verified (needs a GPU and internet, which the build environment did not have):** the real Stable Diffusion
downloads and generation, the SD 2.1-base model ID, `clip_skip`, and the torchmetrics FID/IS/KID calls. This is why the
first run must be the smoke test. If something fails, send me the error.

## Suggested split of work

| Person | Does |
|---|---|
| Aditya (modeling) | Sections 0-3 of the notebook: smoke test, then the full generation run |
| Sakshi (evaluation) | Sections 4-6: metrics, CLIPScore, tables, plots |
| Aditi (data) | Sections 7-8: qualitative panels, human-rating set, collecting ratings |
| Hemanth (integration and docs) | Repo changes, runbook, assembling the report |

Simplest and safest: one person runs the whole notebook in one Colab session (generation resumes if it disconnects).
If two people generate in parallel (one model each), each uses their own `work/` folder; afterwards copy both
`images/` and `panel/` folders into one place (config folders do not collide) and concatenate the two
`generation_log.csv` files, keeping one header line.

## Step 1 - add the files to the repo (Mac terminal, project folder)

```bash
cd ~/Desktop/text2image-coco-diffusion
git pull
unzip -o ~/Downloads/milestone3_additions.zip -d .
echo "work/" >> .gitignore
cat >> README.md <<'EOT'

## Milestone 3 (evaluation)
`notebooks/03_evaluation.ipynb` compares SD 1.5, SD 1.5 with CLIP-skip, and SD 2.1-base (FID, IS, KID, CLIPScore),
sweeps the guidance scale, and writes tables, figures and a results draft to `results/milestone3/`.
Setup: `pip install -r requirements-eval.txt`. Offline tests: `pytest -q`.
EOT
git status
git add src tests notebooks docs requirements-eval.txt .gitignore README.md
git commit -m "Add Milestone 3 evaluation code, notebook and report draft"
git push
```

Check `git status` first: it should list `src/t2i/benchmark.py`, `plots.py`, `humaneval.py`, `report.py`,
`tests/test_benchmark.py`, `notebooks/03_evaluation.ipynb`, two docs files and `requirements-eval.txt`. Run the `echo` and
`cat` lines only once.

## Step 2 - smoke test on Colab (about 15 minutes)

1. Open `notebooks/03_evaluation.ipynb` from GitHub in Colab. **Runtime > Change runtime type > T4 GPU.**
2. In the second cell remove the leading `#` from the four setup lines and run it (installs packages, rebuilds the data).
3. Leave `SMOKE = True` and choose **Runtime > Run all**.
4. It passes if the last cell prints `OK` for every line and `results/milestone3_smoke/` contains tables, figures and
   `results_draft.md`. Open `fig4_qualitative_models.png`: the three columns should show real, different images.

## Step 3 - the real run

Use a **fresh runtime** so the saved notebook is clean (no restart, hotfix or duplicate-setup cells in it).

1. In Colab: **Runtime > Disconnect and delete runtime**, then reopen `notebooks/03_evaluation.ipynb` from GitHub and set **Runtime > Change runtime type > T4 GPU**.
2. In the second cell remove the leading `#` from the setup lines (they are safe to re-run: the clone is skipped if the folder exists).
3. In the settings cell set `SMOKE = False` and `USE_DRIVE = True` (Drive keeps the images if the session disconnects; Colab will ask you to authorise Drive).
4. **Runtime > Run all** and keep the tab open.
5. Budget, using speeds measured in the smoke run (SD 1.5 about 5.9 s per image, SD 2.1 about 5.2 s): 1,455 images is about 2.3 hours of generation, plus model downloads and the metrics, so plan for roughly 2.5-3 hours. If time is short, lower `N_MAIN` to 100 and `N_SWEEP` to 50 and state the smaller N in the report.
6. If Colab disconnects, reconnect, run the setup cell and the settings cell, then **Run cell and below** from the settings cell: finished images are skipped.
7. The metrics are cached in `metrics_main.json` and `metrics_sweep.json`; set `RECOMPUTE = True` to redo them.

## Step 4 - human ratings (Section 8)

Share only `results/milestone3/human_eval/items/` and `ratings_TEMPLATE.csv` with raters (not `key.csv`). Each rater
copies the template to `ratings_<name>.csv`, gives each of A/B/C a 1-5 score for how well it matches the prompt, and names
the best label. Collect the files in `human_eval/` and re-run the analysis cell.

## Step 5 - commit results and finish the report

```bash
git add results/milestone3 notebooks
git commit -m "Milestone 3 results"
git push
```

Do not commit `work/` (the generated images). Then fill the `[...]` slots in `docs/milestone3_report_draft.md`, using
`results/milestone3/results_draft.md` for the numbers, and write the observations yourselves after looking at the images.

## Troubleshooting

| Problem | Fix |
|---|---|
| SD 2.1 download fails (401/404) | The original `stabilityai/stable-diffusion-2-1-base` repo was removed. The code now uses the community mirror `sd2-community/stable-diffusion-2-1-base`. If that also moves, change `MODELS["sd21"]["model_id"]` in `src/t2i/benchmark.py`. |
| `TypeError ... clip_skip` | No longer used: CLIP-skip embeddings are computed in our own code (`clip_skip_embeds`). |
| torchmetrics / torch-fidelity error in the metrics cell | Send me the full error. Fallback: compute FID/IS with `pytorch-fid` or `clean-fid`. |
| CUDA out of memory | Restart the session and re-run; models are loaded one at a time. |
| Hugging Face rate-limit warnings | Harmless; add an `HF_TOKEN` secret in Colab if downloads are slow. |
| FID values look huge (100+) | Expected with N below 2048; compare within the experiment only. |
