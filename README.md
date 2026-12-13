# Text-to-Image Generation with CLIP + Stable Diffusion (COCO subset)

**IE7615 Deep Learning for AI, Group 1, Section 03** - generative project: compare two **pretrained** text-to-image models, **Stable Diffusion v1.5** and **Stable Diffusion 2.1-base**, on a curated **COCO** image-caption subset using CLIP-based evaluation. No model was trained or fine-tuned; a planned LoRA phase was not carried out.

| | |
|---|---|
| **Dataset** | COCO 2017 captions, 1,998 curated image–caption pairs (1,598 / 199 / 201 train/val/test) |
| **Text encoder** | CLIP ViT-L/14 (frozen), the encoder SD v1.x conditions on |
| **Generator** | Pretrained Stable Diffusion v1.5 and SD 2.1-base (latent diffusion, 512×512) via Hugging Face Diffusers |
| **Settings** | DPM-Solver++ 30 steps, guidance 7.5 (sweep 3 to 12), paired seeds, CLIP-skip variant of SD 1.5 |
| **Metrics** | FID, Inception Score, KID, CLIPScore (ViT-B/32 and ViT-L/14), paired bootstrap intervals |

## Repository layout

```
├── docs/proposal.docx          1-page proposal (dataset + model + roles)
├── notebooks/
│   └── 01_baseline_text_embedding.ipynb   embedding pipeline + 5 test runs
├── prompts/test_prompts.json   the 5 fixed prompts + seeds (reused for every model)
├── results/baseline_v0/        committed outputs of the 5 baseline test runs
├── scripts/
│   ├── prepare_data.py         download -> clean -> preprocess -> split
│   └── run_baseline.py         CLI version of the 5 test runs
├── src/t2i/                    data.py · embed.py · generate.py · evaluate.py
├── tests/                      unit + end-to-end tests for the data pipeline
└── data/                       raw/ (ignored) · processed/ (images ignored, metadata tracked)
```

## Quickstart

```bash
# 1. environment (Python 3.10+)
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. data: ~240 MB annotations download, then 2,000 images (~1-3 min)
python scripts/prepare_data.py --n 2000 --size 512 --seed 42

# 3. baseline: 5 prompt->image runs (GPU strongly recommended)
python scripts/run_baseline.py          # writes results/baseline_v0/{run_01..05.png, grid.png, runs.json}

# or run everything step by step
jupyter lab notebooks/01_baseline_text_embedding.ipynb

# tests
pytest -q
```

LoRA fine-tuning was planned but not done; all results use pretrained models.

## Data pipeline details

1. Read official `captions_val2017.json`.
2. **Caption cleaning:** Unicode→ASCII, whitespace collapse, strip quotes and trailing periods, drop captions under 4 or over 40 words (CLIP truncates at 77 tokens), de-duplicate within an image.
3. **Image filtering:** shorter side ≥ 256 px and ≥ 3 valid captions.
4. Seeded random sample of *N* images, square centre-crop and resize to 512×512 (SD v1.5 native).
5. Primary training caption = most descriptive caption (≤ 25 words); all cleaned captions are kept in `captions` for evaluation.
6. Drop images whose primary caption duplicates another's, then split by image id (no image appears in two splits).

Everything is seeded: the same command produces the same subset.

## Reproducibility

- Seeds are fixed for data sampling, splits and generation (CPU generators → identical across devices).
- `results/*/runs.json` records model ID, scheduler, steps, guidance, per-image seed and CLIPScore.

## Licenses and responsible use

- COCO annotations: CC BY 4.0; images are subject to Flickr terms of use. Processed images are not committed to this repo.
- Stable Diffusion v1.5 weights: CreativeML Open RAIL-M. Read the use restrictions before publishing outputs.
- The default Diffusers safety checker stays enabled. It occasionally returns a black image on a false positive; re-run with a different seed if that happens.

## Team and workflow

| Role | Owner | Scope |
|---|---|---|
| Data lead | Aditi Kulkarni | `scripts/prepare_data.py`, `src/t2i/data.py`, dataset stats |
| Modeling lead | Aditya Sai Kumar Kusetti | `src/t2i/generate.py`, pretrained model comparison, guidance sweep |
| Evaluation lead | Sakshi Pawar | `src/t2i/evaluate.py`, metrics, bootstrap intervals, blind A/B vote |
| Integration & docs lead | Hemanth Mareedu | repo, tests, README, final report |

Branching: `main` is protected; work on `feature/<name>` branches and open pull requests. Commit messages: imperative mood, e.g. `Add caption deduplication`.

## Milestone 3 (evaluation)
`notebooks/03_evaluation.ipynb` compares SD 1.5, SD 1.5 with CLIP-skip, and SD 2.1-base (FID, IS, KID, CLIPScore), sweeps the guidance scale, and writes tables, figures and a results draft to `results/milestone3/`.
Setup: `pip install -r requirements-eval.txt`. Offline tests: `pytest -q`.

## Final submission (Group 1, IE7615 Section 03)

**What this project is.** A comparison of two *pretrained* text-to-image diffusion models, Stable Diffusion 1.5 and Stable Diffusion 2.1-base, on a COCO subset, evaluated with FID, Inception Score, KID and CLIPScore. **No model was trained or fine-tuned.** The proposal planned a LoRA phase; it was not done because of time and late cluster access.

**Main findings.**
- At guidance 7.5 (200 prompts) there is no reliable winner between SD 1.5 and SD 2.1-base. SD 2.1-base is slightly higher on CLIPScore ViT-B/32 and SD 1.5 on ViT-L/14. The gap is within the paired bootstrap interval, and FID ranking flips.
- Raising guidance from 3 to 7.5 gives a clear CLIPScore gain on both models. Going beyond 7.5 does not give a reliable gain.
- Skipping the last text-encoder layer (CLIP-skip) slightly lowers CLIPScore.
- Known failures: exact object counts, several different objects in one prompt, and text inside images.

### Where things are

| Item | Location |
|---|---|
| Final report (IEEE format, PDF) | [`docs/Final_Report_IEEE.pdf`](docs/Final_Report_IEEE.pdf) |
| Presentation slides | [`docs/Group1_Text_to_Image_Presentation.pptx`](docs/Group1_Text_to_Image_Presentation.pptx) |
| Live demo notebook (Colab, T4 GPU) | [`notebooks/Demo.ipynb`](notebooks/Demo.ipynb) |
| Curated image gallery | [`results/gallery/`](results/gallery/) |
| Milestone 3 results and metrics | `results/milestone3/` |
| Earlier milestone reports and proposal | `docs/` |
| Source code and tests | `src/t2i/`, `tests/` |

### Running the demo

1. Open `notebooks/Demo.ipynb` in Google Colab and set the runtime to a T4 GPU.
2. Run the cells from the top. The first run downloads both models (a few GB).
3. Use `demo.run(prompt, model="sd15" | "sd21" | "both", best_of=3)` to generate images.

Colab free tier can run out of GPU time; if a model download fails, restart the session and run again.

### Reproducing the Milestone 3 evaluation

See [`docs/MILESTONE3_RUNBOOK.md`](docs/MILESTONE3_RUNBOOK.md) for the step-by-step runbook. Settings used: 512x512, 30 steps, DPM-Solver++ multistep, fp16, guidance 7.5 for the main comparison, paired seeds per prompt.

### Gallery

`results/gallery/` holds three contact sheets (`gallery_main_1.jpg`, `gallery_main_2.jpg`, `gallery_guidance.jpg`), the individual images in `images/`, and `gallery_index.csv` with prompt, model, seed, guidance and CLIPScore for each image.

The main sheets show eight COCO prompts, each generated with SD 1.5, SD 1.5 with CLIP-skip and SD 2.1-base using the same seed. The guidance sheet shows two prompts at guidance 3, 7.5 and 12 for both models. Images are shown to illustrate behavior, **including misses**. Examples: a missing bird in the surfing prompt, a frisbee not held in one SD 1.5 image, empty tracks in the SD 2.1-base train image. CLIPScore alone does not catch all of these.

### Ethics and limits

The report includes an ethical reflection (dataset bias, copyright and consent, misuse and safeguards, compute cost). The demo keeps the safety checker on. FID values here are computed on small samples and are biased; treat them as relative, not absolute.

### Team

Aditi Kulkarni (data), Aditya Sai Kumar Kusetti (modeling), Sakshi Pawar (evaluation), Hemanth Mareedu (integration and documentation).
