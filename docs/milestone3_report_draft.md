# Milestone 3 - Draft Report: Evaluating Text-to-Image Diffusion Models

IE7615 Deep Learning for AI, Group 1, Section 03 | Generative project
Team: Aditi Kulkarni, Sakshi Pawar, Aditya Sai Kumar Kusetti, Hemanth Mareedu

> **How to use this draft.** Section 2 (Methods) describes exactly what `notebooks/03_evaluation.ipynb` does; check each
> number in brackets against `results/milestone3/run_meta.json`. Section 3 (Results) is a skeleton: after the real run,
> paste the tables from `results/milestone3/results_draft.md`, insert the figures, and write the observations in your own
> words after looking at the images. Do not keep a sentence that the numbers do not support.

## 1. Scope

This milestone evaluates pretrained text-to-image diffusion models on COCO captions. We compare Stable Diffusion 1.5 and
Stable Diffusion 2.1-base, study the sensitivity of the results to the classifier-free guidance scale and to the text
embedding, and report quantitative metrics (FID, Inception Score, KID, CLIPScore) together with qualitative alignment
checks and a small blind human rating study. No model is trained or fine-tuned in this milestone.

## 2. Methods

### 2.1 Models and text embeddings

| Configuration | U-Net / VAE | Text encoder | Embedding used |
|---|---|---|---|
| SD 1.5 | `stable-diffusion-v1-5/stable-diffusion-v1-5` | OpenAI CLIP ViT-L/14 | last hidden layer (default) |
| SD 1.5, CLIP-skip 1 | same weights | same encoder | pre-final hidden layer |
| SD 2.1-base | `sd2-community/stable-diffusion-2-1-base` (mirror, see note) | OpenCLIP ViT-H/14 | model default |

All models generate at 512 x 512 in fp16. *Provenance note:* the original `stabilityai/stable-diffusion-2-1-base` repository has been removed from Hugging Face, so we used the `sd2-community` mirror of that release; the mirror is not affiliated with Stability AI and we did not independently verify its weights against the original. The "CLIP-skip 1" configuration conditions on the hidden state of the layer before the last
one (passed through the encoder's final LayerNorm), following the semantics of the diffusers `clip_skip=1` option; the
unconditional (empty-prompt) embedding used for classifier-free guidance stays at the last layer, as in diffusers. We
compute these embeddings explicitly (`clip_skip_embeds` in `src/t2i/benchmark.py`) because the library's own option
failed with the transformers version available on Colab. Because it changes only the embedding
and keeps every other weight and setting fixed, it isolates the effect of the embedding layer. The SD 1.5 versus SD 2.1
comparison does **not** isolate the text encoder, because the two models also differ in U-Net weights and training data.

### 2.2 Prompts and reference images

Prompts are the cleaned primary captions of the COCO images in our Milestone 1 **test** split (cleaning: ASCII
normalisation, whitespace and punctuation fixes, 4-40 words, duplicates removed). The reference set for FID/KID is the
matching real images, centre-cropped and resized to 512 x 512. The main comparison uses [N_MAIN] prompts and the guidance
sweep uses a random subset of [N_SWEEP] of them. Five fixed prompts from Milestone 1 are used for the qualitative panels.

### 2.3 Generation protocol

Every configuration uses the DPM-Solver++ multistep sampler with 30 steps. The sampler is constructed once per loaded
model from that model's own configuration, and a hash of the sampler configuration is logged with every image, so no
setting can carry over between runs. Prompt *i* always receives seed 1000 + *i* (CPU generator), so all configurations are
compared from identical initial noise. The default guidance scale is 7.5. The safety checker is disabled because the
prompts are benign COCO captions and false positives would insert black images into the metrics. Every generated image has
one row in `generation_log.csv` (configuration, seed, prompt, seconds, sampler hash, file path).

### 2.4 Parameter sensitivity

*Guidance scale.* For both models we generate with guidance scales 3, 5, 7.5, 10 and 12 on the same [N_SWEEP] prompts and
seeds. *Embedding choice.* We compare (i) CLIP ViT-L/14 last layer, (ii) CLIP ViT-L/14 pre-final layer and (iii) OpenCLIP
ViT-H/14 inside SD 2.1-base, all at guidance 7.5 on [N_MAIN] prompts.

### 2.5 Quantitative metrics

*FID* is the Fréchet distance between Gaussian fits to Inception-v3 pool features (2048-d) of generated and real images,
computed with torchmetrics (standard FID Inception weights from torch-fidelity). *Inception Score* is computed on the
generated images alone with [5] splits. *KID* is the polynomial-kernel MMD estimate over random subsets (subset size
[50]); unlike FID it is unbiased at small sample sizes, so we use it as a cross-check. With fewer than 2048 images the
Inception covariance is rank-deficient and FID is biased upward, so absolute values are **not comparable to published
COCO FID**; only comparisons within this experiment (same N, same real set) are meaningful.

### 2.6 Prompt-alignment metrics

CLIPScore is 100 x max(cosine(image embedding, prompt embedding), 0), computed per image. We use two scorers: CLIP
ViT-B/32 as the *neutral* scorer (neither Stable Diffusion version is conditioned on it) and CLIP ViT-L/14 for continuity
with Milestones 1-2. Scoring with ViT-L/14 is biased toward SD 1.5, whose text encoder is that same network, so
conclusions about model alignment rest on the B/32 scores.

### 2.7 Uncertainty

Because FID has no closed-form confidence interval at small N, we report the standard deviation of FID over five random
80% resamples of the generated set (a rough stability indicator, not a formal interval) and treat differences smaller than
about twice that value as ties. For CLIPScore we report the standard error of the mean and a 95% paired bootstrap interval
(10,000 resamples over prompts) for the difference between configurations.

### 2.8 Qualitative and human evaluation

Qualitative alignment is assessed with side-by-side panels of the five fixed prompts across configurations and guidance
scales, and with the four lowest-scoring prompts per configuration. In addition, [number of raters] team members rated
[20] prompts blind: for each prompt the three main configurations were shown in random order behind labels A/B/C; raters
scored each image 1-5 for how well it matches the prompt and chose the best. Ratings were averaged over raters per prompt
before summarising.

### 2.9 Compute and reproducibility

All runs used [GPU model, e.g. Colab T4] with torch [version], diffusers [version] and transformers [version] (see
`run_meta.json`). Data selection, split and generation seeds are fixed, and generation resumes without regenerating
existing images. The code is in `src/t2i/benchmark.py`, with offline tests in `tests/test_benchmark.py`.

### 2.10 Relationship to Milestones 1 and 2

Milestone 3 regenerates everything it needs with the repository's clean setup. We do not reuse the Milestone 2 step-count
comparison (its runs inherited a linear-beta scheduler configuration) or its baseline images, whose scores differ from the
Milestone 1 baseline even though prompts, seeds, steps and guidance match.

## 3. Results

> Paste numbers from `results/milestone3/tables/` and write each observation after viewing the matching figure.

### 3.1 Model and embedding comparison

[Table 1: paste `table1_main_comparison.csv` (FID, FID subsample std, IS, KID, CLIPScore B/32 and L/14, seconds per image).]

[Figure 1: `fig1_main_comparison.png`.]

[2-4 sentences: which configuration is best on each metric; whether differences exceed the subsample std; whether FID, KID
and CLIPScore agree. Use the auto-generated paragraph in `results_draft.md` as a starting point.]

### 3.2 Guidance-scale sensitivity

[Table 2: paste `table2_guidance_sweep.csv`.]

[Figure 2: `fig2_guidance_sensitivity.png`.]

[2-4 sentences: how FID, IS and CLIPScore move with guidance; whether the best FID and best alignment occur at the same
scale for each model; what the trade-off panel (right-most plot) shows.]

### 3.3 Effect of the embedding

[1-3 sentences: CLIP-skip versus last layer inside SD 1.5, with the paired bootstrap interval; then SD 2.1 versus SD 1.5 with
the caveat from Section 2.1.]

### 3.4 Qualitative alignment

[Figures 4-6: model panels, guidance panels, failure cases.]

[3-5 sentences describing what you actually see: which prompt elements are reliably rendered (objects, colours), which
fail (counts, small objects, text, spatial relations), and whether the failures are shared across models. Cite specific
prompts from `table3_failure_cases.csv`.]

### 3.5 Human ratings

[Table: mean 1-5 score per configuration and number of 'best' votes, from the analysis cell; number of raters; whether the
human ranking agrees with CLIPScore.]

### 3.6 Summary of findings

[3-5 bullet points, each tied to a table or figure.]

### 3.7 Limitations

- FID and Inception Score were computed on [N_MAIN] / [N_SWEEP] images, far fewer than the thousands normally used; absolute values are biased and only relative comparisons are valid.
- One seed per prompt; paired seeds reduce but do not remove sampling noise.
- SD 1.5 and SD 2.1 differ in several ways at once, so that comparison cannot be attributed to the text encoder alone.
- CLIPScore is itself a learned model; the L/14 scorer favours SD 1.5.
- The human study has [number] raters and [20] prompts and is a sanity check, not a statistical test.
