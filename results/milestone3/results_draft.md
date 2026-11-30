# Milestone 3 - draft results (auto-generated, edit before use)

## Model and embedding comparison

| label | n_images | FID | FID_sub_std | IS_mean | IS_std | KID_x1000 | KID_std_x1000 | clip_b32_mean | clip_l14_mean | sec_per_image |
|---|---|---|---|---|---|---|---|---|---|---|
| SD 1.5 (CFG 7.5) | 200 | 151.27 | 0.75 | 16.62 | 2.12 | 3.82 | 3.61 | 31.37 | 26.72 | 7.17 |
| SD 1.5, CLIP-skip 1 (CFG 7.5) | 200 | 151.14 | 1.46 | 15.82 | 1.44 | 4.78 | 3.43 | 30.93 | 25.97 | 7.16 |
| SD 2.1-base (CFG 7.5) | 200 | 152.08 | 1.99 | 16.22 | 2.03 | 4.89 | 4.01 | 31.58 | 26.38 | 6.28 |

Ranked by FID (lower is better), the order was: SD 1.5, CLIP-skip 1 (CFG 7.5) (151.1) < SD 1.5 (CFG 7.5) (151.3) < SD 2.1-base (CFG 7.5) (152.1). The top two differ by a gap of 0.12, within about twice the subsample std (1.46), so treat it as a tie. The highest Inception Score was 16.62 +/- 2.12 (SD 1.5 (CFG 7.5)). The lowest KID was 3.82 x 10^-3 (SD 1.5 (CFG 7.5)); KID is unbiased at small N, so it is a useful cross-check on FID. Prompt alignment (CLIPScore with the neutral B/32 scorer) was highest for SD 2.1-base (CFG 7.5) (31.58).

Within SD 1.5, using the pre-final CLIP layer instead of the last layer changed FID from 151.3 to 151.1 and CLIPScore (B/32) from 31.37 to 30.93. The paired CLIPScore difference (skip - last) was -0.44 (95% bootstrap CI -0.73 to -0.16), which excludes zero.

## Guidance-scale sensitivity

| label | n_images | cfg | FID | FID_sub_std | IS_mean | IS_std | clip_b32_mean |
|---|---|---|---|---|---|---|---|
| SD 1.5 (CFG 3) | 100 | 3.00 | 198.19 | 1.17 | 10.37 | 1.44 | 30.74 |
| SD 1.5 (CFG 5) | 100 | 5.00 | 196.71 | 3.01 | 10.12 | 1.60 | 31.14 |
| SD 1.5 (CFG 7.5) | 100 | 7.50 | 193.50 | 2.91 | 10.09 | 0.94 | 31.45 |
| SD 1.5 (CFG 10) | 100 | 10.00 | 194.62 | 3.48 | 10.30 | 1.60 | 31.49 |
| SD 1.5 (CFG 12) | 100 | 12.00 | 195.87 | 4.03 | 9.65 | 1.10 | 31.55 |
| SD 2.1-base (CFG 3) | 100 | 3.00 | 191.38 | 1.74 | 10.25 | 1.18 | 31.02 |
| SD 2.1-base (CFG 5) | 100 | 5.00 | 190.49 | 3.09 | 9.96 | 0.51 | 31.42 |
| SD 2.1-base (CFG 7.5) | 100 | 7.50 | 190.82 | 2.85 | 10.59 | 1.30 | 31.67 |
| SD 2.1-base (CFG 10) | 100 | 10.00 | 191.90 | 3.16 | 9.60 | 1.04 | 31.74 |
| SD 2.1-base (CFG 12) | 100 | 12.00 | 193.51 | 3.54 | 9.93 | 0.93 | 31.71 |

SD 1.5: FID was lowest at guidance 7.5 (193.5), while CLIPScore (B/32) peaked at 12 (31.55); fidelity and alignment preferred different settings. The Inception Score was highest at 3 (10.37). SD 2.1-base: FID was lowest at guidance 5 (190.5), while CLIPScore (B/32) peaked at 10 (31.74); fidelity and alignment preferred different settings. The Inception Score was highest at 7.5 (10.59).

## Paired bootstrap on CLIPScore (B/32), 95% CI of the mean difference

- skip_vs_last: -0.44 [-0.73, -0.16] (excludes 0, n=200)
- SD 2.1 vs SD 1.5: +0.22 [-0.10, +0.52] (includes 0, n=200)

## Caveats to state in the report

- FID uses N=200 generated vs 200 real images (sweep: N=100); with N below 2048 FID is biased upward and only comparable within this experiment.
- Subsample std is a rough stability indicator (80% resamples), not a formal confidence interval.
- One seed per prompt; paired seeds reduce but do not remove sampling noise.
- SD 1.5 vs SD 2.1 differ in text encoder, training data and UNet, so that comparison cannot isolate the effect of the text embedding; the CLIP-skip comparison within SD 1.5 can.
- CLIPScore with CLIP L/14 favours SD 1.5, which is conditioned on that encoder; B/32 is the neutral scorer.