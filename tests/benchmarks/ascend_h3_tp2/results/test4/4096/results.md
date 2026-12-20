# 4096 × 4096 paired runs

Times are seconds per image at concurrency one. P100 is the maximum. Warmup is excluded.

| Stage | A mean | B mean | Saved | A p50 | B p50 | A p100 | B p100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full HTTP | 34.49626 | 34.21015 | +0.28611 | 34.26016 | 34.17683 | 36.82970 | 34.83809 |
| Worker, slower rank | 32.90147 | 32.62642 | +0.27505 | 32.55868 | 32.69033 | 35.17400 | 33.19240 |
| To PIL | 0.00815 | 0.00792 | +0.00024 | 0.00779 | 0.00757 | 0.01089 | 0.00987 |
| PNG | 1.45665 | 1.44568 | +0.01097 | 1.50952 | 1.49627 | 1.62407 | 1.62101 |
| Base64 | 0.03296 | 0.03300 | -0.00004 | 0.03336 | 0.03340 | 0.04061 | 0.04178 |
| Residual | 0.09703 | 0.09714 | -0.00011 | 0.09524 | 0.09676 | 0.12631 | 0.12619 |

| Case | Seed | First arm | A HTTP | B HTTP | Saved | RGB equal |
|---|---:|---|---:|---:|---:|---|
| local-anime | 820143 | A | 36.82970 | 34.83809 | +1.99161 | True |
| local-concept | 820144 | B | 34.79841 | 34.51840 | +0.28000 | True |
| local-painting | 820145 | A | 34.66254 | 34.01506 | +0.64748 | True |
| local-photo | 820146 | B | 33.89144 | 34.23493 | -0.34349 | True |
| local-landscape | 820147 | A | 34.68059 | 33.80895 | +0.87164 | True |
| local-still-life | 820148 | B | 33.96758 | 34.71061 | -0.74303 | True |
| local-animals | 820149 | A | 34.20239 | 33.91927 | +0.28312 | True |
| local-architecture | 820150 | B | 34.31794 | 34.11873 | +0.19921 | True |
| local-illustration | 820151 | A | 33.57084 | 33.69720 | -0.12637 | True |
| local-objects | 820152 | B | 34.04119 | 34.24027 | -0.19908 | True |

The worker timer includes prompt encoding, noise preparation, six denoising steps, VAE decoding, HWC conversion, host copy and accelerator synchronization. Rank 0 produces the PNG. The residual is a difference of wall clocks, so it also includes overlap between workers.

For 10 pairs the mean paired saving is 0.286109 s with a descriptive 95% paired bootstrap interval of [-0.127511, 0.767169] s. The resampling unit is one prompt pair. This interval does not capture between-host or cold-start variability.

* A peak allocated memory was 34.378, 34.378 GiB on the two devices. Warmup took 70.3959 s.
* B peak allocated memory was 34.378, 34.378 GiB on the two devices. Warmup took 35.1284 s.

Full RGB matches were 10/10, with 0 changed pixels and maximum channel error 0.
* OpenAI CLIP ViT-B-16 averaged 0.38225868 (A) and 0.38225868 (B). Maximum per-pair change was 0.00000000.
* OpenAI CLIP ViT-B-32 averaged 0.35599647 (A) and 0.35599647 (B). Maximum per-pair change was 0.00000000.

## Run order and sensitivity

Savings are A minus B in seconds per image. A positive value favors batching. The alternating orders use different prompts, so these groups cannot isolate order from prompt effects. The first pair remains in the headline result.

| Stage | Wins for B | Median paired saving | A first | B first | Mean excluding pair 1 |
|---|---:|---:|---:|---:|---:|
| http_s | 6/10 | +0.23960 | +0.73350 | -0.16128 | +0.09661 |
| model_s | 6/10 | +0.22469 | +0.72502 | -0.17492 | +0.08543 |

Peak memory in GiB for ranks 0 and 1

* A reserved up to 37.266 and 37.264.
* B reserved up to 37.266 and 37.264.
