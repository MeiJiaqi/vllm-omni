# 4096 × 4096 paired runs

Times are seconds per image at concurrency one. P100 is the maximum. Warmup is excluded.

| Stage | A mean | B mean | Saved | A p50 | B p50 | A p100 | B p100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full HTTP | 34.11282 | 34.12581 | -0.01300 | 34.20179 | 34.14267 | 34.41303 | 34.66670 |
| Worker, slower rank | 32.52215 | 32.53445 | -0.01229 | 32.52690 | 32.47084 | 32.77964 | 33.02130 |
| To PIL | 0.00807 | 0.00762 | +0.00045 | 0.00790 | 0.00755 | 0.00924 | 0.00839 |
| PNG | 1.45311 | 1.45246 | +0.00064 | 1.50740 | 1.50221 | 1.61922 | 1.62935 |
| Base64 | 0.03295 | 0.03304 | -0.00009 | 0.03342 | 0.03345 | 0.04062 | 0.04080 |
| Residual | 0.09654 | 0.09824 | -0.00170 | 0.09674 | 0.09800 | 0.12299 | 0.12674 |

| Case | Seed | First arm | A HTTP | B HTTP | Saved | RGB equal |
|---|---:|---|---:|---:|---:|---|
| local-anime | 820143 | B | 34.08875 | 34.66670 | -0.57795 | True |
| local-concept | 820144 | A | 34.30373 | 33.99645 | +0.30727 | True |
| local-painting | 820145 | B | 34.24694 | 34.26497 | -0.01803 | True |
| local-photo | 820146 | A | 34.06841 | 33.86716 | +0.20124 | True |
| local-landscape | 820147 | B | 34.24659 | 34.46187 | -0.21529 | True |
| local-still-life | 820148 | A | 34.41303 | 34.02303 | +0.39000 | True |
| local-animals | 820149 | B | 33.92299 | 34.12824 | -0.20525 | True |
| local-architecture | 820150 | A | 34.21338 | 34.21528 | -0.00190 | True |
| local-illustration | 820151 | B | 33.43416 | 33.47732 | -0.04315 | True |
| local-objects | 820152 | A | 34.19020 | 34.15710 | +0.03310 | True |

The worker timer includes prompt encoding, noise preparation, six denoising steps, VAE decoding, HWC conversion, host copy and accelerator synchronization. Rank 0 produces the PNG. The residual is a difference of wall clocks, so it also includes overlap between workers.

For 10 pairs the mean paired saving is -0.012995 s with a descriptive 95% paired bootstrap interval of [-0.184872, 0.148453] s. The resampling unit is one prompt pair. This interval does not capture between-host or cold-start variability.

* A peak allocated memory was 34.378, 34.378 GiB on the two devices. Warmup took 33.9501 s.
* B peak allocated memory was 34.378, 34.378 GiB on the two devices. Warmup took 34.5374 s.

Full RGB matches were 10/10, with 0 changed pixels and maximum channel error 0.
* OpenAI CLIP ViT-B-16 averaged 0.38225868 (A) and 0.38225868 (B). Maximum per-pair change was 0.00000000.
* OpenAI CLIP ViT-B-32 averaged 0.35599647 (A) and 0.35599647 (B). Maximum per-pair change was 0.00000000.

## Run order and sensitivity

Savings are A minus B in seconds per image. A positive value favors batching. The alternating orders use different prompts, so these groups cannot isolate order from prompt effects. The first pair remains in the headline result.

| Stage | Wins for B | Median paired saving | A first | B first | Mean excluding pair 1 |
|---|---:|---:|---:|---:|---:|
| http_s | 4/10 | -0.00996 | +0.18594 | -0.21193 | +0.04978 |
| model_s | 5/10 | -0.00221 | +0.18519 | -0.20977 | +0.04973 |

Peak memory in GiB for ranks 0 and 1

* A reserved up to 37.266 and 37.264.
* B reserved up to 37.266 and 37.264.
