# 2048 × 2048 paired runs

Times are seconds per image at concurrency one. P100 is the maximum. Warmup is excluded.

| Stage | A mean | B mean | Saved | A p50 | B p50 | A p100 | B p100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full HTTP | 6.92093 | 6.74616 | +0.17477 | 6.80621 | 6.74600 | 8.13917 | 6.78306 |
| Worker, slower rank | 6.50921 | 6.33523 | +0.17399 | 6.38410 | 6.33435 | 7.69824 | 6.36931 |
| To PIL | 0.00208 | 0.00205 | +0.00004 | 0.00202 | 0.00203 | 0.00244 | 0.00239 |
| PNG | 0.37498 | 0.37441 | +0.00057 | 0.38657 | 0.38597 | 0.40283 | 0.40511 |
| Base64 | 0.00862 | 0.00855 | +0.00007 | 0.00892 | 0.00890 | 0.01000 | 0.00995 |
| Residual | 0.02603 | 0.02592 | +0.00011 | 0.02728 | 0.02680 | 0.03075 | 0.02980 |

| Case | Seed | First arm | A HTTP | B HTTP | Saved | RGB equal |
|---|---:|---|---:|---:|---:|---|
| local-anime | 820143 | A | 8.13917 | 6.74267 | +1.39650 | True |
| local-concept | 820144 | B | 6.80979 | 6.77058 | +0.03921 | True |
| local-painting | 820145 | A | 6.80263 | 6.72771 | +0.07492 | True |
| local-photo | 820146 | B | 6.83713 | 6.74358 | +0.09355 | True |
| local-landscape | 820147 | A | 6.82597 | 6.76703 | +0.05894 | True |
| local-still-life | 820148 | B | 6.82067 | 6.78306 | +0.03761 | True |
| local-animals | 820149 | A | 6.76826 | 6.73527 | +0.03299 | True |
| local-architecture | 820150 | B | 6.76148 | 6.78244 | -0.02096 | True |
| local-illustration | 820151 | A | 6.66119 | 6.66083 | +0.00036 | True |
| local-objects | 820152 | B | 6.78295 | 6.74842 | +0.03453 | True |

The worker timer includes prompt encoding, noise preparation, six denoising steps, VAE decoding, HWC conversion, host copy and accelerator synchronization. Rank 0 produces the PNG. The residual is a difference of wall clocks, so it also includes overlap between workers.

For 10 pairs the mean paired saving is 0.174766 s with a descriptive 95% paired bootstrap interval of [0.023438, 0.452796] s. The resampling unit is one prompt pair. This interval does not capture between-host or cold-start variability.

* A peak allocated memory was 34.379, 34.379 GiB on the two devices. Warmup took 8.1882 s.
* B peak allocated memory was 34.379, 34.379 GiB on the two devices. Warmup took 6.6848 s.

Full RGB matches were 10/10, with 0 changed pixels and maximum channel error 0.
* OpenAI CLIP ViT-B-16 averaged 0.38670210 (A) and 0.38670210 (B). Maximum per-pair change was 0.00000000.
* OpenAI CLIP ViT-B-32 averaged 0.37112245 (A) and 0.37112245 (B). Maximum per-pair change was 0.00000000.

## Run order and sensitivity

Savings are A minus B in seconds per image. A positive value favors batching. The alternating orders use different prompts, so these groups cannot isolate order from prompt effects. The first pair remains in the headline result.

| Stage | Wins for B | Median paired saving | A first | B first | Mean excluding pair 1 |
|---|---:|---:|---:|---:|---:|
| http_s | 9/10 | +0.03841 | +0.31274 | +0.03679 | +0.03902 |
| model_s | 9/10 | +0.04006 | +0.31076 | +0.03721 | +0.03872 |

Peak memory in GiB for ranks 0 and 1

* A reserved up to 35.275 and 35.273.
* B reserved up to 35.275 and 35.273.
