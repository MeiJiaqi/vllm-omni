# 2048 × 2048 paired runs

Times are seconds per image at concurrency one. P100 is the maximum. Warmup is excluded.

| Stage | A mean | B mean | Saved | A p50 | B p50 | A p100 | B p100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full HTTP | 6.80487 | 6.75104 | +0.05383 | 6.82120 | 6.75911 | 6.85803 | 6.80874 |
| Worker, slower rank | 6.39480 | 6.34026 | +0.05454 | 6.40091 | 6.33632 | 6.43347 | 6.37095 |
| To PIL | 0.00200 | 0.00213 | -0.00013 | 0.00193 | 0.00212 | 0.00234 | 0.00252 |
| PNG | 0.37372 | 0.37391 | -0.00019 | 0.38793 | 0.38587 | 0.40114 | 0.40210 |
| Base64 | 0.00855 | 0.00859 | -0.00004 | 0.00889 | 0.00892 | 0.00993 | 0.00989 |
| Residual | 0.02580 | 0.02615 | -0.00035 | 0.02700 | 0.02691 | 0.02981 | 0.03090 |

| Case | Seed | First arm | A HTTP | B HTTP | Saved | RGB equal |
|---|---:|---|---:|---:|---:|---|
| local-anime | 820143 | B | 6.80721 | 6.76292 | +0.04429 | True |
| local-concept | 820144 | A | 6.84770 | 6.80874 | +0.03896 | True |
| local-painting | 820145 | B | 6.83739 | 6.76893 | +0.06845 | True |
| local-photo | 820146 | A | 6.83455 | 6.78548 | +0.04907 | True |
| local-landscape | 820147 | B | 6.82335 | 6.72060 | +0.10275 | True |
| local-still-life | 820148 | A | 6.85803 | 6.75531 | +0.10273 | True |
| local-animals | 820149 | B | 6.81282 | 6.73607 | +0.07674 | True |
| local-architecture | 820150 | A | 6.81906 | 6.78901 | +0.03005 | True |
| local-illustration | 820151 | B | 6.65510 | 6.63245 | +0.02265 | True |
| local-objects | 820152 | A | 6.75351 | 6.75087 | +0.00264 | True |

The worker timer includes prompt encoding, noise preparation, six denoising steps, VAE decoding, HWC conversion, host copy and accelerator synchronization. Rank 0 produces the PNG. The residual is a difference of wall clocks, so it also includes overlap between workers.

For 10 pairs the mean paired saving is 0.053833 s with a descriptive 95% paired bootstrap interval of [0.034805, 0.073466] s. The resampling unit is one prompt pair. This interval does not capture between-host or cold-start variability.

* A peak allocated memory was 34.379, 34.379 GiB on the two devices. Warmup took 6.7432 s.
* B peak allocated memory was 34.379, 34.379 GiB on the two devices. Warmup took 6.7777 s.

Full RGB matches were 10/10, with 0 changed pixels and maximum channel error 0.
* OpenAI CLIP ViT-B-16 averaged 0.38670210 (A) and 0.38670210 (B). Maximum per-pair change was 0.00000000.
* OpenAI CLIP ViT-B-32 averaged 0.37112245 (A) and 0.37112245 (B). Maximum per-pair change was 0.00000000.

## Run order and sensitivity

Savings are A minus B in seconds per image. A positive value favors batching. The alternating orders use different prompts, so these groups cannot isolate order from prompt effects. The first pair remains in the headline result.

| Stage | Wins for B | Median paired saving | A first | B first | Mean excluding pair 1 |
|---|---:|---:|---:|---:|---:|
| http_s | 10/10 | +0.04668 | +0.04469 | +0.06298 | +0.05489 |
| model_s | 10/10 | +0.04590 | +0.04450 | +0.06458 | +0.05562 |

Peak memory in GiB for ranks 0 and 1

* A reserved up to 35.275 and 35.273.
* B reserved up to 35.275 and 35.273.
