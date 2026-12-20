# MiniMax-H3-Image on Ascend, TP2

Candidate [`b8a35e5a`](https://github.com/MeiJiaqi/vllm-omni/commit/b8a35e5a99857b5203dbd84132b1d68c8569cbf2) and upstream [`b839226c`](https://github.com/vllm-project/vllm-omni/commit/b839226cdc4ac480124551552978cebe446741f1). See [source identifiers](run-id.json), [checkpoint and environment](run-metadata.json), [method and reproduction](reproduce.md), [tests](checks.md) and [input prompts](prompts.jsonl).

## Latency at concurrency one

A uses ordinary per-step block projections. B groups the six time embeddings at each block on the same workers. Both use resident, unquantized BF16 DiT weights with the exact projection cache disabled. One warmup per arm per resolution and round precedes ten alternating pairs. Round two reverses the order on each prompt. Mean savings are A minus B. HTTP timing ends on complete response receipt, including image encoding and Base64 transfer over loopback.

| Square size | Round | A (s/image) | B (s/image) | Saved (ms) | B faster | RGB equal |
|---|---|---:|---:|---:|---:|---:|
| 2048 | [First](results/test4/2048/results.md) | 6.92093 | 6.74616 | +174.8 | 9/10 | 10/10 |
| 2048 | [Reversed](results/reverse/2048/results.md) | 6.80487 | 6.75104 | +53.8 | 10/10 | 10/10 |
| 2048 | [Both](results/balanced-2048.json) | 6.86290 | 6.74860 | +114.3 | 19/20 | 20/20 |
| 4096 | [First](results/test4/4096/results.md) | 34.49626 | 34.21015 | +286.1 | 6/10 | 10/10 |
| 4096 | [Reversed](results/reverse/4096/results.md) | 34.11282 | 34.12581 | -13.0 | 4/10 | 10/10 |
| 4096 | [Both](results/balanced-4096.json) | 34.30454 | 34.16798 | +136.6 | 10/20 | 20/20 |

Both rounds share prompts. The descriptive 95% bootstrap intervals below resample ten prompt-level means. The first prompt had a large effect in round one. Dropping that prompt in both rounds is a sensitivity check. No measured sample was removed from the reported full means.

* 2048 — the median of the 20 paired savings was 41.7 ms. The mean saving was 114.3 ms with interval [33.9, 254.6] ms. Excluding prompt one from both rounds gives 47.0 ms per image.
* 4096 — the median of the 20 paired savings was 15.6 ms. The mean saving was 136.6 ms with interval [-13.1, 306.8] ms. Excluding prompt one from both rounds gives 73.2 ms per image.

The interleaved 2048 tests show a small reduction. The 4096 interval includes zero, with ten wins in twenty pairs. In a separate process the unmodified resident control averaged 6.7327 s at 2048 and 33.8024 s at 4096, faster than both paired candidate means. When the candidate also started with a fresh 2048 workload, it averaged 6.6145 s, with eight wins against that control. One prompt accounted for 0.7354 s of the 1.1819 s total difference. These are separate launches, so use the within-worker comparisons to assess the option. There is no evidence of a reliable 4096 improvement. These measurements cover the native worker path and one request in flight. The separate default configuration failed during warmup. The A/B result applies only to resident weights with caching disabled.

## Separate source control

C uses the unmodified upstream implementation with the same resident settings. The two control tables separate the fresh process from the paired runs and show warmup latency, peak device memory, per-stage means, P50 and maximum latency. The linked round reports provide prompt-level records and uncertainty intervals.

[2048 control](results/baseline/2048/results.md) · [4096 control](results/baseline/4096/results.md) · [2048 fresh workers](results/fresh/2048/results.md) · [default cache warmup failure](results/cached/2048/results.md)

## Generated examples and quality

Click the links for full-size lossless outputs. Each A/B request log includes RGB SHA-256, output length, both ranks' timings and allocator metrics, projection call and row counts, prompt and seed. The exact same inputs went through all six steps. The 300 single-row calls per rank in A become 50 six-row calls in B, plus one eligibility vote. HCCL kernels were not counted independently.

| Size | Upstream C | A | B | CLIP B/16 A and B | CLIP B/32 A and B |
|---|---|---|---|---:|---:|
| 2048 | [C PNG](samples/2048/C/local-illustration.png) | [A PNG](samples/2048/A/local-illustration.png) | [B PNG](samples/2048/B/local-illustration.png) | 0.38670210 | 0.37112245 |
| 4096 | [C PNG](samples/4096/C/local-illustration.png) | [A PNG](samples/4096/A/local-illustration.png) | [B PNG](samples/4096/B/local-illustration.png) | 0.38225868 | 0.35599647 |

CLIP reports FP32 text/image cosine using OpenAI ViT-B/16 and ViT-B/32. The [2048](results/test4/2048/verified.json) and [4096](results/test4/4096/verified.json) checks record hashes for the decoded images and CLIP inputs. The fixtures cover this device and sample only. Other GEMM implementations can round differently.

The [2048](results/test4/2048) and [4096](results/test4/4096) folders include both arms' per-case CLIP results, reproducible 224-pixel inputs, full-size pixel comparisons, and request JSONL. The [second run](results/reverse) records the reversed orders. The [baseline](results/baseline) contains the separate process measurements. See [SHA256SUMS](SHA256SUMS) for integrity checks.
