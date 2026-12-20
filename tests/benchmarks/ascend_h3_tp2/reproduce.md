# Real-weight TP2 AdaLN evaluation

MiniMax-H3-Image, text-to-image only. Each result is model-generated. The A and B arms use the same native checkpoint, DiffusionWorker instances, input prompt, seed, size and TP group. See `run-metadata.json` for config and index checksums and runtime versions. These are custom prompts. The metric is the paired difference at fixed seeds.

## Method

* Native MiniMaxH3ImagePipeline with two logical Ascend910_9362 devices. Eager mode, TP2, text encoder TP2, SP1, DP1, deterministic NPU execution, BF16 DiT, six PDD steps, CPU RNG and native VAE. The text encoder uses rank-local layer offload. DiT weights stay on NPU. No edit or reference input is present.
* Both arms set `minimax_h3_adaln_cache=false` and `minimax_h3_adaln_offload=false`. Construct the candidate once with `minimax_h3_batch_adaln=true` and assert that the pipeline accepted it. For each A request both ranks set the resolved boolean to false. For each B request both set it to true. The two arms share service initialization and differ only by this setting. There is no per-image decision in the product. A is the matched opt-out in the candidate. See C for the separate control.
* A wrapper counts calls to block projections in both arms. It does not modify the tensor, register a module hook or synchronize the accelerator. Each worker rejects an A request unless it sees 300 single-row block projections. B requires 50 six-row calls. The last output projection is outside these counts. The number of underlying HCCL kernels is not independently profiled.
* The benchmark uses a private loopback server with one request in flight. This includes both model workers, text encoding, all six steps, VAE, synchronization, host copy, native PIL postprocessing, lossless PNG compression level 1 and transfer of the Base64 JSON response. The client stops the clock after reading the entire HTTP body. Decoding, hashing, saving and CLIP are outside timing. The scope is single-request latency through the loopback harness. The OpenAI API entrypoint and concurrent scheduling were outside this run.
* Each round starts with one warmup per arm and resolution, followed by ten prompts alternating AB and BA. Round two reverses every order, including warmups. The same two workers run round one at 4096 and 2048, then round two at 2048 and 4096. The reversed round was added after observing variability in round one. Verify RGB from decoded full PNGs. The two OpenAI CLIP checks use unscaled cosine similarity on lossless 224-pixel square RGB inputs obtained from the same images using Pillow bicubic resizing, equivalent to square CLIP preprocessing. Neither proxy establishes an official CLIPScore or a universal accuracy floor.
* Mean savings are A minus B. Positive means less time with batching. The uncertainty interval is a paired percentile bootstrap over prompts, seeded with 555819. Timings on a single machine do not quantify cross-device variability.
* C loads the upstream revision in fresh processes with the same resident options. The code asserts the absence of the candidate flag. C runs at 2048 followed by 4096. Worker restart, request order and compilation history differ. Only A and B are paired in time. A separate 2048-only control uses unmodified upstream with an empty cache config. The [default run failed in warmup](results/cached/2048/results.md), so there are no timing or image claims for it. A final 2048-only process starts directly with batching enabled to match the upstream control's resolution order. These two additional checks were scheduled after observing a between-process difference and do not change the paired A/B measurements.
* For each size, `balance.py` averages the two measured differences for each prompt and resamples those ten means. It separately reports the raw 20-pair median and a sensitivity calculation excluding the first prompt of each round. The primary means include all ten prompts and omit warmups. Peak memory is the maximum of the reset per-request PyTorch allocator counters. It excludes some driver and communication allocations.

## Run

Work in a clean copy of this evidence directory. Set `MODEL` to the absolute directory of the native H3-Image checkpoint. Set `CANDIDATE` and `BASE` to separate absolute checkout paths matching `run-id.json`. Use the runtime in `run-metadata.json` and a configured CANN environment. The measurements used 2 × 64 GiB logical NPUs in one Ascend 910C and an approximately 210 GiB host memory quota. Do not generalize fit to smaller configurations.

In the recorded vLLM 0.34 environment the worker import graph requires the v0.35.0 `KVCacheLayerConfig` type. Point `VLLM_035` at a local checkout of [vLLM v0.35.0](https://github.com/vllm-project/vllm/tree/v0.35.0). The helper extracts that declaration for imports only, checks its digest, and places it in the test directory. Paged KV management is not in the image path. This workaround is absent from the proposed source changes. Skip both commands when the native dependency stack already provides the type.

```bash
python prepare_compat.py "$VLLM_035"
export COMPAT=1
```

The wrapper below replays the original server and client commands, including both request orders. Use fresh output directories. The original command scripts used a sandboxed interpreter. The wrapper calls the same Python harnesses through the activated environment. Each invocation stops its own localhost worker pair.

```bash
OMNI="$CANDIDATE" bash bench.sh candidate
OMNI="$BASE" bash bench.sh upstream
OMNI="$CANDIDATE" bash bench.sh fresh
python fresh_report.py .
for size in 2048 4096
do
    python reference_report.py . "$size"
    python verify_images.py "test4/$size" "test4/$size"
    python verify_images.py "reverse/$size" "reverse/$size"
done
```

The optional upstream defaults control used `OMNI="$BASE" bash bench.sh cached` between the two fresh resident launches. It failed in a native memory copy on the recorded stack. It is not required to reproduce the resident comparison.

Recompute the recorded comparisons without a model using `python balance.py 2048 results`, `python balance.py 4096 results`, and `python reference_report.py results 2048` or `4096`. For the per-round tables run `python analyze.py results/test4/2048` then `python stage_report.py results/test4/2048`. For round two select `results/reverse/2048` and add `--reverse` to the latter command. Replace the resolution with `4096` as needed.

## Output validation

The full PNGs were decoded to RGB on the server and independently checked against the request hashes on the client. `samples/<size>` carries original full-resolution illustration files for the control and both settings. The sample was selected for its small PNG size. Each round's paired per-prompt metrics and RGB digests are in `results`. `results/test4/<size>/{A,B}/inputs` holds the lossless square CLIP inputs for all ten measured pairs. Repeated copies of identical inputs are omitted.

For the optional CPU similarity check, use [OpenAI CLIP](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6), torch 2.15.0 and Pillow 13.0.0, Python 3.12. Put both checkpoints in the default CLIP cache. The scorer validates their SHA-256 digests.

```bash
for size in 2048 4096
do
    for model in ViT-B/16 ViT-B/32
    do
        python clip_score.py "results/test4/$size/A" "results/test4/$size/B" --model "$model"
    done
done
```

For fresh runs replace `results/test4` with `test4` or `reverse` and run the scorer on the recorded outputs. The included `SHA256SUMS` covers the archived files before regenerating any reports.
