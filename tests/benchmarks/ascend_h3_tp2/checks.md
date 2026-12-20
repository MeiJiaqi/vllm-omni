# Focused checks

The measured Python tree matches the candidate identified in [run-id.json](run-id.json). Only these H3 tests ran. Test fixtures were isolated from parent conftests. Automatic plugin discovery was disabled, with pytest-mock loaded explicitly. Under the vLLM 0.34 runtime the same import compatibility setup as the benchmark was applied.

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1
t="$OMNI/tests/diffusion/models/minimax_h3"
PYTHONPATH="$OMNI:$PYTHONPATH" python -B -u -c 'import compat,pytest,sys;sys.exit(pytest.main(sys.argv[1:]))' \
    -p pytest_mock.plugin -q --disable-warnings --tb=short -p no:cacheprovider \
    --confcutdir="$t" "$t/test_image_batch_adaln.py" "$t/test_minimax_h3_image.py" "$t/test_adaln_cache.py"
```

For the upstream check omit `test_image_batch_adaln.py`. The recorded runs used the selected test files in isolated package directories. The command above uses `--confcutdir` for a full source checkout.

* Upstream — 200 passed, 12 warnings in 35.00s.
* Candidate — 203 passed, 15 warnings in 35.34s.
* `pre-commit run --files $(git diff --name-only HEAD^ HEAD)` in the candidate checkout — 21 hooks passed. The others skipped unmatched file types.
* `git diff --check HEAD^ HEAD` passed.

## Small CPU collective check

`GLOO_SOCKET_IFNAME=lo0 python gloo.py "$CANDIDATE"` ran with PyTorch 2.15.0 on macOS. On a Linux host select its local loopback interface. This isolated harness extracts the relevant methods and provides a test sharded linear with CPU Gloo. A hook on one rank vetoed the plan on both processes. After removal, each rank verified six sets of three outputs against dense references. The real two-rank test independently asserts row and call counts at each worker. The CPU check does not measure HCCL communication.

The full CI suite, edit requests, other platforms, loaded adapters, concurrent cached deployment, multiple concurrent requests and a full API server were outside the runtime comparison.
