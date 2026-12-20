"""Treat one prompt with both run orders as a single unit when resampling."""
from pathlib import Path
from statistics import mean, median
import json
import sys
from analyze import paired, read

size = int(sys.argv[1])
folder = Path(sys.argv[2])
runs = [folder / rnd / str(size) for rnd in ("test4", "reverse")]
def load_arm(root, mode):
    return [r for r in read(root / mode / "requests.jsonl") if not r["warmup"]]

arms = [{m: load_arm(root, m) for m in "AB"} for root in runs]
n = len(arms[0]["A"])
assert n == 10
for arm in arms:
    assert all(len(values) == n for values in arm.values())
for i in range(n):
    for k in ("id", "text", "seed", "size"):
        assert len({arm[m][i][k] for arm in arms for m in "AB"}) == 1
    for arm in arms:
        for m in "AB":
            r = arm[m][i]
            assert r["size"] == size
            assert len(r["ranks"]) == 2
            for rank in r["ranks"]:
                assert (rank["calls"], rank["rows"]) == ((300, 300) if m == "A" else (50, 300))
summary = {"size": size, "n_prompts": n, "measured_per_arm": 2*n}
summary["within_pair_rgb_matches"] = sum(
    arm["A"][i]["rgb_sha256"] == arm["B"][i]["rgb_sha256"] for i in range(n) for arm in arms)
summary["all_four_rgb_matches"] = sum(
    len({arm[m][i]["rgb_sha256"] for arm in arms for m in "AB"}) == 1 for i in range(n))
for key in ("http_s", "model_s"):
    times = [[mean(arm[m][i][key] for arm in arms) for i in range(n)] for m in "AB"]
    s = paired(*times)
    d = [[arm["A"][i][key] - arm["B"][i][key] for i in range(n)] for arm in arms]
    s["wins_out_of_20"] = sum(delta > 0 for ds in d for delta in ds)
    s["median_20_s"] = median(delta for ds in d for delta in ds)
    s["all_but_first_prompt_each_round_saved_s"] = mean(s["deltas_s"][1:])
    s["A_first_mean_s"] = mean(d[0][::2] + d[1][1::2])
    s["B_first_mean_s"] = mean(d[0][1::2] + d[1][::2])
    summary[key] = s
print(json.dumps(summary,indent=2))
(folder / f"balanced-{size}.json").write_text(json.dumps(summary,indent=2) + "\n")
