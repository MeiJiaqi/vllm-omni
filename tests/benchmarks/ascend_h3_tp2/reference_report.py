"""Audit separate unmodified upstream controls against the two candidate modes."""
import json
import statistics as s
import sys
from pathlib import Path
from analyze import read

root = Path(sys.argv[1])
size = sys.argv[2]
arms = [("baseline", "C"), ("test4", "A"), ("test4", "B"), ("reverse", "A"), ("reverse", "B")]
all_runs = {}
for run, mode in arms:
    rows = read(root / run / size / mode / "requests.jsonl")
    assert len(rows) == 11 and rows[0]["warmup"] and not any(r["warmup"] for r in rows[1:])
    for r in rows:
        assert int(size) == r["size"] and len(r["ranks"]) == 2
        assert all(k["calls"] == (50 if mode == "B" else 300) and k["rows"] == 300 for k in r["ranks"])
    all_runs[(run, mode)] = rows
matches = 0
for rows in zip(*all_runs.values(), strict=True):
    for k in ("id", "text", "seed", "size"):
        assert len({r[k] for r in rows}) == 1
    if not rows[0]["warmup"]:
        matches += len({r["rgb_sha256"] for r in rows}) == 1
out = [f"# Unmodified source control at {size} × {size}", "",
       "C ran in a separate process on the upstream tree with the same resident settings. A and B shared workers on the candidate. Each row includes ten measured images. Warmup appears separately. The process restart prevents attributing a raw C to B difference to projection batching alone.", "",
       "| Arm | Warmup HTTP | HTTP mean | P50 | Maximum | Worker mean | PIL | PNG | Base64 | Residual | Peak allocated GiB | Peak reserved GiB |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for (run, mode), rows in all_runs.items():
    r = rows[1:]
    dt = [x["http_s"] for x in r]
    alloc, reserved = (max(y[key] for x in r for y in x["ranks"]) for key in ("peak_alloc_GiB", "peak_reserved_GiB"))
    worker = s.mean(x["model_s"] for x in r)
    post = s.mean(x["ranks"][0]["post_s"] for x in r)
    png = s.mean(x["ranks"][0]["png_s"] for x in r)
    enc = s.mean(x["base64_s"] for x in r)
    rest = s.mean(dt) - worker - post - png - enc
    out.append(f"| {run} {mode} | {rows[0]['http_s']:.4f} | {s.mean(dt):.5f} | {s.median(dt):.5f} | {max(dt):.5f} | {worker:.5f} | {post:.5f} | {png:.5f} | {enc:.5f} | {rest:.5f} | {alloc:.4f} | {reserved:.4f} |")
out += ["", f"Full decoded RGB SHA-256 matched between C and all four candidate outputs for {matches}/10 prompts.", ""]
(root/"baseline"/size/"results.md").write_text("\n".join(out))
print("\n".join(out))
