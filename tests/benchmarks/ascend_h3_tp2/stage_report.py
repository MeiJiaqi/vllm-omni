"""Aggregate paired wall times. The residual contains IPC, HTTP and JSON serialization."""
import json, math, statistics as stats, sys
from pathlib import Path
from analyze import read

root = Path(sys.argv[1])
reverse = "--reverse" in sys.argv
s = json.loads((root / "summary.json").read_text())
runs = {key: [v for v in read(root/key/"requests.jsonl") if not v["warmup"]] for key in "AB"}
for rows in runs.values():
    for row in rows:
        rank0 = row["ranks"][0]
        for k in ("post_s","png_s"):
            row[k] = rank0[k]
        row["other"] = row["http_s"] - sum(row[k] for k in ("model_s", "post_s", "png_s", "base64_s"))
out = [f"# {root.name} × {root.name} paired runs", "",
       "Times are seconds per image at concurrency one. P100 is the maximum. Warmup is excluded.", "",
       "| Stage | A mean | B mean | Saved | A p50 | B p50 | A p100 | B p100 |",
       "|---|---:|---:|---:|---:|---:|---:|---:|"]
for key, label in [("http_s","Full HTTP"),("model_s","Worker, slower rank"),("post_s","To PIL"),("png_s","PNG"),("base64_s","Base64"),("other","Residual")]:
    a,b=([r[key] for r in runs[m]] for m in "AB")
    delta=stats.mean(a)-stats.mean(b)
    out.append(f"| {label} | {stats.mean(a):.5f} | {stats.mean(b):.5f} | {delta:+.5f} | {stats.median(a):.5f} | {stats.median(b):.5f} | {max(a):.5f} | {max(b):.5f} |")
out += ["","| Case | Seed | First arm | A HTTP | B HTTP | Saved | RGB equal |","|---|---:|---|---:|---:|---:|---|"]
for i,(a,b) in enumerate(zip(runs["A"],runs["B"],strict=True)):
    out.append(f"| {a['id']} | {a['seed']} | {'AB'[(i+reverse)%2]} | {a['http_s']:.5f} | {b['http_s']:.5f} | {a['http_s']-b['http_s']:+.5f} | {a['rgb_sha256']==b['rgb_sha256']} |")
out += ["", "The worker timer includes prompt encoding, noise preparation, six denoising steps, VAE decoding, HWC conversion, host copy and accelerator synchronization. Rank 0 produces the PNG. The residual is a difference of wall clocks, so it also includes overlap between workers.", ""]
low,high=s['http_s']['paired_mean_bootstrap_95_s']
out += [f"For {s['pairs']} pairs the mean paired saving is {s['http_s']['saved_s']:.6f} s with a descriptive 95% paired bootstrap interval of [{low:.6f}, {high:.6f}] s. The resampling unit is one prompt pair. This interval does not capture between-host or cold-start variability.", ""]
for m in "AB":
    out.append(f"* {m} peak allocated memory was {', '.join(f'{x:.3f}' for x in s['peak_alloc_GiB'][m])} GiB on the two devices. Warmup took {s['warmup'][m][0]:.4f} s.")
out+=["", f"Full RGB matches were {s['rgb_match']}/{s['pairs']}, with {s['changed_pixels']} changed pixels and maximum channel error {s['max_abs']}."]
for k in ["ViT-B-16","ViT-B-32"]:
    if k in s:
        out.append(f"* OpenAI CLIP {k} averaged {s[k]['A']:.8f} (A) and {s[k]['B']:.8f} (B). Maximum per-pair change was {s[k]['max_abs_delta']:.8f}.")
out += ["", "## Run order and sensitivity", "",
        "Savings are A minus B in seconds per image. A positive value favors batching. The alternating orders use different prompts, so these groups cannot isolate order from prompt effects. The first pair remains in the headline result.", "",
        "| Stage | Wins for B | Median paired saving | A first | B first | Mean excluding pair 1 |",
        "|---|---:|---:|---:|---:|---:|"]
for k in ["http_s", "model_s"]:
    d=s[k]["deltas_s"]
    if len(d)>1:
        out.append(f"| {k} | {s[k]['wins']}/{len(d)} | {stats.median(d):+.5f} | {stats.mean(d[int(reverse)::2]):+.5f} | {stats.mean(d[int(not reverse)::2]):+.5f} | {stats.mean(d[1:]):+.5f} |")
out += ["", "Peak memory in GiB for ranks 0 and 1", ""]
for m in "AB":
    reserved=s["peak_reserved_GiB"][m]
    out.append(f"* {m} reserved up to {reserved[0]:.3f} and {reserved[1]:.3f}.")
(root/"results.md").write_text("\n".join(out)+"\n")
