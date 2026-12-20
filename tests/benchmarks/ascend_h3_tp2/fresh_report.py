"""Compare resident workers that start on 2048 with the interleaved measurements."""
import json, statistics as st
from pathlib import Path
import sys
from analyze import read

out = Path(sys.argv[1])
p = out / "fresh/2048"
def requests(run, arm):
    return read(out/run/"2048"/arm/"requests.jsonl")
groups = [requests(stage, mode) for stage,mode in [("baseline","C"),("test4","B"),("reverse","B"),("fresh","B")]]
assert all(len(g)==11 and g[0]["warmup"] and not any(r["warmup"] for r in g[1:]) for g in groups)
for rows in zip(*groups,strict=True):
    assert all(len({r[k] for r in rows})==1 for k in ("id","seed","text","size"))
matches=sum(len({r["rgb_sha256"] for r in rows})==1 for rows in list(zip(*groups,strict=True))[1:])
lines=["# 2048 fresh worker comparison", "",
       "The unmodified resident control and the fresh candidate each begin on 2048. The two interleaved rounds share a worker pair which began on 4096. These additional fresh-process observations include between-process variability. Only the interleaved comparison isolates the option in the same processes. The separate default cached run produced no timings.",
       "", "All times are seconds for one request at a time. The first request is reported separately from the ten measured prompts. Peak allocation and reservation are maxima over both ranks for measured images.",
       "", "| Configuration | First HTTP | HTTP mean | P50 | P100 | Worker mean | PIL | PNG | Base64 | Residual | Peak allocated GiB | Peak reserved GiB |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for label, rows in zip(["Upstream resident","Candidate B first run","Candidate B reversed","Candidate B fresh"],groups):
    r=rows[1:]
    dt=[v["http_s"] for v in r]
    rank=lambda key: max(a[key] for x in r for a in x["ranks"])
    model=st.mean(x["model_s"] for x in r)
    pil=st.mean(x["ranks"][0]["post_s"] for x in r)
    png=st.mean(x["ranks"][0]["png_s"] for x in r)
    b64=st.mean(x["base64_s"] for x in r)
    residual=st.mean(dt)-model-pil-png-b64
    lines.append(f"| {label} | {rows[0]['http_s']:.4f} | {st.mean(dt):.5f} | {st.median(dt):.5f} | {max(dt):.5f} | {model:.5f} | {pil:.5f} | {png:.5f} | {b64:.5f} | {residual:.5f} | {rank('peak_alloc_GiB'):.3f} | {rank('peak_reserved_GiB'):.3f} |")
lines+=["",f"Decoded RGB hashes matched across these four sets for {matches}/10 measured prompts.", ""]

(p/"results.md").write_text("\n".join(lines))
print("\n".join(lines))
