# 2048 fresh worker comparison

The unmodified resident control and the fresh candidate each begin on 2048. The two interleaved rounds share a worker pair which began on 4096. These additional fresh-process observations include between-process variability. Only the interleaved comparison isolates the option in the same processes. The separate default cached run produced no timings.

All times are seconds for one request at a time. The first request is reported separately from the ten measured prompts. Peak allocation and reservation are maxima over both ranks for measured images.

| Configuration | First HTTP | HTTP mean | P50 | P100 | Worker mean | PIL | PNG | Base64 | Residual | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Upstream resident | 28.2163 | 6.73270 | 6.59832 | 7.44660 | 6.32262 | 0.00215 | 0.36981 | 0.00904 | 0.02908 | 34.379 | 36.051 |
| Candidate B first run | 6.6848 | 6.74616 | 6.74600 | 6.78306 | 6.33523 | 0.00205 | 0.37441 | 0.00855 | 0.02592 | 34.379 | 35.275 |
| Candidate B reversed | 6.7777 | 6.75104 | 6.75911 | 6.80874 | 6.34026 | 0.00213 | 0.37391 | 0.00859 | 0.02615 | 34.379 | 35.275 |
| Candidate B fresh | 29.2376 | 6.61451 | 6.53447 | 7.27500 | 6.20507 | 0.00209 | 0.37031 | 0.00942 | 0.02762 | 34.379 | 36.051 |

Decoded RGB hashes matched across these four sets for 10/10 measured prompts.
