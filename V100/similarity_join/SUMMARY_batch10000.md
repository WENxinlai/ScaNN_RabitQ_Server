# kNN self-join measured results

Batch=10000; cosine; directed k=10; self edges excluded. Time includes materializing the full host neighbor graph. Recall is measured on 2,048 sampled base queries against exact all-base FP32 search.

Each table cell is the fastest measured build+join point meeting the recall target; actual recalls differ. No interpolation. Build is measured once, join time is the median of 3 repeats.

For NN-Descent, join time/rate means graph extraction and finalization only; graph generation is in build time. It is therefore omitted from the search-throughput panel.

## SIFT_1000000_cosine_k10

| Method | Target recall | Actual recall | Build (s) | Join (s) | Total (s) | Join vectors/s |
|---|---:|---:|---:|---:|---:|---:|
| CAGRA (nn_descent, g=32) | 0.95 | 0.99189 | 18.152 | 1.167 | 19.318 | 857,127 |
| CAGRA (nn_descent, g=32) | 0.99 | 0.99189 | 18.152 | 1.167 | 19.318 | 857,127 |
| CAGRA (nn_descent, g=64) | 0.95 | 0.99883 | 22.700 | 1.582 | 24.282 | 632,132 |
| CAGRA (nn_descent, g=64) | 0.99 | 0.99883 | 22.700 | 1.582 | 24.282 | 632,132 |
| cuVS IVF-Flat | 0.95 | 0.96489 | 2.160 | 10.512 | 12.672 | 95,131 |
| cuVS IVF-Flat | 0.99 | 0.99771 | 2.160 | 39.460 | 41.620 | 25,342 |
| NN-Descent (g=32) | 0.95 | 0.99946 | 14.994 | 0.424 | 15.418 | 2,361,112 |
| NN-Descent (g=32) | 0.99 | 0.99946 | 14.994 | 0.424 | 15.418 | 2,361,112 |
| NN-Descent (g=64) | 0.95 | 0.99985 | 19.261 | 0.729 | 19.991 | 1,370,845 |
| NN-Descent (g=64) | 0.99 | 0.99985 | 19.261 | 0.729 | 19.991 | 1,370,845 |
| Ours (AVQ + RaBitQ) | 0.95 | 0.95317 | 226.937 | 2.206 | 229.144 | 453,219 |
| Ours (AVQ + RaBitQ) | 0.99 | not reached | — | — | — | — |

## SIFT_100000_cosine_k10

| Method | Target recall | Actual recall | Build (s) | Join (s) | Total (s) | Join vectors/s |
|---|---:|---:|---:|---:|---:|---:|
| cuVS brute-force | 0.95 | 1.00000 | 0.033 | 0.445 | 0.478 | 224,580 |
| cuVS brute-force | 0.99 | 1.00000 | 0.033 | 0.445 | 0.478 | 224,580 |
| CAGRA (nn_descent, g=32) | 0.95 | 0.99883 | 2.214 | 0.058 | 2.273 | 1,716,434 |
| CAGRA (nn_descent, g=32) | 0.99 | 0.99883 | 2.214 | 0.058 | 2.273 | 1,716,434 |
| CAGRA (nn_descent, g=64) | 0.95 | 0.99980 | 2.764 | 0.104 | 2.868 | 965,723 |
| CAGRA (nn_descent, g=64) | 0.99 | 0.99980 | 2.764 | 0.104 | 2.868 | 965,723 |
| cuVS IVF-Flat | 0.95 | 0.95225 | 0.476 | 0.188 | 0.664 | 532,958 |
| cuVS IVF-Flat | 0.99 | 0.99883 | 0.476 | 0.676 | 1.152 | 147,968 |
| NN-Descent (g=32) | 0.95 | 1.00000 | 1.434 | 0.034 | 1.468 | 2,963,282 |
| NN-Descent (g=32) | 0.99 | 1.00000 | 1.434 | 0.034 | 1.468 | 2,963,282 |
| NN-Descent (g=64) | 0.95 | 1.00000 | 1.823 | 0.067 | 1.890 | 1,484,377 |
| NN-Descent (g=64) | 0.99 | 1.00000 | 1.823 | 0.067 | 1.890 | 1,484,377 |
| Ours (AVQ + RaBitQ) | 0.95 | 0.97808 | 42.314 | 0.147 | 42.462 | 678,313 |
| Ours (AVQ + RaBitQ) | 0.99 | not reached | — | — | — | — |

## T2I_1000000_cosine_k10

| Method | Target recall | Actual recall | Build (s) | Join (s) | Total (s) | Join vectors/s |
|---|---:|---:|---:|---:|---:|---:|
| CAGRA (nn_descent, g=32) | 0.95 | 0.98579 | 20.164 | 1.047 | 21.211 | 955,398 |
| CAGRA (nn_descent, g=32) | 0.99 | 0.99204 | 20.164 | 1.868 | 22.032 | 535,473 |
| cuVS IVF-Flat | 0.95 | 0.97197 | 3.428 | 8.167 | 11.595 | 122,448 |
| cuVS IVF-Flat | 0.99 | 0.99556 | 3.428 | 31.100 | 34.528 | 32,154 |
| NN-Descent (g=32) | 0.95 | 0.99980 | 18.714 | 0.490 | 19.204 | 2,039,900 |
| NN-Descent (g=32) | 0.99 | 0.99980 | 18.714 | 0.490 | 19.204 | 2,039,900 |

## T2I_100000_cosine_k10

| Method | Target recall | Actual recall | Build (s) | Join (s) | Total (s) | Join vectors/s |
|---|---:|---:|---:|---:|---:|---:|
| cuVS brute-force | 0.95 | 1.00000 | 0.031 | 0.705 | 0.736 | 141,901 |
| cuVS brute-force | 0.99 | 1.00000 | 0.031 | 0.705 | 0.736 | 141,901 |
| CAGRA (nn_descent, g=32) | 0.95 | 0.99995 | 3.066 | 0.170 | 3.236 | 587,258 |
| CAGRA (nn_descent, g=32) | 0.99 | 0.99995 | 3.066 | 0.170 | 3.236 | 587,258 |
| CAGRA (nn_descent, g=64) | 0.95 | 1.00000 | 2.913 | 0.179 | 3.093 | 557,160 |
| CAGRA (nn_descent, g=64) | 0.99 | 1.00000 | 2.913 | 0.179 | 3.093 | 557,160 |
| cuVS IVF-Flat | 0.95 | 0.97314 | 0.519 | 0.307 | 0.825 | 325,832 |
| cuVS IVF-Flat | 0.99 | 0.99126 | 0.519 | 0.574 | 1.093 | 174,070 |
| NN-Descent (g=32) | 0.95 | 0.99990 | 1.565 | 0.046 | 1.611 | 2,154,382 |
| NN-Descent (g=32) | 0.99 | 0.99990 | 1.565 | 0.046 | 1.611 | 2,154,382 |
| NN-Descent (g=64) | 0.95 | 1.00000 | 2.600 | 0.091 | 2.691 | 1,097,134 |
| NN-Descent (g=64) | 0.99 | 1.00000 | 2.600 | 0.091 | 2.691 | 1,097,134 |
| Ours (AVQ + RaBitQ) | 0.95 | 0.97339 | 36.660 | 0.161 | 36.822 | 619,330 |
| Ours (AVQ + RaBitQ) | 0.99 | 0.99282 | 36.660 | 0.478 | 37.138 | 209,332 |

