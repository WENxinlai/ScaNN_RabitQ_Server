# Index-build optimization regression report

Same-data, same-GPU paired runs; each version has three fresh builds, then the original independent-query budgets and 2 warmups + 3×3 timing. Query code and GT are unchanged.

Different datasets ran on separate GPUs concurrently; all versions within each dataset ran sequentially on the same GPU. Shared host load and sequential order can affect timing.

|Dataset|Backend|Build mean ± sample SD (s)|Speedup vs reference|Search state bitwise equal|
|---|---|---:|---:|---|
|LAION|reference|262.969 ± 14.211|1.00×|reference|
|LAION|cuda_compatible|138.037 ± 0.163|1.91×|True|
|LAION|cuda_batched|42.392 ± 0.125|6.20×|False|
|SIFT|reference|185.217 ± 0.346|1.00×|reference|
|SIFT|cuda_compatible|109.721 ± 21.132|1.69×|True|
|SIFT|cuda_batched|9.457 ± 0.016|19.59×|False|
|T2I|reference|207.369 ± 10.531|1.00×|reference|
|T2I|cuda_compatible|100.703 ± 5.018|2.06×|True|
|T2I|cuda_batched|15.370 ± 0.051|13.49×|False|

## Historical graph baseline comparison

`Ours` in the figures is the batched experimental path. `Original` and `Compatible` identify the other two build variants. Graph baselines are historical runs (SIFT/T2I September 12, LAION September 14), with matching base/query hashes; they were not rerun in this experiment.

|Dataset|Ours batched build (s)|CAGRA historical (s)|GGNN historical (s)|
|---|---:|---:|---:|
|LAION|42.392|24.936|98.838|
|SIFT|9.457|25.462|13.913|
|T2I|15.370|26.302|39.402|

## Query regression details

|Dataset|Backend|Batch|Changed Recall points|Worst Recall delta|Median QPS ratio|Minimum QPS ratio|
|---|---|---:|---:|---:|---:|---:|
|LAION|cuda_compatible|1000|0/44|+0.000000|1.005|0.997|
|LAION|cuda_compatible|10000|0/44|+0.000000|0.996|0.994|
|LAION|cuda_batched|1000|44/44|-0.002000|1.003|0.988|
|LAION|cuda_batched|10000|44/44|-0.000610|0.987|0.972|
|SIFT|cuda_compatible|1000|0/25|+0.000000|1.004|0.989|
|SIFT|cuda_compatible|10000|0/25|+0.000000|1.004|0.978|
|SIFT|cuda_batched|1000|23/25|-0.002600|1.001|0.986|
|SIFT|cuda_batched|10000|25/25|+0.000710|0.997|0.981|
|T2I|cuda_compatible|1000|0/25|+0.000000|1.089|1.000|
|T2I|cuda_compatible|10000|0/25|+0.000000|1.040|1.001|
|T2I|cuda_batched|1000|23/25|-0.001300|1.085|0.999|
|T2I|cuda_batched|10000|25/25|-0.001250|1.045|1.000|

A bitwise-equal search state is strong evidence that index changes did not change the query inputs. Measured QPS differences still require timing analysis; they are not automatically a pass. The batched path remains experimental if its Recall or query throughput regresses.

Complete pointwise comparisons: `QUERY_COMPARISON.csv`. Raw timings, source hashes and build stages are preserved in each dataset JSON and manual-result subdirectory.
