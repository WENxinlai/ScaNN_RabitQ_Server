# Ours vs. Hitcher: equal `nlist=2000` formal run

Date: 2026-10-30. The user approved a fresh T2I, LAION, and SIFT comparison on one idle V100, with three formal measurements summarized by their median. This protocol uses the host-to-host timing scope in `V100/similarity_join_analysis/Similarity_Join_Evaluation_Plan.md` and the user's screenshot.

## Workload and quality

- Each dataset has 1M normalized FP32 base vectors and an independent query set. Use the first 1,000 and first 10,000 queries from the established query file. All methods use the same cosine exact ground truth and return top-10 IDs and scores.
- Both methods use 2,000 IVF clusters. This equalizes the cluster count. Their centroid learning and search algorithms remain different: Ours uses the accepted anisotropic partition; Hitcher uses its paper's FP32 IVF-Flat training and cluster-centric CPU/GPU search. Equal `nlist` does not mean equal partitions.
- Ours uses the accepted backend and `histogram` task routing, with context only where accepted, and scans every historical `top_c` setting from the 2026-10-11 full-budget records.
- Hitcher uses the Zenodo Init Release already integrated in `baseline/hitcher_adapter/`, with output-completion patch disclosed, FP32 normalized vectors with L2 ranking (equivalent to cosine ranking), 100K training rows sampled with seed 100, 20 training iterations, and `nprobe` in `[1,2,4,8,16,32,64,128,256,512,1024,1536,2000]`.
- Query correctness records Recall@10, invalid/duplicate ID counts, output ID/score hashes, and an independent FP64 check that Hitcher's returned L2 scores match the returned original vectors. All selected search results are evaluated against the same exact cosine GT.

## Timing

- One physical V100 is selected after a live idle check. T2I, LAION, and SIFT run serially; Ours and Hitcher also run serially per dataset. Hitcher is allowed 24 CPU cores, with its configured 16 CPU workers, to preserve the CPU/GPU collaboration path.
- Query timing begins when the prepared host query batch is submitted and ends when the complete top-10 IDs and scores are available in host memory. It includes query transfer where the method transfers data, preprocessing, task formation, candidate scanning, local top-10, global merge, result transfer, and synchronization. File reads, normalization, exact-GT evaluation, output file writes, and index construction are excluded. Ours uses a prepared pinned host query buffer; its preparation time is recorded separately.
- Each search configuration receives two warmups and three formal trials. QPS is `batch_size / median(formal_seconds)`. All three formal times, Recall values, output hashes, and GPU monitoring samples are retained.
- Index preparation is measured separately with three fresh builds; the median and all three values are reported. Ours build timing includes full base H2D, clustering, quantization, layout, and accepted static `QueryIndexContext` preparation. Hitcher build timing includes IVF training, base assignment, cluster layout, and index/cluster serialization; source-file reading is recorded outside its build boundary. Query time never includes build or index loading.
- Dataset fbin generation and pinned host query preparation are setup costs and are reported separately. They are excluded from the search QPS as specified by the approved protocol.

## Accepted Ours query configuration

| Dataset | Batch | Scan backend | Routing | Static context |
|---|---:|---|---|---|
| T2I | 1,000 / 10,000 | `scan_v6_q32_alias` | histogram | no |
| LAION | 1,000 | `scan_v7_q32_prefetch` | histogram | yes |
| LAION | 10,000 | `scan_v7_q32_prefetch` | histogram | no |
| SIFT | 1,000 | `scan_v9_q32_t64` | histogram | yes |
| SIFT | 10,000 | `scan_v8_q64_prefetch` | histogram | yes |

## Run and outputs

```bash
bash baseline/hitcher_adapter/run_equal_nlist.sh 0
```

The runner refuses existing result files. Prepared inputs and persistent Hitcher indexes live in the ignored `.cache/hitcher_equal_nlist_20261030/`. Formal results, logs, repeated raw outputs, provenance, report, and PNG-only plot go to `V100/similarity_join_analysis/20261030_equal_nlist_2000/`. The historical T2I nlist-1000 experiment remains unchanged.

## Completed result (2026-10-30)

- All three datasets completed at `nlist=2000`: Ours has 50 points each on T2I and SIFT (25 historical `top_c` settings × 2 batches) and 88 points on LAION (44 settings × 2 batches); Hitcher has 26 points per dataset (13 `nprobe` values × 2 batches). Both use 3 formal trials per point and report median QPS. Each method also has 3 fresh index builds per dataset.
- The complete result, build comparison, recall-threshold tables, correctness audit, and limitations are in `V100/similarity_join_analysis/20261030_equal_nlist_2000/REPORT.md`. The six-panel host-to-host plot is `QPS_RECALL_OURS_HITCHER_EQUAL_NLIST.png`; all points, including invalid ones, are in `ALL_POINTS.csv`.
- At the fastest measured point meeting Recall@10 ≥0.95, Ours has higher QPS in all six dataset/batch settings. The observed ratio is 41.5×–243.0× under this threshold-selection rule. LAION's Hitcher sweep jumps from Recall≈0.918 at `nprobe=512` to Recall≈0.991 at `nprobe=1024`; its threshold comparison therefore is not an equal-recall pair. See the report for actual recalls and the more cautious interpretation.
- Ours/Hitcher median fresh-build times were T2I 10.97/42.82 s, LAION 24.56/53.67 s, and SIFT 9.88/45.11 s. Ours's highest measured Recall was .9855–.9890 depending on dataset/batch; Hitcher reached .9993–1.0000 at high `nprobe`, with substantially lower QPS there.
- LAION Hitcher `nprobe=1` returns some invalid (`-1`) and duplicate IDs. The two affected points remain in raw CSV/JSON with `valid=false`, and are excluded from the figure and threshold summaries. A first SIFT Hitcher attempt detected transient GPU competition; it is preserved as failed, while the entire SIFT grid was rerun on the same idle GPU and completed without competition. The report identifies the selected complete attempt for each dataset.
