# P1-B authorized protocol

User explicitly authorizes the P1-A timing protocol and historical RAW reaggregation. No revised performance sweep is introduced.

LAION 990,448×512 base, 10K independent queries; exact Top10 GT, existing native cuVS K2000 and P0.6b transform/codes/scales. Configuration 128D10b+128D8b+256D7b, 2 FP16 beta arrays, actual storage <=518.810546875MiB. Main top_c32/R256/local32; supplementary top_c32/R128/local32.

Sweep top_c 4/8/16/24/32/48/64/96/128/256/512/1024/2000 at R256/local32. Fewer than R local candidates are padded invalid. GPU FP32 query to GPU original Top10 IDs including rotation, L2 coarse selection, routing, scan, merge/rerank, ID mapping. Exclude build/JIT/initial transfer/I/O. Each direction 2 warmups then 3 groups of 3 calls with synchronization; median of six per-call group means. Baselines unchanged historical fixed-partition LAION RAW, batch10000, median reaggregation. No polished data.

First audit beta_delta, then direct beta cancellation, then both query/head FP16-rounding correction. Use correction for timing only if delta recall differs from offline0.95833 by >0.02pp. Resident unchanged. No expanded FP16 persistent head. Standalone expanded-head Stage1 diagnostic runs AFTER all formal QPS, on identical prepared queries/routes; quantifies combined decode/traffic/cache difference, not isolated instruction cost.

Detached exclusive V100 worker. Recheck before admission and monitor once/second; any foreign compute PID stops only our child. TF32 and FP16 reduced accumulation disabled. All old code/results hash-protected. Only new task paths and PROJECT_MEMORY are committed. PNG-only strict Pareto without interpolation. Never relaunch completed historical experiments.
