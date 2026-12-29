# SpectraDedup P9

Run from `/home/lwx` on main. This is a fixed-partition microbenchmark. The P8.5 SMQ implementation and data are read-only. See the run directory for PROTOCOL.md, DEVICE.md, LOCK.json, METHOD.md, BASELINE_AUDIT.md and REPORT.md.

## Recheck a completed run

The first command checks every archived file. The second redraws the six PNG/PDF pairs and LaTeX fragment from the CSV tables and lock without starting a GPU job. Use the archived TCR environment for byte-identical figures.

```bash
b=V100/stpq/p9_quant_baselines/run_20261228_01
a=baseline/stpq/p9_quant_baselines
(cd "$b" && sha256sum -c SHA256SUMS)
bash "$a/run.sh" paper
```

For a new summary from the individual JSON records, run `bash "$a/run.sh" archive`. To cross-check the original external arrays and regenerate the source manifest and checksums, follow with `bash "$a/run.sh" verify` on the measurement host. This requires the exact original input bundles, source trees and binaries in the manifest. The optional preprocessing cross-check is `bash "$a/run.sh" verify mrq` before the final verification. The published archive includes its result.

## Resume an incomplete measurement

Use an isolated run with the matching lock and protocol. Keep all valid per-trial JSON files. Never delete checkpoints or relock a published run. The scripts target run_20261228_01 and the existing P8.5 seed100 state at `/tmp/lwx_p85_20261227_01/<dataset>/P_1.npz`. An absent original snapshot is a blocker. A new clustering with the same seed cannot substitute for it. The host also needs the original base, query and GT mappings, TCR, the exact local GPU modules in SOURCE_MANIFEST.csv, system Eigen, AVX-512, GCC, OpenMP and numactl.

```bash
a=baseline/stpq/p9_quant_baselines
# Only if third-party dependencies need provisioning in /tmp/lwx_p9_20261228_01
bash "$a/setup.sh"
# Use only the reserved idle device. The guard stops on competing processes.
P9_DEVICE=7 bash "$a/resume.sh"
```

The compressed codes, vendor checkouts, generated header, shared libraries, DBpedia CPU memmap and paired reference arrays stay outside Git. The resume wrapper runs the GPU jobs before the CPU jobs. Stages can be resumed separately with the gpu and cpu arguments. A complete published run needs only the offline checks above. No QPS measurement or tuning is part of this workflow.
