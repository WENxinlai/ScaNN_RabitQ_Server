# SpectraDedup final evidence

SMQ stands for Spectrum-Aware Mixed-Precision Quantization. STPQ remains the historical module and directory name. This pack retains P8.5 Y + V2-R + V5G Gather and the original thresholds. No production registration is needed.

## Replot only

At the repository root, use the TCR environment. This command reads only exported CSVs. It rewrites the generated figures, captions and TeX fragments. Use a scratch copy of the result directory with a fresh EVIDENCE_RUN for read-only archives.

    bash baseline/stpq/final_evidence/run.sh redraw

The default is run_20261227_01. The figure script reads no cache, index, embedding, or label. The seven figures export as PNG and vector PDF. Load booktabs for the tabular fragments. Use a two-column float for the wider tables. In system.tex, N denotes native cuVS individual. Pool denotes the fixed same-partition reference including P itself. In build.tex P and N times have separate marginal medians, P/N uses paired rounds with ready P. In diagnostic.tex the two point columns are C/R and the ratio is P divided by the selected reference.

## On-server verification

    bash baseline/stpq/final_evidence/run.sh cpu

This re-derives summaries from the immutable archives and this run's GPU outputs. It requires the matching P8.5 trial hits and state snapshots and the new temporary per-query hit arrays. For portability, DIAG_HITS.csv also records each new ID-hit count as one hexadecimal digit in original query order. No raw vectors are included. Use the default historical run names and unset inherited experiment overrides. To verify the hashes alone run the following from the repository root.

    cd V100/stpq/final_evidence/run_20261227_01
    /home/lwx/.conda/envs/TCR/bin/python -c 'import hashlib,json,pathlib; a=json.load(open("AUDIT.json")); assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for p,h in a["artifacts"].items())'

## Measurement procedure

Only for an independently authorized reproduction on the original host with its archived states, original P8.5 affinity, raw input files and at most two free V100s. Use a fresh run identifier. Copy the protocol only at initialization. The runner resumes completed checkpoints. Avoid restarting a partially completed timing group in a different environment. Investigate exceptions before any restart. Never repeat a rejected choice. No automatic search or reconfiguration follows completion.

    export EVIDENCE_RUN=run_YYYYMMDD_02
    a=baseline/stpq/final_evidence
    b=V100/stpq/final_evidence/$EVIDENCE_RUN
    mkdir "$b" && cp "$a/PROTOCOL.md" "$b/" && bash "$a/run.sh" register
    bash "$a/run.sh" runner

The raw run is sealed independently of paper analysis. The report narrative and acceptance assertions document the original run only. Recompute numerical tables for a new run with the offline and analyze commands and review any changed outcomes before citing. Workers record timing, device IDs and exit status under each dataset. The historical LAION_S100 directory key in the new C worker denotes GPU affinity and model fold only. Its source is the original-order image task. The ANN datasets use three separate random splits.
