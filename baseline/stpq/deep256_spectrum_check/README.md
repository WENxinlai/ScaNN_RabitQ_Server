# Paper-linked DEEP-256 dataset and spectral audit

This is a data/spectrum-only study. No retrieval, quantization RMSE or QPS is
authorized or performed. Historical DEEP-96 remains a distinct dataset.

From `/home/lwx`, using the TCR Python interpreter:

```
python -m baseline.stpq.deep256_spectrum_check.prepare
# Set CUDA_VISIBLE_DEVICES to a currently idle V100 UUID before this command.
python -m baseline.stpq.deep256_spectrum_check.study
python -m baseline.stpq.deep256_spectrum_check.report
# Run audit after the study process has exited and released its GPU.
python -m baseline.stpq.deep256_spectrum_check.audit
```

The first run creates an immutable base-only spectral protocol. Existing
finished datasets are skipped only after source hash verification. Large
downloads and diagnostic sample partitions stay in the independent `.cache`
directory. Use a new run directory for a changed protocol.

`study --existing-only` prepares four already available base datasets while
the new DEEP-256 archive downloads. The later complete run adds DEEP-256 and
does not recompute valid completed spectra. Source covariance, normalized
covariance, and centered/uncentered residual spectra are reported separately.

Query and GT files are inventoried as supplied, but never loaded numerically
by the spectrum worker. SAQ's DBpedia/OpenAI embeddings and the project's
ArXiv/OpenAI embeddings are explicitly distinguished.

The initial slow download was resumed with four validated HTTP byte ranges.
The assembled archive passed gzip CRC validation and all member hashes were
recorded. Original transfer logs and HTTP headers are retained verbatim;
the headers contain standard HTTP CRLF endings and a final empty line, which
produce expected `git diff --check` whitespace notices. Code, reports, JSON
and CSV pass the whitespace check separately.
