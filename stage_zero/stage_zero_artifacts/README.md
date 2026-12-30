# Stage 0 artifact package

Status: provisional, Gate 0 open. No raw files were moved or deleted.

Original evidence root: /Users/dheeraj/Major project/Project stages/stage_zero

All local_path and log_path fields in manifests are relative to that root. The original probe manifest is preserved in evidence/. The combined manifest includes historical probes and selected daily requests; it is not a continuous archive census. Historical probe hashes were copied, not rechecked. Selected waveform and XML hashes were checked against saved records while building this package. Hash checks do not validate waveform quality.

coverage.csv and gaps.csv retain the original probe-level evidence. joint_coverage.csv and joint_gaps.csv contain selected-block header-based results. blocks_summary.csv and partition_summary.csv consolidate those results. Joint provenance and original request manifest are in evidence/. The raw MiniSEED, StationXML, logs and scripts remain in the original root.

Response checks compare metadata and sampled functions, not physical instrument stability. Source candidates and dates remain provisional. No target waveforms were decoded or fetched during package assembly.
