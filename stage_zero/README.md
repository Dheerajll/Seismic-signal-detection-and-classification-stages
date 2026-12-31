# Stage 0 — Data access and coverage evidence

## Purpose

Stage 0 records the NK.KKN waveform requests, response metadata, local source files, and simultaneous three-component coverage for nine calibration and nine report-only windows. It is a data/provenance stage. The CSV coverage is header-based; it does not certify waveform quality.

## Inputs

- `response/cal_block_1/` through `cal_block_9/`: 14 daily MiniSEED files per calibration block.
- `response/report_only_block_1/` through `report_only_block_9/`: 14 daily MiniSEED files per report-only block. Report-only files remain held out from tuning.
- `response/kkn_all_response_epochs.xml` and `response/kkn_stage0_response.xml`: saved response metadata. `inputs/joint_batch.csv` is the reconciled 18-block map. `inputs/joint_batch_legacy_16.csv` preserves the old 16-entry plan for provenance only; do not run it.
- `response/coverage_probe_*/`: saved service-probe records used by the existing manifest.

The clean project includes the canonical current blocks, not superseded copies under the source archive.

## Execution order and scripts

Run commands from `stage_zero/`. The canonical order for current coverage is:

1. `python3 scripts/run_joint_batch.py` — validates that `inputs/joint_batch.csv` has exactly 18 blocks (9 calibration and 9 report-only), each pattern matches 14 daily files, and exports headers into a new `outputs/joint_checks/current/` folder. It refuses to reuse an existing output root. For a fresh rerun, pass a new suffix, for example `--output-root outputs/joint_checks/current_rerun_1`.
2. `python3 scripts/consolidate_joint.py` — verifies all 18 exports and writes `outputs/joint_checks/current/consolidated/blocks_summary.csv` and `partition_summary.csv`. For the example rerun, pass `--root outputs/joint_checks/current_rerun_1 --output outputs/joint_checks/current_rerun_1/consolidated`.
3. Run `python3 scripts/build_manifest.py`, `python3 scripts/build_coverage.py`, `python3 scripts/build_sources.py`, `python3 scripts/build_responses.py`, `python3 scripts/check_response_epochs.py`, `python3 scripts/compare_response_functions.py`, and `python3 scripts/build_data_facts.py` as needed for the supplementary Stage 0 provenance summaries. `scripts/add_metadata_manifest.py` appends metadata for source files to the manifest. These older report builders have their own existing-output guards and expect their documented prerequisite files.

For acquisition from scratch, `scripts/kkn_coverage_probe.py` probes availability and `scripts/download_waveforms.py` retrieves files from EarthScope. These require network access and their command-line/configuration details should be reviewed before a new acquisition. The included data make network access unnecessary for the downstream stages.

The old 16-row plan is preserved as `inputs/joint_batch_legacy_16.csv`; pre-migration joint outputs remain historical evidence. They are not the current coverage source. The canonical current summaries live under `outputs/joint_checks/current/`; downstream time guards read its `consolidated/blocks_summary.csv`.

## Outputs

- `outputs/manifest.tsv`, `coverage.csv`, `gaps.csv`, `sources.tsv`, `responses.json`, `response_epoch_checks.csv`, `response_function_comparison.csv`, and `data_facts.md`.
- `outputs/joint_checks/`: per-block coverage, gap, and provenance files plus consolidated summaries.
- `stage_zero_artifacts/`: saved evidence package and its checksums.

Scripts that create files exclusively or refuse to overwrite existing folders require a fresh output location for a rerun. Preserve the included historical evidence before regenerating.

## Handoff

Stage 1 uses the response inventory, calibration-window source files, and consolidated block table for its time guard. Stage 2 uses the same Stage 0 KKN data and response inventory via Stage 1's guard/correction workflow. Stage 0 does not authorize Stage 2 tuning on report-only data.
