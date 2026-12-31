# Stage 1 — Instrument correction feasibility

## Purpose and status

Stage 1 checks guarded response removal from recorded counts to ground velocity (m/s) for selected NK.KKN calibration windows. Filter C, `[0.005, 0.02, 15, 20]` Hz, remains provisional. Evidence supports only the sampled pilot windows; instrument stability and SC/EQ/NO classification suitability are not established.

## Inputs and dependencies

Stage 0 must be present as sibling `../stage_zero/`. Required items are `stage_zero/outputs/joint_checks/current/consolidated/blocks_summary.csv`, `stage_zero/response/kkn_all_response_epochs.xml`, and `stage_zero/response/cal_block_7/kkn_20201207.mseed`. `config/correction_config.json` records the correction parameters. The guard implementation is `scripts/time_protection.py`; waveform reads pass through `scripts/guarded_waveform_loader.py`.

## Exact execution order

Run from `stage_one/`:

1. `python3 scripts/reproduce_filter_c_pilot.py` — corrects the 2020-12-07 00:00–00:30 BHZ calibration window, saves FLOAT64 MiniSEED and provenance under `outputs/pilot_readback/`, and checks read-back equality. It refuses to overwrite existing files.
2. `python3 scripts/generate_filter_c_pilot_artifacts.py` — checks the saved pilot and creates the historical raw/corrected waveform and PSD figure plus `outputs/manifest.tsv`. It also refuses to overwrite existing artifacts.
3. `python3 scripts/verify_filter_c_pilot.py` — regenerates the correction in memory and compares it to the saved trace.

Existing result files are in `outputs/pilot_readback/`, `outputs/figures/`, and `outputs/stage_one_report.md`. The report is a historical pilot report and contains status wording that predates later project decisions; use this README and the separate project memory for current scope.

## Handoff and limits

Stage 2 imports the guarded loader and time-window protection and uses the same Stage 0 response inventory. The Stage 1 pilot establishes feasibility for the tested windows only; it is not a full archive correction run.
