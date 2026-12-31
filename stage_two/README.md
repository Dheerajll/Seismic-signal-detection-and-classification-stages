# Stage 2 — Synthetic screening and KKN detector development

## Purpose and status

Stage 2 compares three-component detector methods A, B, and C, first on a synthetic screening set and then through synthetic signal injections into a real KKN day. The current owner-accepted settings are a working one-day baseline, not a final detector release or cross-block performance result. Current settings are in `outputs/detector_tests/injection_recovery/20210112_sta_duration_tuning/20261230T124040Z/working_detector_config.json`.

## Dependencies and inputs

- Stage 0: sibling `../stage_zero/response/cal_block_1/kkn_20210112.mseed`, `kkn_all_response_epochs.xml`, and consolidated coverage/block table.
- Stage 1: sibling `../stage_one/scripts/time_protection.py` and `guarded_waveform_loader.py` via `recording_preparation.py`.
- Synthetic dataset: `synthetic_screening_v2/metadata/` and `synthetic_screening_v2/waveforms/` (48 three-component records, including paired clean/noise inputs for 24 event records).
- Python dependencies: NumPy, SciPy, Matplotlib, ObsPy.

## Execution order

Run commands from `stage_two/` unless a command explicitly uses a path.

1. `python3 generate_dataset.py --full` regenerates the deterministic synthetic screening inputs under `synthetic_screening_v2/`. This overwrites same-named data; preserve the included snapshot if you need to compare it.
2. `python3 validate_synthetic_dataset.py` validates structure, timing, values, event/noise reconstruction, and SNR, and creates a validation report and representative waveform/spectrogram plots under `synthetic_screening_v2/reports/`.
3. `python3 scripts/screen_detector_settings.py --data synthetic_screening_v2 --out outputs/screening_results_run1` runs the fixed synthetic grid and writes `outputs/screening_results_run1/screening_summary.csv`. The destination must not already exist. Choose a fresh run suffix for each reproduction.
4. `python3 scripts/build_synthetic_shortlist.py --screening-csv outputs/screening_results_run1/screening_summary.csv --output outputs/detector_tests/synthetic_screening_top5_per_method.csv` creates the shortlist from that run. Its recall/noise ranking calculations are unchanged; the input/output path arguments were added for reproducible reruns.
5. `python3 scripts/recording_preparation.py` prepares the default 2021-01-12 UTC KKN day (480 s padding) and writes corrected/prepared recording artifacts under `outputs/recording_preparation/`.
6. `python3 scripts/run_paired_local_injection_grid.py` runs the full 81-setting paired injection comparison and writes settings, trial details, candidate catalogue, summary, and the tradeoff plot under `outputs/detector_tests/injection_recovery/20210112_all_methods_local_grid/`. It takes about 15+ minutes in the current environment; use a new output path with `--output-dir` to preserve earlier results. For workflow smoke testing only, `--max-settings 1` runs one setting across all templates/SNRs and is not a tuning result.
7. Optional result reproduction/review scripts: `scripts/run_single_day_injection_recovery.py`, `scripts/analyze_duration_recovery_all_settings.py`, `scripts/review_injection_duration_coverage.py`, `scripts/compare_injected_candidates_30s_gap.py`, and the three `scripts/visualize_*.py` files. These analyze or plot prior Stage 2 runs; they do not define a final setting. Some are fixed to existing run paths, so their generated outputs are run-specific.

## Key artifacts

- `synthetic_screening_v2/screening_results_v1/`: saved screening results and summary.
- `outputs/detector_tests/injection_recovery/20210112_all_methods_local_grid/`: paired injection evidence, duration-coverage results, and plots.
- `outputs/detector_tests/injection_recovery/20210112_sta_duration_tuning/20261230T124040Z/`: latest owner-run STA sweep and working detector config.
- `outputs/detector_tests/`: retained historical evidence and previously generated plots from the owner-run tuning/review scripts.

## Interpretation boundary

The current results show strong event-window hit rates but incomplete tail-duration coverage. Lowering OFF made candidates merge/occupy nearly the whole day at very small candidate counts, so those settings are not valid duration recovery. The current baseline uses A STA/LTA 3.5/65 s, ON/OFF 2.990/0.48859; B 4.5/50 s, 2.530/0.66334; C 2.5/50 s, 4.485/0.63929; all use 0.5–4 Hz and a 60 s merge gap. These are working settings for continued experiments only.

The migration smoke run is saved under `outputs/detector_tests/injection_recovery/migration_smoke_one_setting/`; it tested one setting and is not a scientific comparison. The saved test-script folder from the original project is intentionally excluded. Current experiments can be extended from the retained core workflows, but the one-off threshold/STA/LTA diagnostic sweeps and plot-only reviews were not presented as a single authoritative runnable release. A future slow-updating LTA experiment is planned but not implemented here.
