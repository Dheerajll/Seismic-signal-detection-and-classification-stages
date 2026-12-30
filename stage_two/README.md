# Stage 2 — Detector screening and KKN tuning

## Purpose and current phase

Stage 2 screens three-component STA/LTA detector methods A, B, and C, then checks synthetic signal recovery against real KKN background. The current phase is one-day injected-signal development on 2021-01-12. The owner-selected 30-second merge gap is a working tuning value, not a final validated setting. The next comparison varies ON/OFF thresholds at 0 and 6 dB before broader tuning.

## Flow

```mermaid
flowchart TD
    A[Generate 48 synthetic EQ / SC / noise records] --> B[Validate waveforms and metadata]
    B --> C[Screen settings on synthetic data]
    C --> D[Build shortlist]
    E[Stage 0 waveform + Stage 1 time guard / response settings] --> F[Prepare one KKN UTC day with 480 s padding]
    D --> G[Inject templates into prepared KKN background]
    F --> G
    G --> H[Run A / B / C detector settings]
    H --> I[Review hits, duration coverage, candidates, and split gaps]
    I --> J[Adjust ON/OFF; then tune around best settings]
    J --> K[Later approved calibration and frozen evaluation]
```

## Core scripts and inputs

- `generate_dataset.py`, `validate_dataset.py`, `synthetic_screening_v2/metadata/`, and `synthetic_screening_v2/waveforms/` — synthetic dataset generation, metadata, and validation.
- `scripts/candidate_detector.py` — filtering, energy and STA/LTA ratios, trigger intervals, merging, and candidate catalogues.
- `scripts/recording_preparation.py` — guarded daily KKN loading, response correction, padding, and day trimming.
- `scripts/test_paired_local_injection_grid.py` — injection schedule and shared helpers used by current injection and review scripts.
- `scripts/build_synthetic_shortlist.py`, `scripts/test_shortlist_on_kkn_day.py`, and `scripts/test_injection_recovery_on_kkn_day.py` — screening shortlist and early KKN sensitivity checks.
- `scripts/analyze_duration_recovery_all_settings.py`, `scripts/review_method_c_event_durations.py`, `scripts/review_injection_candidate_gaps.py`, and `scripts/summarize_candidate_gaps.py` — duration and candidate-gap analysis.
- `scripts/compare_injected_candidates_30s_gap.py` — current injected-only A/B/C candidate-boundary comparison.
- `scripts/build_regional_catalogue.py` and `scripts/build_catalogue_inventory.py` — metadata-only event inventory work.
- `archive/` — earlier detector benchmarks and pilots retained as history.

## Current working settings

All methods use 0.5–4 Hz and a 30 s merge gap. Method A uses STA/LTA 1.5/60 s and ON/OFF 2.990/1.6965; B uses 2.5/45 s and 2.530/1.5355; C uses 2.5/45 s and 4.485/2.21975. The current plan is to vary ON/OFF first while holding other values fixed, inspect duration recovery and event-window detections, then continue tuning around the best results. These settings and the plan are recorded in project memory D-043, D-044, and E-053.

## Output locations and interpretation

- Detector results belong under `outputs/detector_tests/`.
- Injection-grid evidence is in `outputs/detector_tests/injection_recovery/20210112_all_methods_local_grid/`.
- Candidate gap evidence is in `outputs/detector_tests/injection_recovery/candidate_gap_review/`.
- Recording-preparation figures are in `outputs/recording_preparation/`.
- Metadata catalogue runs are in `outputs/regional_catalogue/` and the inventory table is `stage2_catalogue_inventory.csv`.
- Older synthetic-stress experiments are preserved under `archive/synthetic_stress_runs/`; they are historical comparisons, not current detector-calibration results.

Keep prior CSVs, plots, and scripts that support the recorded decisions or reproduce completed tests. Candidate starts/hour are not confirmed false-alarm rates. Injection recovery only supports claims about the tested templates and SNRs. The one-day results do not establish performance across the nine calibration blocks; report-only blocks remain held out.
