# Stage 1 — Instrument correction feasibility

## Purpose and status

Stage 1 tested whether NK.KKN recordings can be response-corrected to ground velocity for later detector work. The owner approved scoped Stage 1 closure under D-018. Filter C remains a provisional correction configuration; long-term instrument stability and scientific suitability for SC/EQ/NO remain unverified.

The report in `outputs/stage_one_report.md` is retained as the historical pilot report. Its final “owner decision pending” text predates D-018 and is superseded by that owner decision.

## Flow

```mermaid
flowchart TD
    A[Stage 0 KKN MiniSEED + StationXML] --> B[Time-window protection check]
    B --> C[Guarded calibration-window loader]
    C --> D[Remove response: velocity, Filter C]
    D --> E[Check metadata, finite values, edges, and PSD]
    E --> F[Save pilot MiniSEED and provenance]
    F --> G[Read-back and exact reproducibility checks]
    G --> H[Scoped feasibility evidence handed to Stage 2]
```

## Provisional configuration

`config/correction_config.json` records NK.KKN, BHZ/BHN/BHE, 50 Hz, velocity in m/s, pre-filter corners `[0.005, 0.02, 15, 20]` Hz, no water level, zero-mean and taper enabled, and FLOAT64 MiniSEED. The configuration is provisional and has not been centralized across every historical pilot script.

## Key files

- `scripts/test_time_protection.py` — block definitions and time-window guard used by the guarded loader and Stage 2 preparation.
- `scripts/guarded_waveform_loader.py` — guarded calibration-window reads.
- `scripts/run_correction_pilot.py`, `scripts/run_extended_pilot.py` — pilot workflows.
- `scripts/check_filter_c_dates.py`, `scripts/check_edge_sensitivity.py`, `scripts/check_pilot_reproducibility.py`, `scripts/test_guarded_waveform_loader.py`, `scripts/test_corrected_readback.py` — pilot checks.
- `outputs/pilot_readback/` — saved corrected pilot and provenance.
- `outputs/manifest.tsv`, `outputs/stage_one_report.md`, and `outputs/figures/` — Stage 1 evidence.
- `archive/exploratory/` — earlier exploration retained for historical context, not the current workflow.

## Handoff and limits

Stage 2 imports the Stage 1 time guard and uses the correction approach in `scripts/recording_preparation.py`. Stage 1 established feasibility only on sampled calibration windows. It did not validate every response epoch, all days, or real-event classification performance. Report-only and target data remain protected.
