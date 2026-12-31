# Migration report

## Scope and source map

The active copy at `/Users/dheeraj/Major project/Project stages/` was migrated from the prior three-root tree. The owner moved the former tree to a backup location that has not been recorded. This directory is now the canonical working copy. No `stage_three/` exists in the inspected tree. The project notes call the existing roots Stage 0, Stage 1, and Stage 2; Stage 2 remains one-day detector development rather than a completed cross-block validation.

The clean tree keeps canonical Stage 0 calibration and report-only blocks, saved StationXML and evidence; Stage 1's config, final Filter C pilot artifacts and the guard/correction scripts; and Stage 2's synthetic inputs, current detector/preparation/injection workflows and all already saved outputs. Historical outputs were retained as evidence, including some whose exact script/run provenance is unresolved. Superseded raw report-only copies and `archive/` directories were not copied. Stage 0 current coverage was regenerated and verified as reported below; the other saved outputs were retained.

## Final top-level structure

```text
Project stages/ (active working copy)
├── README.md
├── REQUIREMENTS.txt
├── MIGRATION_REPORT.md
├── migration_manifest.csv
├── stage_zero/
│   ├── README.md
│   ├── scripts/
│   ├── inputs/joint_batch.csv + joint_batch_legacy_16.csv
│   ├── response/ (18 canonical blocks + response metadata/probes)
│   ├── outputs/
│   └── stage_zero_artifacts/
├── stage_one/
│   ├── README.md
│   ├── config/
│   ├── scripts/
│   └── outputs/
└── stage_two/
    ├── README.md
    ├── generate_dataset.py
    ├── validate_synthetic_dataset.py
    ├── synthetic_screening_v2/
    ├── scripts/
    ├── outputs/
    └── stage2_catalogue_inventory.csv
```

## Retained and renamed scripts

- Stage 0: `build_manifest.py`, `add_metadata_manifest.py`, `build_coverage.py`, `build_sources.py`, `build_responses.py`, `check_response_epochs.py`, `compare_response_functions.py`, `build_data_facts.py`, `export_joint_block.py`, `consolidate_joint.py`, `joint_usable_time.py`, `kkn_coverage_probe.py`, and `download_waveforms.py`. These preserve current evidence generation, coverage exports, and source acquisition.
- Stage 1: `guarded_waveform_loader.py`; `test_time_protection.py` -> `time_protection.py`; `test_corrected_readback.py` -> `reproduce_filter_c_pilot.py`; `organize_pilot_artifacts.py` -> `generate_filter_c_pilot_artifacts.py`; `check_pilot_reproducibility.py` -> `verify_filter_c_pilot.py`. Imports were updated to the descriptive guard name.
- Stage 2: retained `candidate_detector.py`, `screen_detector_settings.py`, `build_synthetic_shortlist.py`, `recording_preparation.py`, `analyze_duration_recovery_all_settings.py`, `review_injection_duration_coverage.py`, `compare_injected_candidates_30s_gap.py`, `review_detector_candidates.py`, and the three waveform/interval visualizers. Renamed `test_paired_local_injection_grid.py` -> `run_paired_local_injection_grid.py`, and `test_injection_recovery_on_kkn_day.py` -> `run_single_day_injection_recovery.py`; dependent imports were updated. `validate_dataset.py` -> `validate_synthetic_dataset.py`. Generator and validator default paths were adjusted to the included `synthetic_screening_v2/` directory without changing waveform generation or validation calculations.

## Excluded script categories

- Old detector benchmarks and prototypes from Stage 2 `archive/`.
- Stage 1 response-checking, exploratory comparison, and standalone diagnostic plotting scripts that do not form the saved Filter C pilot workflow.
- Stage 2 one-off tuning, debugging, diagnostic, occupancy, tail-ratio, and selected-event plot scripts under `test_scripts/`; these were exploratory, run-specific scripts, not the declared reproducible pipeline.
- The old Stage 0 16-row batch was excluded from the current run path. A clean 18-row batch and validated runner were added from the 18 canonical current data folders; the old CSV is retained as `joint_batch_legacy_16.csv`. Superseded raw block copies and the old Stage 0 archive were excluded.

## Stage dependencies

```text
Stage 0 canonical waveforms + StationXML + block coverage table
                 ↓
Stage 1 time guard + Filter C correction/provenance
                 ↓
Stage 2 guarded day preparation + synthetic template screening
                 ↓
Stage 2 injection recovery + candidate/duration plots
```

The `slope-kb 2` memory base is supplementary context, not a runtime input. It was inspected for status and decision constraints, but was not copied or modified. The project README explains the owner's machine-specific location.

## Verification performed

- Confirmed source root inventory and absence of a separate Stage 3.
- Confirmed that canonical Stage 0 block folders each contain 14 dated MiniSEED files; copied all 18 and both response XML files.
- Copied all existing stage output directories and synthetic screening inputs.
- Checked copied Stage 1 pilot configuration and Stage 2 working detector config against the source files.
- Updated retained imports after renaming; verified no retained references remain to the old guard or paired-grid module names.
- Compiled retained Python source files with Python 3.14.2.

### Verification results

The active shell's system Python had none of NumPy, SciPy, Matplotlib, or ObsPy. The existing project environment was found at `../project-env/.venv` and reports Python 3.14.2, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, and ObsPy 1.5.2. These versions are recorded in `REQUIREMENTS.txt`. A fresh dependency installation on a clean machine was not performed.

- Python compilation passed for the retained source files. Stage 1 guard/loader and Stage 2 detector/preparation/injection modules imported successfully in the owner environment.
- Stage 0 `run_joint_batch.py` validated and exported all 18 current blocks; `consolidate_joint.py` validated all 18 outputs. Current summaries are project-relative under `stage_zero/outputs/joint_checks/current/consolidated/`; downstream guards were updated to read this table.
- Stage 0 `export_joint_block.py` on calibration block 2021-01-11 through 2021-01-24 reproduced 1,209,560 s joint coverage, 40 s missing, 99.996693% available. This is header-based only.
- Stage 1 time-protection suite: 7/7 checks passed. `verify_filter_c_pilot.py` confirmed response hash and timing/sample count; the saved and regenerated pilot samples were exactly equal (maximum difference 0 m/s). The plot artifact script also ran in an isolated temporary copy and generated its figure and manifest. Its PNG was not byte-identical to the saved historical PNG, so plot equivalence is unverified.
- Stage 2 `validate_synthetic_dataset.py` passed all 48 recordings in an isolated temporary copy and generated the validation report and representative plots.
- Stage 2 `screen_detector_settings.py` processed all 48 recordings and saved 3,240 configurations in an isolated output folder. The resulting `screening_summary.csv` was byte-identical to the included saved file (SHA-256 `c71aa428bb4cee3b908e85252aac1e814a5ef64415009e6e25e95f0db3829763`). The new CLI path options for `build_synthetic_shortlist.py` reproduced the included 15-row shortlist byte-for-byte.

The full 81-setting Stage 2 KKN injection run was attempted in an isolated directory and interrupted after 15 minutes while candidate scoring was still running; it did not write an output bundle. A one-setting smoke run completed across 24 templates × 4 SNR levels (96 trials), wrote all five expected artifacts including the tradeoff PNG, and is saved under `stage_two/outputs/detector_tests/injection_recovery/migration_smoke_one_setting/`. It reported 96/96 injected-window hits and 0 new hits for that first A setting; these smoke metrics are not a setting recommendation. Full-grid results and plot regeneration remain unverified. Stage 2 still lacks a frozen complete release sequence.

## Unresolved issues

1. No Stage 3 directory or artifacts were present; only Stage 0, Stage 1, and Stage 2 exist in the inspected project.
2. Stage 2 accepted detector settings are provisional one-day development settings; `screen_detector_settings.py` evaluates a separate synthetic screening grid. Historical Stage 2 outputs include timestamped tuning results not all regenerable from retained scripts.
3. Stage 2 real-event USGS review fetches waveform data online and the raw fetched waveform was not saved in the source tree; it cannot be reproduced fully offline from this migration.
4. Some saved historical output provenance files retain original machine absolute paths; these are provenance text, not executable input paths.
5. A portable fresh environment and full end-to-end Stage 2 injection/plot regeneration were not verified; the full 81-setting run exceeded 15 minutes before completion.
