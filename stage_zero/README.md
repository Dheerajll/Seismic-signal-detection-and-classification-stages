# Stage 0 — Data and access evidence

## Purpose and status

Stage 0 records what KKN data and response metadata were found, what files were retrieved, and where simultaneous three-component coverage is present. The owner approved scoped Gate 0 closure under D-012. The block inventory remains provisional: the selected calibration and report-only blocks have header-based checks, while complete continuous archive coverage and full 2026 coverage remain unverified.

## Flow

```mermaid
flowchart TD
    A[Select block/date requests] --> B[Probe and retrieve MiniSEED / StationXML]
    B --> C[Save source paths, hashes, and metadata]
    C --> D[Inspect MiniSEED headers by channel]
    D --> E[Calculate per-channel and joint 3C coverage and gaps]
    E --> F[Consolidate block summaries]
    F --> G[Build Stage 0 evidence package]
    G --> H[Stage 1: guarded response-correction feasibility]
```

## Important inputs and outputs

- `response/` contains the saved calibration and report-only MiniSEED, coverage-probe results, and KKN StationXML. These are source data and evidence; preserve them. Report-only data stays protected from tuning.
- `response/report_only_block_3/` and `response/report_only_block_8/` are the replacement copies for the 2023-08 and 2025-02 report-only blocks. The older copies were preserved at `archive/replaced_report_only_blocks/report_only_block_3_superseded/` and `report_only_block_8_superseded/`. `archive/replaced_report_only_blocks/replacement_manifest.csv` records SHA-256 hashes for the promoted 28 MiniSEED files.
- `joint_batch.csv` lists a historical batch request set.
- `outputs/` contains coverage, gaps, response epoch checks, source/response records, and per-block joint coverage checks.
- `stage_zero_artifacts/` is a packaged snapshot of selected Stage 0 evidence. Its README and evaluation-scope text describe the package when it was assembled; newer project decisions are recorded in project memory.

## Script roles

The Stage 0 Python scripts are in this folder's root:

- Retrieval and access: `kkn_coverage_probe.py`, `download_waveforms.py`, `kkn_response_check.py`, `kkn_response_reading.py`.
- Coverage and response checks: `export_joint_block.py`, `joint_usable_time.py`, `run_joint_batch.py`, `consolidate_joint.py`, `build_coverage.py`, `check_response_epochs.py`, `compare_response_functions.py`.
- Evidence assembly: `build_manifest.py`, `build_sources.py`, `build_responses.py`, `add_metadata_manifest.py`, `build_data_facts.py`, and `stage_zero_artifacts/evidence/build_stage_zero_package.py`.
- `test_time_protection.py` supplies time-window guard logic used downstream.

## Reproducibility note

The current `run_joint_batch.py` expects 16 rows in `joint_batch.csv`, while `consolidate_joint.py` expects nine calibration and nine report-only block folders. The existing output has those 18 folders. Treat the batch runner as historical until its input list and existing outputs are reconciled; it also refuses to overwrite an existing block folder.

## Downstream handoff

Stage 1 uses the KKN response metadata and only approved calibration waveforms through its time-protection guard. Stage 2 uses the guarded loader and Stage 1 correction settings. Stage 0 coverage is header-based and does not certify waveform quality or response stability.

## Archive guide

`archive/` holds superseded or historical material. The two superseded report-only block folders are retained for provenance and are not the canonical block inputs. Coverage probes remain under `response/` because they are the direct data-availability evidence.
