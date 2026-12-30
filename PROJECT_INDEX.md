# Project stages index

This folder is the staged research record for the NK.KKN slope-collapse detector. Start with the stage README for scope, methods, evidence, limits, and handoff.

```mermaid
flowchart LR
    S0[Stage 0: access, response metadata, coverage] --> S1[Stage 1: guarded correction feasibility]
    S1 --> S2[Stage 2: synthetic screening and KKN detector tuning]
    S2 --> NEXT[Future stage: approved cross-block calibration and frozen evaluation]
```

## Canonical locations

| Stage | Read first | Current source / evidence |
|---|---|---|
| 0 | [`stage_zero/README.md`](stage_zero/README.md) | `stage_zero/response/` has the nine calibration and nine report-only blocks plus StationXML and coverage probes. `stage_zero/outputs/` has concise coverage, gap, response, and source summaries. |
| 1 | [`stage_one/README.md`](stage_one/README.md) | `stage_one/config/`, guarded loader and pilot scripts in `stage_one/scripts/`, and scoped pilot evidence in `stage_one/outputs/`. |
| 2 | [`stage_two/README.md`](stage_two/README.md) | Current detector/preparation code in `stage_two/scripts/`; synthetic assets in `stage_two/synthetic_screening_v2/`; detector evidence in `stage_two/outputs/detector_tests/`. |

## Curation rules

- Keep source waveforms, StationXML, held-out report-only recordings, scoped feasibility evidence, and current detector-development evidence in their canonical stage paths.
- `archive/` is for superseded or historical material. Do not use archived report-only replacements as the active input; see the Stage 0 replacement manifest.
- Stage 2 is still one-day development on 2021-01-12. Its settings and results are not cross-block validation or final performance claims.
- Project memory governs approvals, seasonal block allocation, method limits, and current tuning settings. The stage READMEs explain how those decisions map onto files here.
