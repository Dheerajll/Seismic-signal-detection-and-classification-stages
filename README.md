# NK.KKN Slope Collapse Research Pipeline

This `Project stages/` directory is now the active working copy for Stage 0 (data access and coverage evidence), Stage 1 (instrument correction feasibility), and Stage 2 (synthetic screening and one-day detector development). The owner moved the former stage tree elsewhere as a backup; its location is not recorded here. Use only this active copy for future runs unless you explicitly choose to compare with the backup. There is no separate `stage_three/` in this project.

Stage 2 is still a development stage. Its accepted detector settings are a working baseline supported by one day of synthetic injections, not a final cross-block validation. Read [MIGRATION_REPORT.md](MIGRATION_REPORT.md) for the retained/excluded map, verification limits, and unresolved issues.

## Layout

- `stage_zero/` — canonical Stage 0 data and the coverage/source/response evidence.
- `stage_one/` — guarded response correction, the Filter C pilot, and its saved provenance.
- `stage_two/` — synthetic templates, detector methods, one-day injection workflow, and prior outputs.
- `REQUIREMENTS.txt` — direct Python packages observed in the owner's environment.
- `migration_manifest.csv` — SHA-256 and source-to-active-project map for migrated files.

## Environment

Use Python 3.14.2 and install direct dependencies with `python3 -m pip install -r REQUIREMENTS.txt`. That version set matches the owner's current project environment at migration time; a clean install on another machine was not available for verification. No external package beyond these direct imports is used by the retained Python scripts.

The Stage 0 acquisition scripts use the EarthScope FDSN endpoints and therefore need network access if retrieval is repeated. Their already retrieved MiniSEED and StationXML are included here, so the correction and detector workflows use local data.

## Execution guide

Follow each stage's `README.md` in order. Commands are run from the named stage directory. The usual handoff is Stage 0 coverage metadata and KKN data -> Stage 1 guarded Filter C correction -> Stage 2 synthetic screening, shortlist, prepared KKN day, then injection recovery. Stage 2 is deliberately described as a research workflow rather than a finished classifier.

The present Stage 0 batch list does not match the currently saved 18 block exports, and Stage 2 has no single frozen release command that regenerates every historical tuning output. See the stage guides before rerunning; do not treat historical output folders as interchangeable.

## Research memory (`slope-kb 2`)

The separate `slope-kb 2` folder is a supplementary decision/evidence log. It is not imported by scripts and is not required to run this project. On the owner's machine it is at `../../documentation/slope-kb 2/` relative to this `Project stages/` directory; that machine-specific location is not a portable runtime dependency. The memory remains in its existing structure and was not copied or modified by this migration. Consult it for approvals, data partitions, selected working settings, and interpretation context.
