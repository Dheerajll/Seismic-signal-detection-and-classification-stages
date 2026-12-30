# Stage 0 — Data facts

## Station
- Station: NK.KKN, BHE/BHN/BHZ.
- Reported metadata: 50 Hz, 15 response stages, m/s to counts.
- Reported sensitivity: 636,672,000 at 0.05 Hz.
- Both XML files report epochs starting 2016-05-22 with no end date.
- Long-term response stability remains unverified.

## Target event
- USGS us7000tbwb reports M5.2 landslide.
- USGS origin: 2026-08-26 02:52:10 UTC.
- Adhikari et al. (2026) report relocation origin 02:52:16 UTC.
- These estimates also use different source coordinates.
- USGS-based station distance reported by owner: 57.12 km.
- Scientific source: https://doi.org/10.26443/seismica.v5i2.3433
- Reference time for detection delay remains undecided.

## Retrieved waveform evidence
- Requests: 70.
- HTTP statuses: {'204': 32, '200': 38}.
- These requests overlap in time. Do not sum them as independent exposure.
- 2024-02-15: 85005.80 s present, 1394.20 s missing, 98.386% simultaneous coverage.
- 2026-08-26: 86180.00 s present, 220.00 s missing, 99.745% simultaneous coverage.

## Limits
- Coverage describes recorded timestamps using 20 ms sample intervals.
- Three leading-edge intervals of 19.999 ms also appear in joint coverage.
- Unprobed periods remain unknown.
- Signal quality and classification performance remain untested.
- Previously inspected dates include 2024-02-15 and 2026-08-26.

## Sources and constraints
- Source register entries: 9.
- Response epoch records: 6 including repeated XML descriptions.
- Dataset candidates require provenance, licence and SC suitability checks.
- Project budget: approximately 8 weeks, 15–20 hours per week.
- Final evaluation dates and methods await owner approval.

## Evidence fingerprints
- `manifest.tsv` SHA-256 `3b9c51fdb9299b1189e0f9993b34745e016ac0224a56aa37312b9ac1ebfd8330`
- `coverage.csv` SHA-256 `133327de643d240b9b401a6cb02de513fc1f98393ee5c2d41bcbe37e44e67062`
- `gaps.csv` SHA-256 `cc7148a3d9d092bd7728f848614aa982f0a129c4d654aa0e8f97231bbdcc6b54`
- `responses.json` SHA-256 `f21f538b0e66dc0c0f1b493330d273f9028da485a653299f1e1e57b3787c83ac`
- `sources.tsv` SHA-256 `81088225339f4605679f3b855b7620f1eca6beb88cac5a368fc0d941953d6e26`
