# Stage 0 data facts

## Decision status

Scoped prototype feasibility is supported by the saved evidence. Gate 0 remains open. No future performance or data availability is guaranteed. The owner must approve any revised scope and gate.

## Station and response

NK.KKN, location blank, BHE/BHN/BHZ, 50 Hz. Both saved StationXML files describe one open-ended epoch per channel starting 2016-05-22 UTC, 15 stages, m/s to counts, sensitivity 636672000 at 0.05 Hz. The 54 block-channel coverage checks passed. Sampled response functions agree to floating-point precision over 200 frequencies from 0.5–15 Hz within each channel. Physical stability and waveform deconvolution remain untested.

## Evaluation exposure

Nine provisional 14-day calibration blocks and nine report-only blocks. Each partition has 10886400 s nominal. Calibration has 10886132.96 s joint header coverage and 267.04 s missing. Report-only has 10881869.98 s joint header coverage and 4530.02 s missing. See the daily and gap tables for detail. Header availability does not establish signal quality or label suitability. Strict daily passes (106/126 and 104/126) are a different metric.

## 2026 gate limitation

The coverage tables document three 60 s probes per channel in [2026-01-13, 2026-08-26) UTC. The remainder is unknown, not a measured gap. Gate 0 as written requires all gaps longer than 1 h in the stated period, response epochs, reconciliation with the proposed census and an encoded embargo. This package does not establish the complete census or embargo assertion.

## Target and limits

USGS us7000tbwb and Adhikari et al. (2026) report different origin estimates, 02:52:10 and 02:52:16 UTC on 2026-08-26, and different source coordinates. Owner reported a USGS-based distance of 57.12 km. Reference origin and coordinates require resolution. Prior target timestamp/gap checks and a 2024-02-15 check are recorded. Target is not untouched. No detector performance or SC/EQ/NO discrimination has been established.

## Constraints

Approximately 8 weeks at 15–20 h/week. Source suitability, labels and licences require review. Keep the report-only partition out of tuning. The main event should be accessed for frozen replay under the approved exposure policy.
