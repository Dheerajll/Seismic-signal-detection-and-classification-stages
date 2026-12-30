# Stage 1 — Instrument Correction Feasibility Report

## 1. Objective

Evaluate whether NK.KKN waveform data can be corrected from
recorded counts to ground velocity for subsequent SC/EQ/NO
research.

## 2. Status

Feasibility pilot completed.

Filter C is the provisional candidate under D-017.
Stage 1 closure awaits explicit owner approval.

## 3. Data and scope

- Station — NK.KKN
- Channels — BHZ, BHN, BHE
- Sampling rate — 50 Hz
- Response source — kkn_all_response_epochs.xml
- Calibration blocks — 9 provisional blocks
- Report-only blocks — excluded from correction experiments

The pilot sampled eligible windows across calibration dates.
It did not process every day or establish continuous coverage.

## 4. Provisional correction settings

- Output — velocity (m/s)
- Pre-filter — [0.005, 0.02, 15, 20] Hz
- Water level — None
- Zero mean — enabled
- Time taper — enabled
- Taper fraction — 0.05
- MiniSEED encoding — FLOAT64

Filter C preserves the full passband through 15 Hz.
Its suitability for SC/EQ/NO discrimination remains unverified.

## 5. Acceptance criteria and evidence

Criteria approved under D-017.

### G1 — Response metadata

Criterion — One matching response epoch covering the tested
window, with matching sample rate.

Evidence — Sampled calibration windows had matching
response metadata and 50 Hz sampling.

Status — Met for tested windows.

### G2 — Correction consistency

Criterion — Finite velocity values, unchanged timing and
sample count, and common-band PSD agreement within ±5%.

Evidence — Pilot common-band ratios were approximately
1.0000–1.0003 across the additional Filter C checks.

Status — Met for tested windows.

### G3 — Waveform quality

Criterion — Document edge behavior and usable-band limits.
Interior RMS difference must be below 1% in the tested
window-length comparison.

Evidence — Filter C interior RMS differences were approximately
0.00241% in July and 0.00499% in December.

Low-frequency taper checks showed some sensitivity to
Welch segment length. The 0.005 Hz corner remains uncertain.

Status — Met for the tested interior RMS criterion.
Usable-band limitations remain documented.

### G4 — Time protection

Criterion — Forbidden windows rejected before waveform reading.
Guard tests must pass.

Evidence — Nine synthetic loader tests passed. Guarded
real calibration reads succeeded.

Status — Met for the tested loader.

### G5 — Reproducibility

Criterion — Identical regeneration in the same environment.

Evidence — The saved December Filter C pilot was regenerated
with exact sample equality and zero maximum difference.

Status — Met for the saved pilot trace.

### G6 — MiniSEED read-back

Criterion — Exact float64 sample preservation with matching
channel, timing, rate and sample count.

Evidence — The December pilot passed all seven read-back
checks with 90,000 samples at 50 Hz.

Status — Met for the saved pilot trace.

## 6. Saved pilot

- MiniSEED — outputs/pilot_readback/kkn_20201207_bhz_filter_c.mseed
- Provenance — outputs/pilot_readback/kkn_20201207_bhz_filter_c.json

## 7. Limitations

- The same nominal response was used for correction and
  PSD prediction.
- Actual instrument stability remains unverified.
- Full-band RMS comparisons may hide low-frequency differences.
- The lowest pre-filter corner is not scientifically validated.
- The pilot does not establish SC/EQ/NO classification performance.
- Full continuous coverage remains unverified.

## 8. Recommendation

Recommend closing Stage 1 as a scoped instrument-correction
feasibility study, subject to the owner's review.

Retain Filter C as provisional for subsequent approved work.

No bulk correction, training or report-only evaluation is
authorized by this report.

## 9. Owner decision

Pending explicit Stage 1 closure approval.