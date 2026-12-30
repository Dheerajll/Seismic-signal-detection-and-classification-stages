import csv
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from stage_two.archive.benchmark_synthetic_detectors import (
    FS, WARMUP, SECONDS, METHODS,
    background, bandpass, detector_ratios,
)

REGIMES = ("stable", "unequal", "changing", "transients")
SNR_LEVELS = (-12, -6, -3, 0)
SIGNALS = {
    "impulsive": 3,
    "gradual20": 20,
    "gradual60": 60,
}

TRIALS = 8
TARGET_RATE = 1.0  # Synthetic triggers per minute
START = 100.0
USABLE_MIN = (SECONDS - WARMUP) / 60


def make_noise(seed, regime):
    if regime != "transients":
        return background(seed, regime)

    x = background(seed, "stable")
    rng = np.random.default_rng(seed + 90000)

    for _ in range(12):
        start = rng.integers(0, len(x) - 4 * FS)
        length = int(rng.uniform(0.2, 3.0) * FS)
        t = np.arange(length) / FS

        burst = (
            rng.uniform(2, 8)
            * np.sin(np.pi * np.arange(length) / length) ** 2
            * np.sin(2 * np.pi * rng.uniform(1.5, 7) * t)
        )

        direction = rng.normal(size=3)
        x[start:start + length] += burst[:, None] * direction

    return x


def trigger_summary(ratio, on):
    # Revised OFF rule, applied consistently to all methods.
    off = 1 + 0.35 * (on - 1)
    index = np.arange(len(ratio))
    valid = np.isfinite(ratio)

    last_on = np.maximum.accumulate(
        np.where(valid & (ratio >= on), index, -1)
    )
    last_off = np.maximum.accumulate(
        np.where(~valid | (ratio < off), index, -1)
    )

    active = last_on > last_off
    previous = np.concatenate(([False], active[:-1]))
    starts = index[active & ~previous] / FS

    starts = starts[
        (starts >= WARMUP) & (starts < SECONDS)
    ]

    active_fraction = np.mean(active[WARMUP * FS:])
    return starts, active_fraction


def inject(noise, seed, kind, snr_db):
    rng = np.random.default_rng(seed + 30000)
    duration = SIGNALS[kind]

    t = np.arange(len(noise)) / FS - START
    mask = (t >= 0) & (t < duration)
    u = t[mask]

    # Frequency and direction vary independently of onset type.
    frequency = rng.uniform(1.5, 7.5)
    phase = rng.uniform(0, 2 * np.pi)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)

    if kind == "impulsive":
        envelope = np.exp(-u / 0.6)
    else:
        envelope = np.sin(np.pi * u / duration) ** 2

    wave = envelope * np.sin(2 * np.pi * frequency * u + phase)

    signal = np.zeros_like(noise)
    signal[mask] = wave[:, None] * direction

    # Set SNR using 1–8 Hz energy over the injection interval.
    nf = bandpass(noise, 1, 8)
    sf = bandpass(signal, 1, 8)

    noise_rms = np.sqrt(np.mean(nf[mask] ** 2))
    signal_rms = np.sqrt(np.mean(sf[mask] ** 2))

    scale = noise_rms / signal_rms * 10 ** (snr_db / 20)

    return noise + scale * signal


def first_match(starts, duration):
    matches = starts[
        (starts >= START)
        & (starts <= START + duration + 2)
    ]
    return float(matches[0] - START) if len(matches) else None


def main():
    # Calibration and test use different random seeds.
    calibration = [
        make_noise(1000 + 100 * r + k, regime)
        for r, regime in enumerate(REGIMES)
        for k in range(TRIALS)
    ]

    # Estimate component weights using calibration noise only.
    noise_power = np.mean([
        np.mean(bandpass(x, 1, 8)[WARMUP * FS:] ** 2, axis=0)
        for x in calibration
    ], axis=0)

    if np.any(noise_power <= 0):
        raise ValueError("Invalid component noise power")

    cal_ratios = [
        detector_ratios(x, noise_power) for x in calibration
    ]

    thresholds = {}
    print("CALIBRATION")

    for method in METHODS:
        options = []

        for on in np.arange(1.2, 8.01, 0.1):
            count = sum(
                len(trigger_summary(r[method], on)[0])
                for r in cal_ratios
            )
            rate = count / (len(cal_ratios) * USABLE_MIN)
            options.append((abs(rate - TARGET_RATE), on, rate))

        _, on, rate = min(options)
        thresholds[method] = on

        print(
            f"{method}: ON={on:.2f}, "
            f"OFF={1 + 0.35 * (on - 1):.2f}, "
            f"rate={rate:.3f}/min"
        )

        if abs(rate - TARGET_RATE) > 0.2:
            print("  WARNING: calibration rate is far from target")

    # Test only after thresholds have been frozen.
    noise_stats = defaultdict(list)
    cases = defaultdict(list)

    for r, regime in enumerate(REGIMES):
        for k in range(TRIALS):
            seed = 5000 + 100 * r + k
            noise = make_noise(seed, regime)
            baseline = detector_ratios(noise, noise_power)

            baseline_starts = {}

            for method in METHODS:
                starts, active = trigger_summary(
                    baseline[method], thresholds[method]
                )
                baseline_starts[method] = starts
                noise_stats[(method, regime)].append(
                    (len(starts), active)
                )

            for kind, duration in SIGNALS.items():
                for snr in SNR_LEVELS:
                    mixed = inject(noise, seed, kind, snr)
                    ratios = detector_ratios(mixed, noise_power)

                    for method in METHODS:
                        starts, _ = trigger_summary(
                            ratios[method], thresholds[method]
                        )

                        delay = first_match(starts, duration)
                        noise_match = first_match(
                            baseline_starts[method], duration
                        )

                        cases[(method, regime, kind, snr)].append(
                            (delay, noise_match is not None)
                        )

    print("\nINDEPENDENT NOISE TEST")

    for method in METHODS:
        for regime in REGIMES:
            rows = noise_stats[(method, regime)]
            rate = sum(n for n, _ in rows) / (
                len(rows) * USABLE_MIN
            )
            active = np.mean([a for _, a in rows])

            print(
                f"{method} {regime:10} "
                f"rate={rate:.3f}/min "
                f"active={100 * active:.1f}%"
            )

    print("\nRECOVERY SUMMARY")

    for method in METHODS:
        for kind in SIGNALS:
            for snr in SNR_LEVELS:
                rows = [
                    row
                    for regime in REGIMES
                    for row in cases[(method, regime, kind, snr)]
                ]

                hits = [d for d, _ in rows if d is not None]
                chance = sum(flag for _, flag in rows)
                signal_only = sum(
                    d is not None and not noise_match
                    for d, noise_match in rows
                )

                both = sum(
                    d is not None and noise_match
                    for d, noise_match in rows
                )

                noise_only = sum(
                    d is None and noise_match
                    for d, noise_match in rows
                )

                neither = sum(
                    d is None and not noise_match
                    for d, noise_match in rows
                )

                print(
                    f"PAIRED {method} {kind} SNR={snr}: "
                    f"signal_only={signal_only}, both={both}, "
                    f"noise_only={noise_only}, neither={neither}"
                )               
                median = (
                    f"{np.median(hits):.2f} s"
                    if hits else "N/A"
                )

                print(
                    f"{method} {kind:10} SNR={snr:3} dB "
                    f"hits={len(hits)}/{len(rows)} "
                    f"noise_matches={chance} "
                    f"delay={median}"
                )

    # Preserve results by background condition for closer review.
    root = (
        Path(__file__).resolve().parent.parent
        / "outputs" / "synthetic_stress"
    )
    run = root / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    run.mkdir(parents=True, exist_ok=False)

    with (run / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "background", "signal", "snr_db",
            "trials", "hits", "noise_matches", "median_delay_s",
        ])

        for key, rows in sorted(cases.items()):
            delays = [d for d, _ in rows if d is not None]
            writer.writerow([
                *key, len(rows), len(delays),
                sum(flag for _, flag in rows),
                float(np.median(delays)) if delays else "",
            ])

    print(f"\nResults saved to {run}")


if __name__ == "__main__":
    main()