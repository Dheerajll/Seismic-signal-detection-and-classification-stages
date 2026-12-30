import numpy as np
from scipy.signal import butter, sosfilt

FS = 50
NSTA = FS
NLTA = 30 * FS
WARMUP = 40
SECONDS = 300

TARGET_RATE = 1.0  # Synthetic triggers/minute only
SNR_LEVELS = (0, 6, 12)
REGIMES = ("stable", "unequal", "changing")
METHODS = ("A", "B", "C")

ONSETS = {
    "impulsive": 3,
    "gradual": 20,
}


def bandpass(x, low, high):
    sos = butter(
        4, [low, high],
        btype="bandpass", fs=FS, output="sos"
    )
    return sosfilt(sos, x, axis=0)


def background(seed, regime):
    rng = np.random.default_rng(seed)
    n = SECONDS * FS
    t = np.arange(n) / FS

    independent = rng.normal(size=(n, 3))
    common = rng.normal(size=(n, 1))

    x = independent + 0.3 * common

    if regime == "unequal":
        x *= [1.0, 2.0, 4.0]

    elif regime == "changing":
        scale = 1 + 0.6 * np.sin(2 * np.pi * t / 120)
        x *= scale[:, None]

    return x


def sta_lta(power):
    cumulative = np.concatenate(([0.0], np.cumsum(power)))
    ratio = np.full(len(power), np.nan)

    i = np.arange(NLTA - 1, len(power))

    sta = (
        cumulative[i + 1] - cumulative[i + 1 - NSTA]
    ) / NSTA

    lta = (
        cumulative[i + 1] - cumulative[i + 1 - NLTA]
    ) / NLTA

    valid = lta > 0
    ratio[i[valid]] = sta[valid] / lta[valid]

    return ratio


def detector_ratios(raw, noise_power):
    x = bandpass(raw, 1, 8)

    # A — squared vector magnitude
    a = sta_lta(np.sum(x * x, axis=1))

    # B — component noise-normalized energy
    b = sta_lta(np.mean(x * x / noise_power, axis=1))

    # C — frequency-band STA/LTA
    bands = []

    for low, high in ((1, 3), (3, 5), (5, 8)):
        y = bandpass(raw, low, high)
        bands.append(sta_lta(np.sum(y * y, axis=1)))

    c = np.max(np.stack(bands), axis=0)

    return {"A": a, "B": b, "C": c}


def trigger_starts(ratio, on):
    off = on / 2
    index = np.arange(len(ratio))

    # Track the most recent ON and OFF conditions.
    last_on = np.maximum.accumulate(
        np.where(np.isfinite(ratio) & (ratio >= on), index, -1)
    )
    last_off = np.maximum.accumulate(
        np.where(~np.isfinite(ratio) | (ratio < off), index, -1)
    )

    active = last_on > last_off
    previous = np.concatenate(([False], active[:-1]))

    return index[active & ~previous] / FS


def inject_signal(raw, seed, onset, snr_db):
    rng = np.random.default_rng(seed)
    t = np.arange(len(raw)) / FS
    duration = ONSETS[onset]
    start = 100.0
    dt = t - start

    mask = (dt >= 0) & (dt < duration)
    u = dt[mask]

    if onset == "impulsive":
        envelope = np.exp(-u / 0.6)
        frequency = 4.5
    else:
        envelope = np.sin(np.pi * u / duration) ** 2
        frequency = 2.5

    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)

    signal = np.zeros_like(raw)
    signal[mask] = (
        envelope * np.sin(2 * np.pi * frequency * u)
    )[:, None] * direction

    # Set SNR using band-limited energy over the injection interval.
    noise_filtered = bandpass(raw, 1, 8)
    signal_filtered = bandpass(signal, 1, 8)

    noise_rms = np.sqrt(np.mean(noise_filtered[mask] ** 2))
    signal_rms = np.sqrt(np.mean(signal_filtered[mask] ** 2))

    scale = noise_rms / signal_rms * 10 ** (snr_db / 20)

    return raw + scale * signal


def count_usable_starts(ratio, threshold):
    starts = trigger_starts(ratio, threshold)
    return starts[(starts >= WARMUP) & (starts < SECONDS)]


def main():
    # Independent calibration noise, never reused for testing.
    cal_noise = [
        background(1000 + 100 * r + k, regime)
        for r, regime in enumerate(REGIMES)
        for k in range(6)
    ]

    # Estimate fixed component noise powers from calibration only.
    noise_power = np.mean([
        np.mean(bandpass(x, 1, 8)[WARMUP * FS:] ** 2, axis=0)
        for x in cal_noise
    ], axis=0)

    if np.any(noise_power <= 0):
        raise ValueError("Invalid noise power")

    cal_ratios = [
        detector_ratios(x, noise_power) for x in cal_noise
    ]

    usable_minutes = (SECONDS - WARMUP) / 60
    thresholds = {}

    print("CALIBRATION")

    for method in METHODS:
        options = []

        for threshold in np.arange(1.5, 10.01, 0.1):
            count = sum(
                len(count_usable_starts(r[method], threshold))
                for r in cal_ratios
            )

            rate = count / (len(cal_ratios) * usable_minutes)
            options.append((abs(rate - TARGET_RATE), threshold, rate))

        _, threshold, rate = min(options)
        thresholds[method] = threshold

        print(
            f"{method}: ON={threshold:.2f}, "
            f"OFF={threshold / 2:.2f}, "
            f"rate={rate:.3f}/min"
        )

    # Freeze thresholds before independent evaluation.
    results = {}

    for method in METHODS:
        results[method] = {
            "noise_count": 0,
            "cases": {},
        }

    n_trials = 0

    for r, regime in enumerate(REGIMES):
        for k in range(6):
            seed = 5000 + 100 * r + k
            noise = background(seed, regime)
            n_trials += 1

            noise_ratios = detector_ratios(noise, noise_power)

            for method in METHODS:
                results[method]["noise_count"] += len(
                    count_usable_starts(
                        noise_ratios[method], thresholds[method]
                    )
                )

            for onset in ONSETS:
                for snr in SNR_LEVELS:
                    mixed = inject_signal(noise, seed, onset, snr)
                    ratios = detector_ratios(mixed, noise_power)

                    key = (regime, onset, snr)

                    for method in METHODS:
                        cases = results[method]["cases"]

                        if key not in cases:
                            cases[key] = []

                        starts = count_usable_starts(
                            ratios[method], thresholds[method]
                        )

                        end = 100 + ONSETS[onset] + 2
                        matches = starts[
                            (starts >= 100) & (starts <= end)
                        ]

                        delay = (
                            float(matches[0] - 100)
                            if len(matches) else None
                        )

                        cases[key].append(delay)

    print("\nINDEPENDENT TEST")

    for method in METHODS:
        result = results[method]
        rate = result["noise_count"] / (
            n_trials * usable_minutes
        )

        print(f"\nDetector {method}")
        print(f"Noise triggers/min: {rate:.3f}")

        for regime in REGIMES:
            for onset in ONSETS:
                for snr in SNR_LEVELS:
                    delays = result["cases"][(regime, onset, snr)]
                    hits = [d for d in delays if d is not None]

                    median = (
                        f"{np.median(hits):.2f} s"
                        if hits else "N/A"
                    )

                    print(
                        f"{regime:8} {onset:9} "
                        f"SNR={snr:2} dB "
                        f"hits={len(hits)}/{len(delays)} "
                        f"median_delay={median}"
                    )


if __name__ == "__main__":
    main()