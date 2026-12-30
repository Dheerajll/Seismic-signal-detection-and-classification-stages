from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.signal import butter, sosfilt


# Starting settings for the detector.
@dataclass(frozen=True)
class DetectorConfig:
    fs: float = 50.0
    sta_s: float = 1.0
    lta_s: float = 30.0
    low_hz: float = 1.0
    high_hz: float = 8.0
    merge_gap_s: float = 2.0
    bands: tuple = ((1, 3), (3, 5), (5, 8))


THRESHOLDS = {
    "A": (2.20, 1.42),
    "B": (2.60, 1.56),
    "C": (3.10, 1.735),
}


def filter_recording(data, low, high, fs):
    # Keep the selected frequencies.
    sos = butter(
        4, [low, high],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    return sosfilt(sos, data, axis=0)


def calculate_energy(filtered):
    # Combine energy from the three channels.
    return np.sum(filtered ** 2, axis=1)


def calculate_sta_lta(energy, config):
    # Compare short and long energy averages.
    nsta = round(config.sta_s * config.fs)
    nlta = round(config.lta_s * config.fs)

    if not 1 <= nsta <= nlta:
        raise ValueError("Invalid STA/LTA windows")

    ratio = np.full(len(energy), np.nan)

    if len(energy) < nlta:
        return ratio

    total = np.concatenate(([0.0], np.cumsum(energy)))
    i = np.arange(nlta - 1, len(energy))

    sta = (total[i + 1] - total[i + 1 - nsta]) / nsta
    lta = (total[i + 1] - total[i + 1 - nlta]) / nlta

    valid = lta > 0
    ratio[i[valid]] = sta[valid] / lta[valid]

    return ratio


def estimate_noise_power(reference, config):
    # Estimate B's channel weights from separate background data.
    filtered = filter_recording(
        reference, config.low_hz, config.high_hz, config.fs
    )

    warmup = round(config.lta_s * config.fs)

    if len(filtered) <= warmup:
        raise ValueError("Reference recording is too short")

    power = np.mean(filtered[warmup:] ** 2, axis=0) #type:ignore

    if not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError("Invalid reference power")

    return power


def calculate_ratios(data, noise_power, config):
    # A uses the combined energy.
    filtered = filter_recording(
        data, config.low_hz, config.high_hz, config.fs
    )

    energy_a = calculate_energy(filtered)
    ratio_a = calculate_sta_lta(energy_a, config)

    # B balances the channels using background power.
    power = np.asarray(noise_power, dtype=float)

    if power.shape != (3,) or not np.isfinite(power).all():
        raise ValueError("Expected three reference powers")

    if np.any(power <= 0):
        raise ValueError("Reference power must be positive")

    energy_b = np.mean(filtered ** 2 / power, axis=1) #type:ignore
    ratio_b = calculate_sta_lta(energy_b, config)

    # C selects the strongest ratio across frequency bands.
    band_ratios = []

    for low, high in config.bands:
        band = filter_recording(data, low, high, config.fs)
        energy = calculate_energy(band)
        band_ratios.append(calculate_sta_lta(energy, config))

    ratio_c = np.max(np.stack(band_ratios), axis=0)

    return filtered, {
        "A": ratio_a,
        "B": ratio_b,
        "C": ratio_c,
    }


def find_triggers(ratio, on, off):
    # Find the start and end of each trigger.
    if not 0 < off < on:
        raise ValueError("OFF must be below ON")

    intervals = []
    start = None

    for i, value in enumerate(ratio):
        if start is None:
            if np.isfinite(value) and value >= on:
                start = i

        elif not np.isfinite(value) or value < off:
            intervals.append((start, i))
            start = None

    if start is not None:
        intervals.append((start, len(ratio)))

    return intervals


def merge_triggers(intervals, config):
    # Join triggers separated by a short gap.
    merged = []
    gap = round(config.merge_gap_s * config.fs)

    for start, end in intervals:
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    return merged


def estimate_snr(energy, start, end, config):
    # Compare candidate energy with the preceding background.
    before = round(config.lta_s * config.fs)

    if start < before:
        return None

    noise = np.mean(energy[start - before:start])
    event = np.mean(energy[start:end])

    if noise <= 0 or event <= 0:
        return None

    return float(10 * np.log10(event / noise))


def make_catalogue(intervals, filtered, start_utc, method, config):
    # Calculate the candidate measurements.
    energy = calculate_energy(filtered)
    amplitude = np.sqrt(energy)
    candidates = []

    for start, end in intervals:
        candidates.append({
            "method": method,
            "start_utc": (
                start_utc + timedelta(seconds=start / config.fs)
            ).isoformat(),
            "end_utc": (
                start_utc + timedelta(seconds=end / config.fs)
            ).isoformat(),
            "duration_s": (end - start) / config.fs,
            "peak_amplitude_m_s": float(
                np.max(amplitude[start:end])
            ),
            "snr_db": estimate_snr(energy, start, end, config),
            "channels_used": 3,
            "ends_at_boundary": end == len(filtered),
        })

    return candidates


def detect_candidates(data, start_utc, noise_power, config):
    # Check the continuous three-channel recording.
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError("Expected three channels")

    if not np.isfinite(data).all():
        raise ValueError("Recording contains invalid samples")

    # Run all three methods with the same trigger logic.
    filtered, ratios = calculate_ratios(data, noise_power, config)
    catalogue = []

    for method, ratio in ratios.items():
        on, off = THRESHOLDS[method]

        triggers = find_triggers(ratio, on, off)
        merged = merge_triggers(triggers, config)

        catalogue.extend(
            make_catalogue(
                merged, filtered, start_utc, method, config
            )
        )

    return catalogue


def main():
    config = DetectorConfig()
    rng = np.random.default_rng(42)

    # Create separate synthetic background and test recordings.
    reference = rng.normal(0, 1e-6, size=(120 * 50, 3))
    data = rng.normal(0, 1e-6, size=(180 * 50, 3))

    # Add a short signal and a gradual signal.
    data[60 * 50:63 * 50] *= 8

    t = np.arange(20 * 50) / 50
    envelope = np.sin(np.pi * t / 20) ** 2
    signal = 8e-6 * envelope * np.sin(2 * np.pi * 3 * t)

    data[120 * 50:140 * 50] += signal[:, None]

    # Compare the three methods on the same recording.
    noise_power = estimate_noise_power(reference, config)
    start = datetime(2021, 1, 11, tzinfo=timezone.utc)

    candidates = detect_candidates(
        data, start, noise_power, config
    )

    for method in ("A", "B", "C"):
        rows = [c for c in candidates if c["method"] == method]

        print(f"\nDetector {method} | Candidates: {len(rows)}")

        for row in rows:
            print(row)


if __name__ == "__main__":
    main()