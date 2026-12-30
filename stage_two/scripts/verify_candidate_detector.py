from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

from candidate_detector import (
    DetectorConfig,
    detect_candidates,
    estimate_noise_power,
    filter_recording,
    merge_triggers,
)


# Synthetic test settings.
SEEDS = range(6)
SNR_LEVELS = (-6, 0, 6, 12)
SIGNALS = {
    "impulsive": 3,
    "gradual": 20,
}

START = datetime(2021, 1, 11, tzinfo=timezone.utc)
EVENT_START = 60
RECORDING_SECONDS = 180
METHODS = ("A", "B", "C")


def make_noise(seed, seconds, config):
    # Create three channels of background noise.
    rng = np.random.default_rng(seed)
    samples = round(seconds * config.fs)

    return rng.normal(0, 1e-6, size=(samples, 3))


def add_signal(noise, kind, snr_db, config):
    # Create a sudden or gradual signal.
    duration = SIGNALS[kind]
    samples = round(duration * config.fs)
    t = np.arange(samples) / config.fs

    if kind == "impulsive":
        envelope = np.exp(-t / 0.6)
    else:
        envelope = np.sin(np.pi * t / duration) ** 2

    wave = envelope * np.sin(2 * np.pi * 3 * t)
    direction = np.array([1.0, 0.6, -0.4])

    start = round(EVENT_START * config.fs)
    end = start + samples

    signal = np.zeros_like(noise)
    signal[start:end] = wave[:, None] * direction

    # Set the signal strength in the detector frequency range.
    noise_filtered = filter_recording(
        noise, config.low_hz, config.high_hz, config.fs
    )
    signal_filtered = filter_recording(
        signal, config.low_hz, config.high_hz, config.fs
    )

    noise_rms = np.sqrt(np.mean(noise_filtered[start:end] ** 2))
    signal_rms = np.sqrt(np.mean(signal_filtered[start:end] ** 2))

    if signal_rms <= 0:
        raise ValueError("Signal power must be positive")

    scale = noise_rms / signal_rms * 10 ** (snr_db / 20)

    return noise + scale * signal


def find_match(candidates, method, duration):
    # Look for a candidate starting near the inserted signal.
    signal_end = EVENT_START + duration + 2

    for candidate in candidates:
        if candidate["method"] != method:
            continue

        timestamp = datetime.fromisoformat(candidate["start_utc"])
        seconds = (timestamp - START).total_seconds()

        if EVENT_START <= seconds <= signal_end:
            return seconds - EVENT_START

    return None


def check_merge_gap(config):
    # Check that close triggers join and distant ones stay separate.
    intervals = [(100, 150), (200, 250), (400, 450)]
    expected = [(100, 250), (400, 450)]

    if merge_triggers(intervals, config) != expected:
        raise AssertionError("Merge test failed")

    print("Merge test: PASS")


def run_tests(config):
    results = defaultdict(list)
    noise_counts = defaultdict(int)

    for seed in SEEDS:
        # Use separate noise for B's reference.
        reference = make_noise(seed + 1000, 120, config)
        noise = make_noise(seed, RECORDING_SECONDS, config)

        power = estimate_noise_power(reference, config)

        # Run the noise-only test once per seed.
        noise_candidates = detect_candidates(
            noise, START, power, config
        )

        for candidate in noise_candidates:
            noise_counts[candidate["method"]] += 1

        # Test the same signals with all three methods.
        for kind, duration in SIGNALS.items():
            for snr in SNR_LEVELS:
                mixed = add_signal(noise, kind, snr, config)

                candidates = detect_candidates(
                    mixed, START, power, config
                )

                for method in METHODS:
                    delay = find_match(
                        candidates, method, duration
                    )
                    noise_match = find_match(
                        noise_candidates, method, duration
                    )

                    results[(method, kind, snr)].append(
                        (delay, noise_match is not None)
                    )

    return results, noise_counts


def print_results(results, noise_counts, config):
    # Show noise-only trigger rates.
    warmup = (round(config.lta_s * config.fs) - 1) / config.fs
    exposure_hours = (
        len(SEEDS) * (RECORDING_SECONDS - warmup) / 3600
    )

    print("\nNOISE ONLY")

    for method in METHODS:
        count = noise_counts[method]
        rate = count / exposure_hours

        print(f"{method}: {count} triggers, {rate:.2f}/hour")

    # Show signal matches and detection delays.
    print("\nSIGNAL TESTS")

    for method in METHODS:
        for kind in SIGNALS:
            for snr in SNR_LEVELS:
                rows = results[(method, kind, snr)]
                delays = [d for d, _ in rows if d is not None]
                noise_matches = sum(n for _, n in rows)

                median = (
                    f"{np.median(delays):.2f}s"
                    if delays else "N/A"
                )

                print(
                    f"{method} | {kind:9} | "
                    f"SNR={snr:3} dB | "
                    f"matches={len(delays)}/{len(rows)} | "
                    f"noise matches={noise_matches} | "
                    f"delay={median}"
                )


def main():
    config = DetectorConfig()

    # Check merging before running the signal tests.
    check_merge_gap(config)

    results, noise_counts = run_tests(config)

    print_results(results, noise_counts, config)


if __name__ == "__main__":
    main()