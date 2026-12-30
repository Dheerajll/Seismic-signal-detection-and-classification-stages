import numpy as np
from scipy.signal import butter, sosfilt

FS = 50
NSTA = FS
NLTA = 30 * FS

ON = 3.0
OFF = 1.5


def bandpass(x, low, high):
    sos = butter(
        4, [low, high],
        btype="bandpass", fs=FS, output="sos"
    )
    return sosfilt(sos, x, axis=0)


def sta_lta(power):
    cumulative = np.concatenate(([0.0], np.cumsum(power)))
    ratio = np.full(len(power), np.nan)

    i = np.arange(NLTA - 1, len(power))
    sta = (cumulative[i + 1] - cumulative[i + 1 - NSTA]) / NSTA
    lta = (cumulative[i + 1] - cumulative[i + 1 - NLTA]) / NLTA

    valid = lta > 0
    ratio[i[valid]] = sta[valid] / lta[valid]
    return ratio


def trigger_starts(ratio):
    active = False
    starts = []

    for i, r in enumerate(ratio):
        if not np.isfinite(r):
            active = False
        elif not active and r >= ON:
            starts.append(i / FS)
            active = True
        elif active and r < OFF:
            active = False

    return starts


def background(seconds, seed):
    rng = np.random.default_rng(seed)
    n = seconds * FS

    independent = rng.normal(size=(n, 3))
    common = rng.normal(size=(n, 1))

    return (independent + 0.3 * common) * [1.0, 2.0, 4.0]


def detector_ratios(raw, noise_power):
    x = bandpass(raw, 1, 8)

    # A — squared vector magnitude
    a = sta_lta(np.sum(x * x, axis=1))

    # B — fixed component noise normalization
    b = sta_lta(np.mean(x * x / noise_power, axis=1))

    # C — maximum STA/LTA across three frequency bands
    band_ratios = []
    for low, high in [(1, 3), (3, 5), (5, 8)]:
        y = bandpass(raw, low, high)
        band_ratios.append(sta_lta(np.sum(y * y, axis=1)))

    c = np.max(np.stack(band_ratios), axis=0)

    return {"A": a, "B": b, "C": c}


def main():
    # Independent synthetic background for normalization
    calibration = bandpass(background(120, 10), 1, 8)
    noise_power = np.mean(calibration[40 * FS:] ** 2, axis=0)

    if np.any(noise_power <= 0):
        raise ValueError("Invalid calibration noise power")

    noise = background(210, 20)
    signal = noise.copy()
    t = np.arange(len(signal)) / FS
    direction = np.array([1.0, 0.5, -0.3])

    # Impulsive onset at 80 seconds
    dt = t - 80
    mask = (dt >= 0) & (dt < 10)
    pulse = (
        15 * np.exp(-dt[mask] / 1.5)
        * np.sin(2 * np.pi * 3 * dt[mask])
    )
    signal[mask] += pulse[:, None] * direction

    # Gradual onset at 150 seconds
    dt = t - 150
    mask = (dt >= 0) & (dt < 25)
    envelope = np.sin(np.pi * dt[mask] / 25) ** 2
    gradual = 15 * envelope * np.sin(2 * np.pi * 2.5 * dt[mask])
    signal[mask] += gradual[:, None] * direction

    noise_results = detector_ratios(noise, noise_power)
    signal_results = detector_ratios(signal, noise_power)

    for name in ("A", "B", "C"):
        noise_starts = trigger_starts(noise_results[name])
        starts = trigger_starts(signal_results[name])

        nuisance_count = sum(40 <= s < 210 for s in noise_starts)
        impulsive_hit = any(80 <= s <= 90 for s in starts)
        gradual_hit = any(150 <= s <= 175 for s in starts)

        print(f"\nDetector {name}")
        print(f"Noise-only triggers: {nuisance_count}")
        print(f"Noise triggers/min: {nuisance_count / (170 / 60):.3f}")
        print(f"Impulsive detected: {impulsive_hit}")
        print(f"Gradual detected: {gradual_hit}")


if __name__ == "__main__":
    main()