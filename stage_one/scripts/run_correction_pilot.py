from datetime import timedelta
from scipy.signal import welch
import numpy as np
from obspy import read_inventory, UTCDateTime
import matplotlib.pyplot as plt
from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window

blocks = load_blocks()

inv = read_inventory(
    "../stage_zero/response/kkn_all_response_epochs.xml"
)

windows = [
    (
        "2020-07-06T00:00:00Z",
        "../stage_zero/response/cal_block_5/kkn_20200706.mseed",
    ),
    (
        "2020-12-07T00:00:00Z",
        "../stage_zero/response/cal_block_7/kkn_20201207.mseed",
    ),
]

filters = {
    "A": [0.005, 0.02, 5, 10],
    "B": [0.005, 0.02, 10, 15],
    "C": [0.005, 0.02, 15, 20],
}

for timestamp, filepath in windows:
    start = utc(timestamp)
    end = start + timedelta(minutes=30)

    raw = load_calibration_window(
        filepath=filepath,
        channel_id="NK.KKN..BHZ",
        start=start,
        end=end,
        blocks=blocks,
        expected_rate=50.0,
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    fig.suptitle(f"{timestamp} — corrected waveform edges")

    fs = raw.stats.sampling_rate
    nedge = int(120 * fs)
    for corner_time in [raw.stats.starttime, raw.stats.endtime]:
        inv.get_response(raw.id, corner_time)
    fig_psd, ax_psd = plt.subplots(figsize=(9, 5))
    ax_psd.set_title(f"{timestamp} — corrected velocity PSD")
    for name, corners in filters.items():
        corrected = raw.copy()

        corrected.remove_response(
            inventory=inv,
            output="VEL",
            pre_filt=corners,
            water_level=None,
            zero_mean=True,
            taper=True,
            taper_fraction=0.05,
        )
        # Exclude 120 seconds at each edge for this visual check.
        edge = int(120 * raw.stats.sampling_rate)
        interior = corrected.data[edge:-edge]

        f, psd = welch(
            interior,
            fs=raw.stats.sampling_rate,
            nperseg=20000,
            noverlap=10000,
        )
        raw_f, raw_psd = welch(
            raw.data[edge:-edge].astype(float),
            fs=raw.stats.sampling_rate,
            nperseg=20000,
            noverlap=10000,
        )

        # Shared passband, away from the filter corners
        band = (f >= 0.05) & (f < 4)

        response = inv.get_response(
            raw.id, raw.stats.starttime
        )

        h = response.get_evalresp_response_for_frequencies(
            f[band], output="VEL"
        )

        predicted = raw_psd[band] / np.abs(h)**2

        df = f[1] - f[0]
        predicted_power = np.sum(predicted) * df
        corrected_power = np.sum(psd[band]) * df

        ratio = corrected_power / predicted_power

        print(
            f"{timestamp} | Filter {name} | "
            f"0.05–4 Hz PSD ratio={ratio:.4f}"
        )
        low, high = corners[2], corners[3]

        taper_band = (f >= low) & (f < high)
        freq = f[taper_band]

        # Expected cosine taper amplitude weight
        weight = 0.5 * (
            1 + np.cos(np.pi * (freq - low) / (high - low))
        )

        h_taper = response.get_evalresp_response_for_frequencies(
            freq, output="VEL"
        )

        predicted_taper = (
            raw_psd[taper_band]
            / np.abs(h_taper)**2
            * weight**2
        )

        predicted_power = np.sum(predicted_taper) * df
        measured_power = np.sum(psd[taper_band]) * df

        ratio = measured_power / predicted_power

        print(
            f"{timestamp} | Filter {name} | "
            f"{low}–{high} Hz taper ratio={ratio:.4f}"
        )
        low_band = (f >= 0.01) & (f < 0.02)
        freq = f[low_band]

        weight_low = 0.5 * (
            1 - np.cos(np.pi * (freq - 0.005) / (0.02 - 0.005))
        )

        h_low = response.get_evalresp_response_for_frequencies(
            freq, output="VEL"
        )

        predicted_low = (
            raw_psd[low_band]
            / np.abs(h_low)**2
            * weight_low**2
        )

        predicted_power = np.sum(predicted_low) * df
        measured_power = np.sum(psd[low_band]) * df

        if predicted_power > 0:
            print(
                f"{timestamp} | Filter {name} | "
                f"low-taper ratio={measured_power / predicted_power:.4f} | "
                f"frequency bins={len(freq)}"
            )
        if name == "A":
            f_long, raw_long = welch(
                raw.data[edge:-edge].astype(float),
                fs=raw.stats.sampling_rate,
                nperseg=40000,
                noverlap=20000,
            )

            _, corrected_long = welch(
                corrected.data[edge:-edge],
                fs=raw.stats.sampling_rate,
                nperseg=40000,
                noverlap=20000,
            )

            mask = (f_long >= 0.01) & (f_long < 0.02)
            freq_long = f_long[mask]

            weight = 0.5 * (
                1 - np.cos(
                    np.pi * (freq_long - 0.005) / 0.015
                )
            )

            h = response.get_evalresp_response_for_frequencies(
                freq_long, output="VEL"
            )

            predicted = raw_long[mask] / np.abs(h)**2 * weight**2

            ratio = np.sum(corrected_long[mask]) / np.sum(predicted)

            print(
                f"{timestamp} | 800s low-taper ratio={ratio:.4f}"
            )
        ax_psd.loglog(f[1:], psd[1:], label=f"Filter {name}")
        axes[0].plot(
            np.arange(nedge) / fs,
            corrected.data[:nedge] * 1e6,
            label=f"Filter {name}",
        )

        axes[1].plot(
            np.arange(-nedge, 0) / fs,
            corrected.data[-nedge:] * 1e6,
            label=f"Filter {name}",
        )
        finite = bool(np.isfinite(corrected.data).all())

        same_timing = (
            corrected.stats.starttime == raw.stats.starttime
            and corrected.stats.endtime == raw.stats.endtime
            and corrected.stats.sampling_rate == raw.stats.sampling_rate
            and corrected.stats.npts == raw.stats.npts
        )

        print(
            f"{timestamp} | Filter {name} | "
            f"samples={corrected.stats.npts} | "
            f"finite={finite} | timing={same_timing} | "
            f"max_abs={np.max(np.abs(corrected.data)):.3e} m/s"
        )
        axes[0].set_title("First 120 seconds")
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("Velocity PSD ((m/s)²/Hz)")
    ax_psd.legend()
    ax_psd.grid(True, which="both", alpha=0.3)
    fig_psd.tight_layout()
    axes[0].set_xlabel("Seconds from start")

    axes[1].set_title("Last 120 seconds")
    axes[1].set_xlabel("Seconds relative to window end")

    for ax in axes:
        ax.set_ylabel("Velocity (µm/s)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()

plt.show()