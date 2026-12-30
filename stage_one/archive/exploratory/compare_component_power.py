from datetime import timedelta
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
from scipy.signal import spectrogram
from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window

blocks = load_blocks()

dates = [
    ("2020-07-06", "../stage_zero/response/cal_block_5/kkn_20200706.mseed"),
    ("2020-12-07", "../stage_zero/response/cal_block_7/kkn_20201207.mseed"),
]
fig, ax = plt.subplots(figsize=(10, 5))
for date, filepath in dates:
    for hour in ["00", "01"]:
        start = utc(f"{date}T{hour}:00:00Z")
        end = start + timedelta(minutes=30)

        for channel in ["BHZ"]:
            trace = load_calibration_window(
                filepath=filepath,
                channel_id=f"NK.KKN..{channel}",
                start=start,
                end=end,
                blocks=blocks,
                expected_rate=50.0,
            )

            f, t, psd_segments = spectrogram(
                trace.data.astype(float),
                fs=50,
                window="hann",
                nperseg=20000,
                noverlap=10000,
                detrend="constant",
                scaling="density",
                mode="psd",
            )

            df = f[1] - f[0]

            power = np.sum(
                psd_segments[(f >= 15) & (f < 20), :],
                axis=0,
            ) * df

            ax.semilogy(
            t / 60,
            power,
            marker="o",
            label=f"{date} {hour}:00",
            )

            strongest = np.argmax(power)

            print(
                f"{date} {hour}:00 | "
                f"segments={len(power)} | "
                f"min={power.min():.2f} | "
                f"median={np.median(power):.2f} | "
                f"max={power.max():.2f} counts² | "
                f"peak center={t[strongest] / 60:.1f} min"
            )
ax.set_xlabel("Segment center (minutes into window)")
ax.set_ylabel("15–20 Hz power (counts²)")
ax.set_title("High-frequency power over time")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.show()