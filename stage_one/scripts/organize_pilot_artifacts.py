import csv
import hashlib
import json
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from obspy import read
from scipy.signal import welch

from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window

base = Path("outputs/pilot_readback")
stem = "kkn_20201207_bhz_filter_c"

mseed = base / f"{stem}.mseed"
sidecar = base / f"{stem}.json"

manifest_path = Path("outputs/manifest.tsv")
figure_path = Path("outputs/figures") / f"{stem}_diagnostics.png"

if manifest_path.exists() or figure_path.exists():
    raise FileExistsError("Artifact already exists. Inspect it first.")

metadata = json.loads(sidecar.read_text())

if metadata["units"] != "m/s":
    raise ValueError("Unexpected corrected units")

if not all(metadata["readback_checks"].values()):
    raise ValueError("Pilot read-back checks failed")

# Read the existing corrected pilot.
stream = read(str(mseed), format="MSEED")

if len(stream) != 1:
    raise ValueError("Expected one corrected trace")

corrected = stream[0]

# Read the same approved raw window through the guard.
start = utc("2020-12-07T00:00:00Z")

raw = load_calibration_window(
    filepath=Path(
        "../stage_zero/response/cal_block_7/kkn_20201207.mseed"
    ),
    channel_id="NK.KKN..BHZ",
    start=start,
    end=start + timedelta(minutes=30),
    blocks=load_blocks(),
)

if (
    corrected.id != raw.id
    or corrected.stats.npts != raw.stats.npts
    or corrected.stats.starttime.ns != raw.stats.starttime.ns
    or corrected.stats.sampling_rate != raw.stats.sampling_rate
):
    raise ValueError("Raw and corrected traces do not align")

fs = raw.stats.sampling_rate

# Plot the same interior interval for both traces.
a = int(480 * fs)
b = int(600 * fs)
t = np.arange(a, b) / fs

fig, axes = plt.subplots(2, 2, figsize=(12, 7))

axes[0, 0].plot(t, raw.data[a:b])
axes[0, 0].set_title("Raw waveform")
axes[0, 0].set_ylabel("Counts")

axes[0, 1].plot(t, corrected.data[a:b])
axes[0, 1].set_title("Filter C waveform")
axes[0, 1].set_ylabel("Velocity (m/s)")

for ax in axes[0]:
    ax.set_xlabel("Seconds from window start")

edge = int(120 * fs)

for ax, trace, title, units in [
    (axes[1, 0], raw, "Raw PSD", "counts²/Hz"),
    (axes[1, 1], corrected, "Corrected PSD", "(m/s)²/Hz"),
]:
    f, psd = welch(
        trace.data[edge:-edge].astype(float),
        fs=fs,
        nperseg=20000,
        noverlap=10000,
    )

    ax.loglog(f[1:], psd[1:])
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(units)

for ax in axes.flat:
    ax.grid(True, which="both", alpha=0.3)

fig.suptitle("NK.KKN..BHZ — December 7, 2020 pilot")
fig.tight_layout()

figure_path.parent.mkdir(parents=True, exist_ok=True)

with figure_path.open("xb") as f:
    fig.savefig(f, format="png", dpi=180)

plt.close(fig)

# Index the saved pilot and its provenance.
row = {
    "channel": metadata["channel"],
    "start_utc": metadata["start_utc"],
    "end_utc_exclusive": metadata["end_utc_exclusive"],
    "units": metadata["units"],
    "sample_rate_hz": metadata["sample_rate_hz"],
    "npts": metadata["npts"],
    "filter": metadata["filter"],
    "miniseed": str(mseed),
    "provenance": str(sidecar),
    "response_sha256": metadata["response_sha256"],
    "miniseed_sha256": hashlib.sha256(
        mseed.read_bytes()
    ).hexdigest(),
}

with manifest_path.open("x", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=row.keys(), delimiter="\t"
    )
    writer.writeheader()
    writer.writerow(row)

print("Manifest:", manifest_path)
print("Figure:", figure_path)
print("Pilot samples:", corrected.stats.npts)