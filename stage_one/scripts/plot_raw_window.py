from obspy import read, UTCDateTime
import matplotlib.pyplot as plt
from scipy.signal import periodogram
from scipy.signal import welch
import numpy as np
path = ("../stage_zero/response/cal_block_5/kkn_20200706.mseed").strip()

start = UTCDateTime("2020-07-06T00:00:00Z")
end = UTCDateTime("2020-07-06T00:30:00Z")

stream = read(
    path,
    starttime=start,
    endtime=end,
    network="NK",
    station="KKN",
    channel="BHZ"
)
stream = stream.select(
    network="NK",
    station="KKN",
    channel="BHZ"
)
print("Number of traces:", len(stream))

for tr in stream:
    print(
        tr.id,
        tr.stats.starttime,
        tr.stats.endtime,
        tr.stats.npts,
        tr.stats.sampling_rate
    )

print("Gaps/overlaps:", stream.get_gaps())

if len(stream) != 1:
    raise ValueError("Expected one continuous BHZ trace.")

trace = stream[0]

mean_counts = trace.data.mean()
centered = trace.data.astype(float) - mean_counts

frequency, power = welch(
    centered,
    fs=trace.stats.sampling_rate,
    nperseg=20000,
    nfft=20000
)
for target in [0.0075, 0.01, 0.0125]:
    i = np.argmin(np.abs(frequency - target))

    print(
        f"{frequency[i]:.4f} Hz",
        f"{power[i]:.2f} counts²/Hz"
    )

print("Samples:", len(centered))
print("Sample rate:", trace.stats.sampling_rate)
print("Implied FFT length:", round(
    trace.stats.sampling_rate / (frequency[1] - frequency[0])
))
print("PSD frequency spacing:",
      frequency[1] - frequency[0], "Hz")

print("Mean:", mean_counts, "counts")

print("Channel:", trace.id)
print("Sample rate:", trace.stats.sampling_rate, "Hz")
print("Samples:", trace.stats.npts)

# plt.figure()
# plt.semilogy(frequency[1:], power[1:])
# plt.xlabel("Frequency (Hz)")
# plt.ylabel("PSD (counts²/Hz)")
# plt.title("Raw BHZ — Frequency content")
# plt.grid(alpha=0.3)
# plt.axvline(10, color="purple", linestyle="--", label="10 Hz")
# plt.axvline(20, color="orange", linestyle="--", label="20 Hz")
# plt.xlim(0.0025, 0.1)
# plt.axvline(
#     0.01,
#     color="green",
#     linestyle="--",
#     label="0.01 Hz"
# )

# plt.legend()
# plt.tight_layout()
fs = trace.stats.sampling_rate

plt.figure()

plt.semilogy(frequency[1:], power[1:])
plt.xlim(0.0025, 0.1)
plt.axvline(0.01, color="green", linestyle="--")

plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (counts²/Hz)")
plt.title("30-minute Welch PSD")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()