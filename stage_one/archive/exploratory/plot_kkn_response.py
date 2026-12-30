from obspy import read_inventory
import numpy as np
import matplotlib.pyplot as plt

inv = read_inventory(
    "../stage_zero/response/kkn_all_response_epochs.xml"
)

# Inspect the first listed BHZ response epoch
channels = inv.select(
    network="NK", station="KKN", channel="BHZ"
)

channel = channels[0][0][0]

print("Channel:", channel.code)
print("Epoch:", channel.start_date, "to", channel.end_date)
print("Sensitivity:", channel.response.instrument_sensitivity.value)

frequency = np.logspace(-2, 1.3, 500)

response = channel.response.get_evalresp_response_for_frequencies(
    frequency,
    output="VEL"
)

plt.loglog(frequency, np.abs(response))
plt.xlabel("Frequency (Hz)")
plt.ylabel("Response [counts / (m/s)]")
plt.title("NK.KKN BHZ instrument response")
plt.grid(True, which="both")
sensitivity = channel.response.instrument_sensitivity

print("Reference frequency:", sensitivity.frequency, "Hz")
print("Sensitivity:", sensitivity.value)

plt.axvline(
    sensitivity.frequency,
    color="red",
    linestyle="--",
    label="Reference frequency"
)
plt.legend()
plt.axvline(
    0.244,
    color="red",
    linestyle="--",
    label="Raw PSD peak"
)
response_at_peak = channel.response.get_evalresp_response_for_frequencies(
    [0.244], output="VEL"
)[0]

sensitivity = channel.response.instrument_sensitivity.value

ratio = abs(response_at_peak) / sensitivity

print("Response at 0.244 Hz:", abs(response_at_peak))
print("Ratio to reference sensitivity:", ratio)
response_high = channel.response.get_evalresp_response_for_frequencies(
    [10.0], output="VEL"
)[0]

print("Ratio at 10 Hz:", abs(response_high) / sensitivity)

plt.axvline(
    10,
    color="purple",
    linestyle="--",
    label="10 Hz"
)

response_20 = channel.response.get_evalresp_response_for_frequencies(
    [20.0], output="VEL"
)[0]

print("Ratio at 20 Hz:", abs(response_20) / sensitivity)

plt.axvline(20, color="orange", linestyle="--", label="20 Hz")
plt.legend()

plt.show()