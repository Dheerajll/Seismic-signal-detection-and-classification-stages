from obspy import read_inventory, UTCDateTime
import numpy as np
import matplotlib.pyplot as plt

inv = read_inventory(
    "../stage_zero/response/kkn_all_response_epochs.xml"
)

time = UTCDateTime("2020-07-06T00:00:00Z")
frequency = np.logspace(-2, 1, 250)
curves = {}
for component in ["BHZ", "BHN", "BHE"]:
    seed_id = f"NK.KKN..{component}"

    response = inv.get_response(seed_id, time)

    values = response.get_evalresp_response_for_frequencies(
        frequency, output="VEL"
    )

    sensitivity = response.instrument_sensitivity.value
    relative = np.abs(values) / sensitivity
    curves[component] = relative
    plt.loglog(frequency, relative, label=component)
for component in ["BHN", "BHE"]:
    difference = np.max(
        np.abs(curves[component] - curves["BHZ"])
    )

    print(f"{component} vs BHZ:", difference)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Relative sensitivity")
plt.title("KKN component responses")
plt.legend()
plt.grid(True, which="both")
plt.tight_layout()
plt.show()