import numpy as np
from obspy import read_inventory, UTCDateTime

inv = read_inventory("../stage_zero/response/kkn_all_response_epochs.xml")
time = UTCDateTime("2020-07-06T00:00:00")
frequencies = np.geomspace(0.01, 10, 250)

responses = {}
for channel in ["BHZ", "BHN", "BHE"]:
    response = inv.get_response(f"NK.KKN..{channel}", time)
    responses[channel] = response.get_evalresp_response_for_frequencies(
        frequencies, output="VEL"
    )

for channel in ["BHN", "BHE"]:
    ratio = responses[channel] / responses["BHZ"]
    gain_difference = np.max(np.abs(np.abs(ratio) - 1))
    phase_difference = np.max(np.abs(np.angle(ratio, deg=True)))

    print(channel, "max relative gain difference:", gain_difference)
    print(channel, "max phase difference (degrees):", phase_difference)