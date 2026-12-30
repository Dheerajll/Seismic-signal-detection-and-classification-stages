from obspy import read_inventory, UTCDateTime

inv = read_inventory("../stage_zero/response/kkn_all_response_epochs.xml")

for start in ["2020-12-07T00:00:00"]:
    t0 = UTCDateTime(start)
    t1 = t0 + 1800

    for channel in ["BHZ", "BHN", "BHE"]:
        matches = [
            ch
            for net in inv if net.code == "NK"
            for sta in net if sta.code == "KKN"
            for ch in sta
            if ch.code == channel and ch.location_code == ""
            and (ch.start_date is None or ch.start_date <= t0)
            and (ch.end_date is None or ch.end_date >= t1)
        ]

        print(t0, channel, "covering epochs:", len(matches))
        for ch in matches:
            print("  start:", ch.start_date,
                  "end:", ch.end_date,
                  "sample rate:", ch.sample_rate)