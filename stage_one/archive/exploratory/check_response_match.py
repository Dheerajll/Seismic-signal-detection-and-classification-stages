from obspy import read_inventory, UTCDateTime

inventory = read_inventory(
    "../stage_zero/response/kkn_all_response_epochs.xml"
)

seed_id = input("Channel ID (NET.STA.LOC.CHA): ").strip()
start = UTCDateTime(input("Eligible start UTC: ").strip())
end = UTCDateTime(input("Eligible end UTC: ").strip())

if end <= start:
    raise ValueError("End must be after start.")

matches = []

for network in inventory:
    for station in network:
        for channel in station:
            channel_id = ".".join([
                network.code,
                station.code,
                channel.location_code,
                channel.code,
            ])

            if channel_id != seed_id:
                continue

            if channel.start_date and channel.start_date >= end:
                continue

            if channel.end_date and channel.end_date < start:
                continue

            matches.append(channel)

if len(matches) != 1:
    print("CHECK: Missing or ambiguous response epoch")
else:
    channel = matches[0]

    covers_window = (
        (channel.start_date is None or channel.start_date <= start)
        and
        (channel.end_date is None or channel.end_date >= end)
    )

    if covers_window and channel.response is not None:
        print("PASS: Response metadata covers this window")
        print("Response start:", channel.start_date)
        print("Response end:", channel.end_date)
    else:
        print("CHECK: Incomplete response or epoch coverage")