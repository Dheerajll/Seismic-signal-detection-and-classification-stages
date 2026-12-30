from test_time_protection import load_blocks

blocks = load_blocks()

calibration = sorted(
    (start, end)
    for role, start, end in blocks
    if role == "calibration"
)

print("Calibration blocks:", len(calibration))

for i, (start, end) in enumerate(calibration, 1):
    print(i, start.isoformat(), end.isoformat())