from pathlib import Path
from test_time_protection import load_blocks

root = Path("../stage_zero/response")
blocks = load_blocks()

calibration = sorted(
    (start, end)
    for role, start, end in blocks
    if role == "calibration"
)

for i, (start, end) in enumerate(calibration, 1):
    date = start.strftime("%Y%m%d")

    matches = sorted(
        root.glob(f"cal_block_*/kkn_{date}.mseed")
    )

    print(f"\nBlock {i} | {date}")

    if matches:
        for path in matches:
            print(" ", path)
    else:
        print("  No matching filename")