from pathlib import Path
import csv
from datetime import datetime, timezone

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = (
    Path.cwd()
    / "outputs/detector_tests/injection_recovery"
    / "20210112_lta_update_comparison_v1"
)
SUMMARY_CSV = ROOT / "event_summary.csv"
CANDIDATES_CSV = ROOT / "candidate_catalogues.csv"
SETTINGS_CSV = ROOT / "settings.csv"
OUTPUT_PNG = ROOT / "first_injection_lta_policy_comparison.png"

DAY_START = datetime(2021, 1, 12, tzinfo=timezone.utc)
POLICY_ORDER = ("rolling", "frozen", "partial_bleed")
METHOD_ORDER = ("A", "B", "C")
POLICY_COLORS = {
    "rolling": "#2878B5",
    "frozen": "#D1495B",
    "partial_bleed": "#3A923A",
}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def seconds_from_midnight(text):
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return (value - DAY_START).total_seconds()


summary = read_csv(SUMMARY_CSV)
candidates = read_csv(CANDIDATES_CSV)
settings_rows = read_csv(SETTINGS_CSV)

# Choose the earliest 0 dB injected event, regardless of method or policy.
zero_db_rows = [
    row for row in summary if float(row["target_snr_db"]) == 0.0
]
if not zero_db_rows:
    raise ValueError("No 0 dB rows found in event_summary.csv")

first_event = min(zero_db_rows, key=lambda row: float(row["arrival_s"]))
recording_id = first_event["recording_id"]
event_type = first_event["event_type"]
arrival_s = float(first_event["arrival_s"])
duration_s = float(first_event["event_duration_s"])
event_end_s = arrival_s + duration_s

# Settings are constant across LTA policies for each method.
settings_by_method = {}
for row in settings_rows:
    settings_by_method[row["method"]] = row

# Keep only the injected 0 dB candidate intervals for this first event's
# local time window. The extra two minutes on either side show nearby triggers.
window_start_s = max(0.0, arrival_s - 120.0)
window_end_s = event_end_s + 120.0
wanted_run = "snr_0_db"

candidate_intervals = {}
for method in METHOD_ORDER:
    for policy in POLICY_ORDER:
        matching = []
        for row in candidates:
            if (
                row["method"] != method
                or row["policy"] != policy
                or row["run"] != wanted_run
            ):
                continue

            start_s = seconds_from_midnight(row["start_utc"])
            end_s = seconds_from_midnight(row["end_utc"])
            if start_s <= window_end_s and end_s >= window_start_s:
                matching.append((start_s, end_s))
        candidate_intervals[(method, policy)] = matching

rows_to_plot = [
    (method, policy)
    for method in METHOD_ORDER
    for policy in POLICY_ORDER
]

fig, ax = plt.subplots(figsize=(16, 8))
y_positions = list(range(len(rows_to_plot)))

for y, (method, policy) in zip(y_positions, rows_to_plot):
    setting = settings_by_method[method]
    label = (
        f"{method} · {policy}   "
        f"STA {float(setting['sta_s']):g}s, "
        f"LTA {float(setting['lta_s']):g}s, "
        f"{float(setting['low_hz']):g}–{float(setting['high_hz']):g} Hz, "
        f"ON {float(setting['on']):g}, OFF {float(setting['off']):g}"
    )
    ax.text(
        -0.02, y, label,
        transform=ax.get_yaxis_transform(),
        ha="right", va="center", fontsize=8,
    )

    for start_s, end_s in candidate_intervals[(method, policy)]:
        left = max(start_s, window_start_s)
        right = min(end_s, window_end_s)
        ax.barh(
            y,
            right - left,
            left=left,
            height=0.48,
            color=POLICY_COLORS[policy],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.plot(
            [left, right], [y, y],
            linestyle="none", marker="|", markersize=12,
            color="black", markeredgewidth=1.2,
        )

# Shade the injected event's labeled interval and mark its start and end.
ax.axvspan(
    arrival_s, event_end_s,
    color="#F2C14E", alpha=0.24, zorder=0,
)
ax.axvline(arrival_s, color="#9A6700", linestyle="--", linewidth=1.5)
ax.axvline(event_end_s, color="#9A6700", linestyle=":", linewidth=1.5)

ax.set_yticks(y_positions)
ax.set_yticklabels([""] * len(y_positions))
ax.invert_yaxis()
ax.set_xlim(window_start_s, window_end_s)
ax.set_xlabel("Minutes after 2021-01-12 00:00 UTC")
ax.set_title(
    f"First injected recording: {recording_id} ({event_type}), 0 dB\n"
    f"Shaded region = labeled event; bars = detected candidate intervals"
)
ax.grid(axis="x", alpha=0.25)

tick_start = int(np.ceil(window_start_s / 60.0))
tick_end = int(np.floor(window_end_s / 60.0))
ticks = np.arange(tick_start, tick_end + 1) * 60.0
ax.set_xticks(ticks)
ax.set_xticklabels([f"{tick / 60.0:g}" for tick in ticks])

legend_items = [
    Patch(
        facecolor=POLICY_COLORS[policy],
        edgecolor="black",
        label=policy.replace("_", " "),
    )
    for policy in POLICY_ORDER
]
legend_items.extend([
    Line2D(
        [0], [0], color="#9A6700", linestyle="--",
        label="injected event start",
    ),
    Line2D(
        [0], [0], color="#9A6700", linestyle=":",
        label="injected event end",
    ),
])
ax.legend(handles=legend_items, loc="lower right", fontsize=8)

fig.subplots_adjust(left=0.43, right=0.98, top=0.88, bottom=0.12)
#fig.savefig(OUTPUT_PNG, dpi=160)
plt.show()

print(f"recording_id={recording_id}")
print(f"event_start_min={arrival_s / 60.0:.3f}")
print(f"event_end_min={event_end_s / 60.0:.3f}")
print(f"plot={OUTPUT_PNG}")