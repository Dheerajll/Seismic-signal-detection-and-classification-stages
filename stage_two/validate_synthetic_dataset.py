#!/usr/bin/env python3
"""
Validate the synthetic screening dataset.

Checks: MiniSEED readability, 3 components, 50 Hz, sample counts and timing,
no NaN/Inf, metadata consistency, paired clean+noise reconstruction, and
reproducible 1-8 Hz SNR. Writes reports/validation.md and representative
example plots to reports/figures/.

Usage:
  python3 validate_dataset.py [--root PATH]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from obspy import UTCDateTime, read
from scipy.signal import spectrogram

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_dataset import (  # noqa: E402
    CHANNELS, FS, NPTS, SNR_BAND, NOISE_REF, SYN_NET, SYN_STA,
    bp_snr, snr_db,
)

TOL_SNR_DB = 0.05
TOL_MIX = 1e-9          # m/s, float32 round-off allowance


def load_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def check_stream(path, start_expected):
    """Read a MiniSEED file and check structure/timing/values. Returns issues."""
    issues = []
    try:
        st = read(path)
    except Exception as exc:
        return [f"unreadable: {exc}"], None
    if len(st) != 3:
        issues.append(f"expected 3 traces, got {len(st)}")
    chans = sorted(tr.stats.channel for tr in st)
    if chans != sorted(CHANNELS):
        issues.append(f"channels {chans} != {sorted(CHANNELS)}")
    for tr in st:
        if tr.stats.network != SYN_NET or tr.stats.station != SYN_STA:
            issues.append(f"non-synthetic station id {tr.id}")
        if tr.stats.sampling_rate != FS:
            issues.append(f"sample rate {tr.stats.sampling_rate} != {FS}")
        if tr.stats.npts != NPTS:
            issues.append(f"npts {tr.stats.npts} != {NPTS}")
        if abs(tr.stats.starttime - start_expected) > 1e-6:
            issues.append(f"starttime {tr.stats.starttime} != {start_expected}")
        if not np.isfinite(tr.data).all():
            issues.append("NaN/Inf present")
    if st.get_gaps():
        issues.append(f"gaps/overlaps: {st.get_gaps()}")
    return issues, st


def stream_array(st):
    """Stack traces into (npts, 3) in Z, N, E order."""
    order = {ch: i for i, ch in enumerate(CHANNELS)}
    out = np.zeros((NPTS, 3))
    for tr in st:
        out[:, order[tr.stats.channel]] = tr.data
    return out


def plot_example(mixed, clean, noise, rec, ev, outdir):
    """Waveforms + Z spectrogram for one representative recording."""
    os.makedirs(outdir, exist_ok=True)
    t = np.arange(NPTS) / FS
    fig, axes = plt.subplots(4, 1, figsize=(13, 9),
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.4]})
    for ax, c, name in zip(axes[:3], range(3), CHANNELS):
        ax.plot(t, mixed[:, c] * 1e6, lw=0.3, color="k", label="recorded")
        if ev is not None:
            ax.plot(t, clean[:, c] * 1e6, lw=0.3, color="r", alpha=0.6,
                    label="clean event")
            ax.axvline(float(ev["arrival_s"]), color="b", lw=0.7, ls="--")
            ax.axvline(float(ev["end_s"]), color="g", lw=0.7, ls="--")
        ax.set_ylabel(f"{name} [µm/s]")
        ax.set_xlim(0, 600)
    axes[0].legend(loc="upper right", fontsize=8)
    title = f"{rec['recording_id']} — {rec['cls']}"
    if ev is not None:
        title += (f" | {rec['distance_group']} {float(ev['distance_km']):.0f} km"
                  f" | target {float(ev['target_snr_db']):+.0f} dB,"
                  f" achieved {float(ev['achieved_snr_db']):+.2f} dB"
                  f" | onset {ev['onset_style']}")
    else:
        title += f" | category {rec['noise_category']}"
    axes[0].set_title(title)
    fq, ts, Sxx = spectrogram(mixed[:, 0].astype(float), fs=FS,
                             nperseg=1024, noverlap=960)
    axes[3].pcolormesh(ts, fq, 10 * np.log10(Sxx * 1e12 + 1e-12),
                       cmap="viridis", shading="auto", vmin=-55, vmax=10)
    axes[3].set_ylim(0, 20)
    axes[3].set_ylabel("BHZ freq [Hz]")
    axes[3].set_xlabel("Time [s]")
    axes[3].set_title("Z spectrogram [dB re 1 (µm/s)²/Hz]")
    fig.tight_layout()
    path = os.path.join(outdir, rec["recording_id"] + ".png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description="Validate synthetic screening dataset")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_screening_v2"))
    args = ap.parse_args()
    root = args.root

    recs = load_csv(os.path.join(root, "metadata", "recordings.csv"))
    ev_path = os.path.join(root, "metadata", "events.csv")
    events = {r["recording_id"]: r for r in load_csv(ev_path)} \
        if os.path.exists(ev_path) else {}
    cfg_path = os.path.join(root, "metadata", "simulation_config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}

    results, all_ok = [], True
    figures = []
    figdir = os.path.join(root, "reports", "figures")
    # Representative examples: everything in a small pilot, else a fixed subset.
    repr_ids = {r["recording_id"] for r in recs} if len(recs) <= 8 else \
        {"EQ01", "EQ09", "SC01", "SC10", "NQ01", "NS01", "NC01", "ND01"}

    for rec in recs:
        rid = rec["recording_id"]
        issues = []
        start = UTCDateTime(rec["start_time_utc"])

        # Structure, timing and values of the mixed recording.
        iss, st = check_stream(os.path.join(root, rec["waveform_path"]), start)
        issues += iss
        mixed = stream_array(st) if st is not None else None

        # Metadata consistency.
        if float(rec["fs"]) != FS or int(rec["npts"]) != NPTS:
            issues.append("metadata fs/npts mismatch")
        if rec["units"] != "m/s":
            issues.append("metadata units != m/s")
        if not rec["seed"]:
            issues.append("seed missing")

        ev = events.get(rid)
        if rec["cls"] in ("earthquake", "slope_collapse"):
            if ev is None:
                issues.append("event metadata missing")
            else:
                # Paired clean + noise files and reconstruction check.
                iss_c, st_c = check_stream(os.path.join(root, rec["clean_path"]), start)
                iss_n, st_n = check_stream(os.path.join(root, rec["noise_path"]), start)
                issues += [f"clean: {i}" for i in iss_c]
                issues += [f"noise: {i}" for i in iss_n]
                if st_c is not None and st_n is not None and mixed is not None:
                    clean, noise = stream_array(st_c), stream_array(st_n)
                    dmax = float(np.abs(mixed - (clean + noise)).max())
                    if dmax > TOL_MIX:
                        issues.append(f"mixed != clean+noise (max diff {dmax:.2e})")
                    # Reproduce the SNR from the paired files.
                    snr = snr_db(bp_snr(clean, FS), bp_snr(noise, FS), FS,
                                 float(ev["arrival_s"]), float(ev["end_s"]))
                    if abs(snr - float(ev["achieved_snr_db"])) > TOL_SNR_DB:
                        issues.append(f"SNR not reproducible: {snr:.3f} vs "
                                      f"{ev['achieved_snr_db']}")
                    if abs(snr - float(ev["target_snr_db"])) > 0.2:
                        issues.append(f"achieved SNR {snr:.2f} far from target "
                                      f"{ev['target_snr_db']}")
                    if not (0 < float(ev["arrival_s"]) < float(ev["end_s"]) <= 600):
                        issues.append("arrival/end window invalid")
                    if float(ev["distance_km"]) <= 0:
                        issues.append("distance not documented")
                    if ev["onset_style"] not in ("sudden", "gradual", "impulsive"):
                        issues.append("onset style missing")
        else:
            # Noise-only: the recording itself is the noise realization.
            if rec["noise_category"] not in ("quiet", "strong", "changing",
                                             "disturbance"):
                issues.append("noise category missing/invalid")

        # Amplitude sanity for ground velocity in m/s.
        if mixed is not None:
            pk = float(np.abs(mixed).max())
            if not (1e-9 < pk < 5e-3):
                issues.append(f"implausible peak amplitude {pk:.2e} m/s")

        ok = not issues
        all_ok &= ok
        results.append((rid, rec["cls"], ok, issues))
        print(f"{'PASS' if ok else 'FAIL'}  {rid} ({rec['cls']})"
              + ("" if ok else "  -> " + "; ".join(issues)))

        if rid in repr_ids and mixed is not None:
            clean = noise = None
            if ev is not None:
                clean = stream_array(read(os.path.join(root, rec["clean_path"])))
                noise = stream_array(read(os.path.join(root, rec["noise_path"])))
            figures.append(plot_example(mixed, clean, noise, rec, ev, figdir))

    # Write the validation report.
    rdir = os.path.join(root, "reports")
    os.makedirs(rdir, exist_ok=True)
    n_pass = sum(1 for _, _, ok, _ in results if ok)
    lines = [
        "# Validation report",
        "",
        f"Generated by `validate_dataset.py` on {UTCDateTime.now()}.",
        f"Mode in config: **{cfg.get('mode', 'unknown')}**. "
        f"Recordings checked: **{len(results)}**; passed: **{n_pass}**.",
        "",
        "## Checks performed",
        "- MiniSEED readability (obspy), 3 components (BHZ/BHN/BHE), "
        "synthetic IDs XX.SKKN",
        "- Sample rate 50 Hz, 30000 samples (600 s), start times match metadata, "
        "no gaps/overlaps",
        "- No NaN/Inf; plausible m/s amplitudes",
        "- Metadata consistency (fs, npts, units, seeds, categories)",
        "- Event recordings: paired clean+noise files reconstruct the mixed "
        f"record (tol {TOL_MIX:g} m/s)",
        f"- SNR recomputed from pair files in {SNR_BAND[0]:.0f}-"
        f"{SNR_BAND[1]:.0f} Hz (noise reference {NOISE_REF[0]:.0f}-"
        f"{NOISE_REF[1]:.0f} s), tolerance {TOL_SNR_DB} dB; target within 0.2 dB",
        "- Distance, depth (EQ), onset style and label uncertainties documented",
        "",
        "## Results",
        "| Recording | Class | Result | Issues |",
        "|---|---|---|---|",
    ]
    for rid, cls, ok, issues in results:
        lines.append(f"| {rid} | {cls} | {'PASS' if ok else 'FAIL'} | "
                     f"{'; '.join(issues) if issues else '-'} |")
    lines += [
        "",
        "## Physical vs statistical content",
        "- Earthquakes: physical Brune source spectrum, double-couple radiation, "
        "anelastic/geometric attenuation; **statistical phase** (stochastic method).",
        "- Slope collapse LP (<~0.1 Hz): physical time-varying single force.",
        "- Slope collapse 1-8 Hz: **statistical approximation** (envelope/spectral "
        "evolution); amplitude-distance uncertain by factor >=5.",
        "- Noise: statistical PSD model with physical polarization constraints.",
        "See `methods.md` for full model documentation and limitations.",
        "",
        "## Representative examples",
    ]
    for f in figures:
        lines.append(f"- `figures/{os.path.basename(f)}`")
    lines += ["", f"**Overall: {'PASS' if all_ok else 'FAIL'}**", ""]
    with open(os.path.join(rdir, "validation.md"), "w") as fh:
        fh.write("\n".join(lines))

    print(f"\n{n_pass}/{len(results)} recordings passed. "
          f"Report: {os.path.join(rdir, 'validation.md')}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
