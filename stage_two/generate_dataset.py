#!/usr/bin/env python3
"""
Generate the synthetic screening dataset for slope-collapse detector screening
at reference station NK.KKN (Kakani, Nepal).

48 three-component recordings, 600 s each, 50 Hz, ground velocity in m/s,
MiniSEED format with clearly synthetic station identifiers (XX.SKKN).

Classes:
  * 12 earthquakes  : stochastic point-source simulation (Brune omega-square
                      source + double-couple radiation + path attenuation;
                      Boore, 2003). Physically motivated amplitude spectra,
                      random phase (statistical time series).
  * 12 slope collapses: hybrid model. Long-period (<~0.1 Hz) time-varying
                      single force (physical, near/large events only).
                      1-8 Hz band: statistical envelope/spectral-evolution
                      approximation informed by published observations
                      (Surinach 2005; Hibert 2011/2014; Provost 2018;
                      Farin 2019). LABELLED simplified synthetic approximation.
  * 24 noise-only   : frequency-dependent ambient noise (microseisms, cultural,
                      wind/tilt) in four categories, 6 recordings each.

Workflow: --pilot generates 6 recordings; --full generates all 48 (the pilot
recordings are regenerated bit-identically because seeds are fixed per plan
index). This dataset is for INITIAL SCREENING of poor detector settings only.

Usage:
  python3 generate_dataset.py --pilot
  python3 generate_dataset.py --full
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.ndimage import uniform_filter1d
import obspy
from obspy import Stream, Trace, UTCDateTime

# ----------------------------------------------------------------------
# Global configuration
# ----------------------------------------------------------------------
FS = 50.0
DURATION = 600.0
NPTS = int(FS * DURATION)
SNR_BAND = (1.0, 8.0)            # Hz, band for all SNR calculations
NOISE_REF = (20.0, 120.0)        # s, event-free noise reference window
BASE_SEED = 20261228
BASE_START = UTCDateTime("2026-12-28T00:00:00.000Z")

# Clearly synthetic identifiers; orientation follows the verified KKN convention.
SYN_NET, SYN_STA, SYN_LOC = "XX", "SKKN", "00"
CHANNELS = ("BHZ", "BHN", "BHE")

# Authoritative reference metadata, verified 2026-12-28 via EarthScope FDSN:
# https://service.earthscope.org/fdsnws/station/1/query?network=NK&station=KKN&level=channel&format=text
KKN_REFERENCE = {
    "network": "NK", "station": "KKN", "name": "Kakani, Nepal",
    "latitude": 27.8, "longitude": 85.279, "elevation_m": 2042.0,
    "sensor": "Guralp CMG-3T", "sample_rate_hz": 50.0,
    "channels": {
        "BHZ": {"azimuth": 0.0, "dip": -90.0},
        "BHN": {"azimuth": 0.0, "dip": 0.0},
        "BHE": {"azimuth": 90.0, "dip": 0.0},
    },
    "scale": 6.36672e8, "scale_freq_hz": 0.05, "scale_units": "m/s",
    "verified_source": "EarthScope FDSN station service",
    "verified_date": "2026-12-28",
    "note": "Reference only. All waveforms here are synthetic (XX.SKKN); "
            "no real KKN recordings were accessed.",
}

# Crustal path model (homogeneous approximation; documented limitation).
VP, VS = 5800.0, 3400.0          # m/s
RHO = 2700.0                     # kg/m^3
Q0, Q_ALPHA = 150.0, 0.6         # Q(f) = Q0 * f^Q_ALPHA
SNR_LEVELS = (-6.0, 0.0, 6.0)
DIST_GROUPS = ("near", "regional")

MODEL_EQ = "stochastic_point_source_Brune_Boore2003_v1"
MODEL_SC = "hybrid_singleforce_LP_plus_statistical_HF_v1"
MODEL_NOISE = "psd_shaped_ambient_noise_v1"


# ----------------------------------------------------------------------
# Generic signal helpers
# ----------------------------------------------------------------------
def bandpass(x, fs, lo, hi, order=4):
    """Zero-phase Butterworth bandpass."""
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def shaped_noise(n, fs, asd_func, rng):
    """Gaussian noise with one-sided amplitude spectral density asd_func(f)."""
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    gain = asd_func(f) / np.sqrt(2.0 / fs)
    gain[0] = 0.0
    return np.fft.irfft(spec * gain, n=n)


def spindle(t, tau, a=2.0):
    """Gamma-like fusiform envelope, unit peak at t=tau."""
    e = np.zeros_like(t)
    m = t > 0
    e[m] = (t[m] / tau) ** a * np.exp(a * (1.0 - t[m] / tau))
    return e


def surge_envelope(n, fs, corr_s, sigma, rng):
    """Smoothed log-normal amplitude fluctuation (granular surges / gusts)."""
    g = gaussian_filter1d(rng.standard_normal(n), sigma=corr_s * fs)
    g /= g.std() + 1e-12
    return np.exp(sigma * g - 0.5 * sigma ** 2)


def cos_taper(n, frac):
    w = np.ones(n)
    k = max(1, int(frac * n))
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, k)))
    w[:k], w[-k:] = ramp, ramp[::-1]
    return w


def add_at(data, seg, t0, fs):
    """Add a segment into the record at time t0 (s), clipping at edges."""
    i0 = int(round(t0 * fs))
    i1 = min(i0 + len(seg), len(data))
    j0 = max(0, -i0)
    i0 = max(0, i0)
    if i1 > i0:
        data[i0:i1] += seg[j0:j0 + (i1 - i0)]


def band_rms(x_bp, fs, t0, t1):
    """RMS of an already bandpassed trace within [t0, t1] seconds."""
    return float(np.sqrt(np.mean(x_bp[int(t0 * fs):int(t1 * fs)] ** 2)))


def snr_db(clean_bp, noise_bp, fs, arr_s, end_s):
    """SNR in dB: signal window RMS vs fixed event-free noise window RMS."""
    sig = band_rms(clean_bp, fs, arr_s, end_s)
    noi = band_rms(noise_bp, fs, *NOISE_REF)
    return 20.0 * np.log10(max(sig, 1e-30) / max(noi, 1e-30))


def bp_snr(x, fs):
    """Bandpass a record into the SNR band (float64 for stability)."""
    return bandpass(x.astype(np.float64), fs, *SNR_BAND)


# ----------------------------------------------------------------------
# Recording plan (fixed order so pilot and full share identical seeds)
# ----------------------------------------------------------------------
def build_plan():
    """Enumerate all 48 recordings with their scenario parameters."""
    plan = []
    for cls, prefix in (("earthquake", "EQ"), ("slope_collapse", "SC")):
        k = 0
        for dist in DIST_GROUPS:
            for snr in SNR_LEVELS:
                for scen in (1, 2):
                    k += 1
                    plan.append(dict(
                        recording_id=f"{prefix}{k:02d}", cls=cls,
                        distance_group=dist, target_snr_db=snr, scenario=scen,
                        onset_style=("sudden" if scen == 1 else "gradual")
                        if cls == "slope_collapse" else ""))
    for cat, prefix in (("quiet", "NQ"), ("strong", "NS"),
                        ("changing", "NC"), ("disturbance", "ND")):
        for k in range(1, 7):
            plan.append(dict(recording_id=f"{prefix}{k:02d}", cls="noise",
                             distance_group="", target_snr_db=None,
                             scenario=k, onset_style="", noise_category=cat))
    # Independent seed per recording, derived reproducibly from the base seed.
    children = np.random.SeedSequence(BASE_SEED).spawn(len(plan))
    for i, p in enumerate(plan):
        p["seed"] = int(children[i].generate_state(1, dtype=np.uint32)[0])
        p["start_time"] = BASE_START + i * 900.0
    return plan


PILOT_IDS = ("EQ01", "EQ09", "SC01", "SC10", "NQ01", "ND01")


# ----------------------------------------------------------------------
# Ambient noise (frequency-dependent, component-specific)
# ----------------------------------------------------------------------
def _log_bump(f, f0, amp, width_dec):
    lf = np.log10(np.maximum(f, 1e-5))
    return amp * np.exp(-0.5 * ((lf - np.log10(f0)) / width_dec) ** 2)


def microseism_asd(f):
    """Ocean microseism ASD in m/s/sqrt(Hz): hum + primary + secondary."""
    return 1e-6 * (_log_bump(f, 0.025, 0.50, 0.30)
                   + _log_bump(f, 0.070, 0.55, 0.09)
                   + _log_bump(f, 0.170, 1.50, 0.13))


def cultural_asd(f):
    a = 0.055e-6 / (1.0 + (f / 14.0) ** 3)
    return a / (1.0 + (0.8 / np.maximum(f, 1e-4)) ** 2)


def wind_tilt_asd(f):
    a = 0.045e-6 * (0.1 / np.maximum(f, 0.008)) ** 1.35
    return a * np.exp(-0.5 * (f / 0.45) ** 2)


NOISE_CATEGORY_PARAMS = {
    # multipliers on (microseism, cultural, wind)
    "quiet":       dict(micro=0.8, cult=0.30, wind=0.40, modulate=False),
    "strong":      dict(micro=1.4, cult=2.20, wind=1.80, modulate=False),
    "changing":    dict(micro=1.0, cult=1.00, wind=1.00, modulate=True),
    "disturbance": dict(micro=0.9, cult=0.60, wind=0.70, modulate=False),
}


def synth_noise(rng, category):
    """Three-component ambient noise with realistic polarization."""
    n = NPTS
    p = NOISE_CATEGORY_PARAMS[category]
    data = np.zeros((n, 3))

    # Microseisms: retrograde Rayleigh (Z/radial quadrature) + Love on H.
    mz = shaped_noise(n, FS, microseism_asd, rng) * p["micro"]
    radial = 0.72 * np.imag(hilbert(mz)) #type:ignore
    az = np.deg2rad(rng.uniform(0, 360))
    data[:, 0] += mz + 0.15 * shaped_noise(n, FS, microseism_asd, rng) * p["micro"]
    data[:, 1] += radial * np.cos(az) + 0.30 * shaped_noise(n, FS, microseism_asd, rng) * p["micro"]
    data[:, 2] += radial * np.sin(az) + 0.30 * shaped_noise(n, FS, microseism_asd, rng) * p["micro"]

    # Cultural noise: partially common across channels, activity modulation.
    if p["modulate"]:
        act = gaussian_filter1d(rng.standard_normal(n), sigma=120.0 * FS)
        act = np.clip(1.2 + 1.1 * act / (act.std() + 1e-12), 0.25, 2.6)
    else:
        act = np.full(n, 1.0)
    common = shaped_noise(n, FS, cultural_asd, rng)
    for c, w in enumerate((0.90, 1.00, 0.95)):
        ind = shaped_noise(n, FS, cultural_asd, rng)
        data[:, c] += w * p["cult"] * act * (0.55 * common + 0.85 * ind)

    # Wind / tilt on horizontals with gusts.
    gust = surge_envelope(n, FS, corr_s=60.0, sigma=0.55, rng=rng)
    for c in (1, 2):
        data[:, c] += p["wind"] * gust * shaped_noise(n, FS, wind_tilt_asd, rng)

    # Short non-event disturbances for the disturbance category.
    if category == "disturbance":
        for _ in range(int(rng.integers(3, 7))):
            t0 = rng.uniform(30, DURATION - 120)
            kind = rng.choice(["vehicle", "machinery", "spikes", "gust"])
            if kind == "vehicle":
                add_at(data, make_vehicle(rng, rng.uniform(30, 90),
                                          rng.uniform(0.6, 1.5) * 1e-6), t0, FS)
            elif kind == "machinery":
                add_at(data, make_machinery(rng, rng.uniform(10, 30),
                                            rng.uniform(0.5, 1.2) * 1e-6), t0, FS)
            elif kind == "spikes":
                for _ in range(int(rng.integers(2, 6))):
                    i = int((t0 + rng.uniform(0, 5)) * FS)
                    if i < n:
                        data[i, rng.integers(0, 3)] += rng.choice([-1, 1]) * rng.uniform(3, 10) * 1e-6
            else:
                add_at(data, make_gust_burst(rng, rng.uniform(20, 60),
                                             rng.uniform(1, 3) * 1e-6), t0, FS)
    return data


def make_vehicle(rng, dur, peak):
    """Traffic-like gliding harmonic tremor (non-event disturbance)."""
    n = int(dur * FS)
    t = np.arange(n) / FS
    f0 = 6.0 + 5.0 * np.sin(np.pi * t / dur) ** 2 \
        + 0.3 * gaussian_filter1d(rng.standard_normal(n), sigma=2 * FS)
    ph = 2 * np.pi * np.cumsum(f0) / FS
    sig = np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph)
    sig *= 1.0 + 0.25 * np.sin(2 * np.pi * 3.1 * t)
    sig += 0.35 * bandpass(rng.standard_normal(n), FS, 3.0, 16.0)
    sig *= np.sin(np.pi * t / dur) ** 1.5
    sig *= peak / (np.abs(sig).max() + 1e-12)
    seg = np.zeros((n, 3))
    for c, w in enumerate((0.50, 1.00, 0.85)):
        seg[:, c] = w * np.roll(sig, c)
    return seg


def make_machinery(rng, dur, peak):
    """Narrow-band machinery burst with slight frequency drift."""
    n = int(dur * FS)
    t = np.arange(n) / FS
    f0 = rng.uniform(8, 15) + 0.5 * np.sin(2 * np.pi * t / dur)
    ph = 2 * np.pi * np.cumsum(f0) / FS
    sig = np.sin(ph) + 0.3 * np.sin(2 * ph)
    sig += 0.2 * bandpass(rng.standard_normal(n), FS, 5, 20)
    env = np.minimum(1, np.minimum(t, dur - t) / 3.0)
    sig *= env
    sig *= peak / (np.abs(sig).max() + 1e-12)
    return np.column_stack([0.8 * sig, sig, 0.9 * sig])


def make_gust_burst(rng, dur, peak):
    """Strong wind gust: low-frequency horizontal burst."""
    n = int(dur * FS)
    t = np.arange(n) / FS
    env = np.sin(np.pi * t / dur) ** 2
    seg = np.zeros((n, 3))
    for c in (1, 2):
        seg[:, c] = env * bandpass(rng.standard_normal(n), FS, 0.05, 1.5, order=2)
    seg *= peak / (np.abs(seg).max() + 1e-12)
    return seg


# ----------------------------------------------------------------------
# Earthquake: stochastic point-source simulation (Boore 2003 style)
# ----------------------------------------------------------------------
def moment_tensor_unit(strike_deg, dip_deg, rake_deg):
    """Unit double-couple moment tensor, x=N, y=E, z=down (Aki & Richards)."""
    s, d, l = np.radians([strike_deg, dip_deg, rake_deg])
    Mxx = -(np.sin(d) * np.cos(l) * np.sin(2 * s) + np.sin(2 * d) * np.sin(l) * np.sin(s) ** 2)
    Mxy = (np.sin(d) * np.cos(l) * np.cos(2 * s) + 0.5 * np.sin(2 * d) * np.sin(l) * np.sin(2 * s))
    Mxz = -(np.cos(d) * np.cos(l) * np.cos(s) + np.cos(2 * d) * np.sin(l) * np.sin(s))
    Myy = (np.sin(d) * np.cos(l) * np.sin(2 * s) - np.sin(2 * d) * np.sin(l) * np.cos(s) ** 2)
    Myz = -(np.cos(d) * np.cos(l) * np.sin(s) - np.cos(2 * d) * np.sin(l) * np.cos(s))
    Mzz = np.sin(2 * d) * np.sin(l)
    return np.array([[Mxx, Mxy, Mxz], [Mxy, Myy, Myz], [Mxz, Myz, Mzz]])


def geom_spreading(R_m):
    """Body-wave 1/R to 50 km, then surface-wave-like 1/sqrt(R*50km)."""
    return 1.0 / R_m if R_m < 50e3 else 1.0 / np.sqrt(R_m * 50e3)


def stochastic_phase(rng, T, fc, M0, rad, v, R_m, kappa):
    """One seismic phase: windowed noise shaped to the target velocity ASD."""
    n = max(int(T * FS), 32)
    f = np.fft.rfftfreq(n, 1.0 / FS)
    Q = Q0 * np.maximum(f, 0.01) ** Q_ALPHA
    vf = ((2 * np.pi * f) * M0 / (1 + (f / fc) ** 2)
          * rad / (4 * np.pi * RHO * v ** 3)
          * geom_spreading(R_m)
          * np.exp(-np.pi * f * R_m / (Q * v))
          * np.exp(-np.pi * kappa * f) * 2.0)   # free-surface factor ~2
    vf[0] = 0.0
    rms_th = float(np.sqrt(np.trapezoid(vf ** 2, f)))
    car = shaped_noise(n, FS, lambda ff: np.interp(ff, f, vf), rng)
    t = np.arange(n) / FS
    env = spindle(t, tau=T / 3.0, a=2.0)
    car *= env
    car *= rms_th / (np.sqrt(np.mean(car ** 2)) + 1e-30)
    return car


def synth_earthquake(rng, distance_group):
    """Return (clean_segment_at_P, params, tP, tS, end_rel_to_P)."""
    if distance_group == "near":
        dist = rng.uniform(5, 30)
        depth = rng.uniform(2, 15)
        mw = rng.uniform(1.5, 3.2)
    else:
        dist = rng.uniform(30, 150)
        depth = rng.uniform(5, 35)
        mw = rng.uniform(3.0, 4.8)
    strike, dip, rake = rng.uniform(0, 360), rng.uniform(20, 90), rng.uniform(-180, 180)
    backaz = rng.uniform(0, 360)
    stress_drop = 10 ** rng.uniform(6.0, 7.0)     # Pa (10-100 bar)
    kappa = rng.uniform(0.02, 0.04)

    R_km = float(np.hypot(dist, depth))
    R_m = R_km * 1e3
    M0 = 10 ** (1.5 * mw + 9.1)                   # N.m
    fc = 0.49 * VS * (stress_drop / M0) ** (1 / 3)
    tP, tS = R_m / VP, R_m / VS

    # Far-field radiation from the moment tensor along the source->station ray.
    az_s = np.radians(backaz + 180.0)
    gamma = np.array([dist / R_km * np.cos(az_s), dist / R_km * np.sin(az_s),
                      -depth / R_km])              # N, E, down
    M = moment_tensor_unit(strike, dip, rake)
    Mg = M @ gamma
    gMg = float(gamma @ Mg)
    aP = gMg * gamma                               # P polarization vector
    aS = Mg - gMg * gamma                          # S polarization vector
    radP, radS = abs(gMg), float(np.linalg.norm(aS))
    dirP = aP / (radP + 1e-12)
    dirS = aS / (radS + 1e-12)

    TP = 1.0 / fc + 0.03 * R_km
    TS = 1.0 / fc + 0.05 * R_km
    cP = stochastic_phase(rng, TP, fc, M0, radP, VP, R_m, kappa)
    cS = stochastic_phase(rng, TS, fc, M0, radS, VS, R_m, kappa)

    # Exponentially decaying scattered coda after S.
    tau_c = rng.uniform(12, 30)
    nc = int(3 * tau_c * FS)
    coda = bandpass(rng.standard_normal(nc), FS, 1.0, 10.0)
    coda *= np.exp(-np.arange(nc) / FS / tau_c)
    coda *= 0.12 * np.sqrt(np.mean(cS ** 2)) / (np.sqrt(np.mean(coda ** 2)) + 1e-30)

    # Assemble relative to the P arrival; Z positive up (flip down component).
    total = int((tS - tP + TS + 3 * tau_c) * FS) + 16
    seg = np.zeros((total, 3))
    def to_nez(vec3):
        return np.array([vec3[0], vec3[1], -vec3[2]])
    add_at(seg, cP[:, None] * to_nez(dirP), 0.0, FS)
    add_at(seg, cS[:, None] * to_nez(dirS), tS - tP, FS)
    add_at(seg, np.column_stack([coda, coda, coda]) *
           np.array([0.8, 1.0, 0.9]), tS - tP + TS / 3, FS)
    seg *= cos_taper(len(seg), 0.02)[:, None]

    end_rel = (tS - tP) + 3 * tau_c
    params = dict(mw=round(mw, 2), M0_Nm=M0, stress_drop_Pa=stress_drop,
                  fc_Hz=round(fc, 3), strike_deg=round(strike, 1),
                  dip_deg=round(dip, 1), rake_deg=round(rake, 1),
                  backazimuth_deg=round(backaz, 1), kappa_s=round(kappa, 4),
                  Q=f"{Q0} f^{Q_ALPHA}", vp_m_s=VP, vs_m_s=VS,
                  tP_s=round(tP, 3), tS_s=round(tS, 3),
                  coda_tau_s=round(tau_c, 1))
    return seg, params, dist, depth, tP, end_rel


# ----------------------------------------------------------------------
# Slope collapse: hybrid LP single force + statistical HF approximation
# ----------------------------------------------------------------------
SC_BANDS = (
    ((0.5, 1.8), (0.70, 1.00, 0.90)),
    ((1.8, 4.0), (0.90, 1.00, 1.00)),
    ((4.0, 9.0), (1.15, 1.00, 0.95)),
    ((9.0, 18.0), (1.30, 0.90, 0.85)),
)


def _sc_impact(seg, t0, dur, amp, rng, lo, hi):
    """One discrete block impact within the flow (statistical HF)."""
    ni = int(dur * FS)
    ti = np.arange(ni) / FS
    env = spindle(ti, tau=0.22 * dur, a=2.2)
    car = bandpass(rng.standard_normal(ni), FS, lo, hi)
    car /= car.std() + 1e-12
    pol = rng.normal(size=3)
    pol[0] *= 1.25
    pol /= np.linalg.norm(pol)
    add_at(seg, amp * env[:, None] * car[:, None] * pol, t0, FS)

def estimate_sc_end(signal):
    # Measure energy in the detector's frequency range.
    filtered = bandpass(signal, FS, *SNR_BAND)
    energy = np.mean(filtered ** 2, axis=1)

    # Smooth over two seconds to avoid individual zero crossings.
    window = round(2 * FS)
    smooth_energy = uniform_filter1d(
        energy, size=window, mode="constant"
    )
    envelope = np.sqrt(np.maximum(smooth_energy, 0))

    peak = envelope.max()

    if peak <= 0:
        raise ValueError("Empty SC signal")

    # Find the last point above 5% of peak amplitude.
    above = np.flatnonzero(envelope >= 0.05 * peak)
    end_index = int(above[-1]) + 1

    if end_index >= len(signal) - window:
        raise ValueError("SC signal needs a longer ending")

    return end_index / FS


def synth_landslide(rng, distance_group, onset_style):
    """Return (clean segment starting at HF arrival, params, end_rel)."""
    if distance_group == "near":
        dist = rng.uniform(5, 30)
        volume = 10 ** rng.uniform(3.0, 6.0)      # m^3
        D = rng.uniform(30, 150)                  # main-phase duration, s
    else:
        # Regional distances only valid for large collapses (documented).
        dist = rng.uniform(30, 150)
        volume = 10 ** rng.uniform(6.0, 8.0)
        D = rng.uniform(60, 240)
    sudden = onset_style == "sudden"
    slope_az = rng.uniform(0, 360)

    n = int(1.6 * D * FS)
    t = np.arange(n) / FS
    seg = np.zeros((n, 3))

    # Statistical HF model: band carriers x evolving envelopes (simplified
    # synthetic approximation in 1-8 Hz; see reports/methods.md).
    if sudden:
        taus = (0.45 * D, 0.22 * D, 0.14 * D, 0.07 * D)
        shapes = (1.8, 2.2, 2.4, 2.6)
        band_scale = (1.0, 1.0, 0.80, 0.60)
    else:
        taus = (0.50 * D, 0.40 * D, 0.30 * D, 0.18 * D)
        shapes = (1.4, 1.5, 1.7, 1.9)
        band_scale = (1.15, 1.0, 0.50, 0.25)

    main_env = spindle(t, taus[1], shapes[1])
    for k, ((lo, hi), wch) in enumerate(SC_BANDS):
        env = spindle(t, taus[k], shapes[k]) * band_scale[k]
        if k == 2:
            env += 0.30 * spindle(t, 0.85 * D, 3.0) * band_scale[k]
        if k == 3:
            env = (0.9 * spindle(t, taus[3], shapes[3])
                   + 0.18 * spindle(t, 0.80 * D, 3.5)) * band_scale[k]
        if k in (0, 1, 2):
            env = env * surge_envelope(n, FS, corr_s=2.5, sigma=0.45, rng=rng)
        # Path attenuation per band (surface-wave-like spreading from 1 km).
        fc_band = np.sqrt(lo * hi)
        Qb = Q0 * fc_band ** Q_ALPHA
        att = np.exp(-np.pi * fc_band * dist * 1e3 / (Qb * VS)) / np.sqrt(max(dist, 1.0))
        common = bandpass(rng.standard_normal(n), FS, lo, hi)
        for c in range(3):
            ind = bandpass(rng.standard_normal(n), FS, lo, hi)
            car = 0.80 * common + 0.60 * ind
            car /= car.std() + 1e-12
            seg[:, c] += wch[c] * env * car * att

    # Detachment burst (sudden) or weak precursory cracking (gradual).
    if sudden:
        for _ in range(int(rng.integers(3, 7))):
            _sc_impact(seg, rng.uniform(0, 0.05 * D), rng.uniform(1.0, 3.0),
                       rng.uniform(0.5, 0.9), rng, 3.0, 18.0)
    else:
        for _ in range(int(rng.integers(0, 3))):
            _sc_impact(seg, rng.uniform(0, 0.2 * D), rng.uniform(0.8, 2.0),
                       rng.uniform(0.1, 0.25), rng, 2.0, 8.0)

    # Block impacts riding the flow envelope.
    p = main_env / (main_env.sum() + 1e-12)
    n_imp = int(D / (6 if sudden else 12))
    if n_imp > 0:
        for idx in rng.choice(n, size=n_imp, replace=False, p=p):
            _sc_impact(seg, idx / FS, rng.uniform(0.8, 2.5),
                       rng.uniform(0.10, 0.40), rng, 4.0, 18.0)

    seg *= cos_taper(n, 0.12)[:, None]

    # Absolute amplitude proxy at 1 km, then SNR scaling fixes the level.
    # Order-of-magnitude only (Farin et al. 2019); uncertainty factor >= 5.
    v1km = 2e-6 * (volume / 1e3) ** (1 / 3)       # m/s
    seg *= v1km / (np.abs(seg).max() + 1e-30)

    # Physical long-period single force (near, large events only; <~0.1 Hz).
    lp_used = False
    if distance_group == "near" and volume > 1e5:
        lp_used = True
        mass = 2000.0 * volume
        amax = rng.uniform(0.5, 2.0)
        T_lp = rng.uniform(20, 60)
        nlp = int(T_lp * FS)
        tl = np.arange(nlp) / FS
        # Smooth acceleration then braking force history (net impulse ~ 0).
        g = gaussian_filter1d((tl > T_lp * 0.15) & (tl < T_lp * 0.55),
                              sigma=0.08 * T_lp * FS).astype(float)
        F = mass * amax * (g - np.roll(g, int(0.4 * T_lp * FS)))
        R_m = dist * 1e3
        u = F / (4 * np.pi * RHO * VS ** 2 * R_m)   # far-field displacement
        v_lp = np.gradient(u, 1 / FS)
        azr = np.radians(slope_az)
        lp = np.zeros((nlp, 3))
        lp[:, 1] = v_lp * np.cos(azr)
        lp[:, 2] = v_lp * np.sin(azr)
        lp[:, 0] = 0.3 * v_lp
        add_at(seg, lp, 0.0, FS)

    # Event end: HF envelope falls below 5% of its peak.
 #  Estimate the end from the smoothed signal level.
    end_rel = estimate_sc_end(seg)

    params = dict(volume_m3=volume, onset_style=onset_style,
                  main_duration_s=round(D, 1), slope_azimuth_deg=round(slope_az, 1),
                  lp_single_force=lp_used,
                  hf_model="statistical_envelope_approximation",
                  amplitude_proxy="v1km=2e-6*(V/1e3)^(1/3) m/s",
                  path=f"exp(-pi f R/(Q VS))/sqrt(R_km), Q={Q0} f^{Q_ALPHA}",
                  valid_hf_band_Hz=[1.0, 18.0],
                  label_uncertainty="HF amplitude-distance uncertain by factor >=5; "
                                    "onset pick uncertain (gradual more than sudden)")
    return seg, params, dist, end_rel


# ----------------------------------------------------------------------
# MiniSEED output
# ----------------------------------------------------------------------
def make_stream(data_m_s, start, fs=FS):
    """Build a 3-component obspy Stream in m/s with synthetic identifiers."""
    st = Stream()
    for c, ch in enumerate(CHANNELS):
        tr = Trace(data=np.ascontiguousarray(data_m_s[:, c], dtype=np.float32))
        tr.stats.network, tr.stats.station = SYN_NET, SYN_STA
        tr.stats.location, tr.stats.channel = SYN_LOC, ch
        tr.stats.sampling_rate = fs
        tr.stats.starttime = start
        st += tr
    return st


def write_mseed(st, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    st.write(path, format="MSEED", encoding="FLOAT32", reclen=4096)


# ----------------------------------------------------------------------
# Main generation routine
# ----------------------------------------------------------------------
def generate_recording(p, root):
    """Synthesize one recording, write MiniSEED + pair files, return metadata."""
    rng = np.random.default_rng(np.random.SeedSequence(p["seed"]))
    cls = p["recording_id"][:2]
    noise = synth_noise(rng, p.get("noise_category", "quiet")
                        if cls in ("NQ", "NS", "NC", "ND")
                        else rng.choice(["quiet", "strong", "changing"],
                                        p=[0.4, 0.3, 0.3]))
    clean = np.zeros_like(noise)
    ev = None

    if cls == "EQ":
        # Place the P arrival inside the record, leaving room for coda.
        seg, params, dist, depth, tP, end_rel = synth_earthquake(
            rng, p["distance_group"])
        # Leave room for the complete simulated signal.
        latest_arrival = DURATION - len(seg) / FS - 20

        if latest_arrival < 180:
            raise ValueError("Recording is too short for this SC signal")

        arr = rng.uniform(180, latest_arrival)
        add_at(clean, seg, arr, FS)
        origin = arr - tP
        ev = dict(event_type="earthquake", model_name=MODEL_EQ,
                  origin_s=origin, arrival_s=arr, end_s=arr + end_rel,
                  distance_km=dist, depth_km=depth, source_params=params,
                  arrival_unc_s=0.3, end_unc_s=15.0, amplitude_unc_factor=2.0,
                  onset_style="impulsive",
                  label_notes="P onset impulsive; end = S + 3 coda tau (approx)")
    elif cls == "SC":
        seg, params, dist, end_rel = synth_landslide(
            rng, p["distance_group"], p["onset_style"])
        arr = rng.uniform(180, max(181, DURATION - end_rel - 30))
        add_at(clean, seg, arr, FS)
        origin = arr - dist * 1e3 / VS
        ev = dict(event_type="slope_collapse", model_name=MODEL_SC,
                  origin_s=origin, arrival_s=arr, end_s=arr + end_rel,
                  distance_km=dist, depth_km=0.0, source_params=params,
                  arrival_unc_s=2.0 if p["onset_style"] == "sudden" else 15.0,
                  end_unc_s=20.0, amplitude_unc_factor=5.0,
                  onset_style=p["onset_style"],
                  label_notes="HF onset emergent; end = 5% envelope threshold; "
                              "1-8 Hz content is a statistical approximation")
    else:
        arr = None

    # Scale the clean event to the target SNR in the 1-8 Hz band.
    scale, achieved = 1.0, None
    if ev is not None:
        clean_bp, noise_bp = bp_snr(clean, FS), bp_snr(noise, FS)
        s0 = snr_db(clean_bp, noise_bp, FS, ev["arrival_s"], ev["end_s"])
        scale = 10 ** ((p["target_snr_db"] - s0) / 20.0)
        clean *= scale
        achieved = snr_db(bp_snr(clean, FS), noise_bp, FS,
                          ev["arrival_s"], ev["end_s"])
        ev.update(target_snr_db=p["target_snr_db"], achieved_snr_db=achieved,
                  amplitude_scale=scale)

    mixed = noise + clean
    start = p["start_time"]
    sub = {"EQ": "earthquake", "SC": "slope_collapse"}.get(cls, "noise")
    wpath = os.path.join(root, "waveforms", sub, p["recording_id"] + ".mseed")
    write_mseed(make_stream(mixed, start), wpath)

    cpath = npath = ""
    if ev is not None:
        # Keep clean signal and noise realization for paired checks.
        cpath = os.path.join(root, "waveforms", "pairs",
                             p["recording_id"] + "_clean.mseed")
        npath = os.path.join(root, "waveforms", "pairs",
                             p["recording_id"] + "_noise.mseed")
        write_mseed(make_stream(clean, start), cpath)
        write_mseed(make_stream(noise, start), npath)

    rec = dict(recording_id=p["recording_id"], cls=sub,
               distance_group=p["distance_group"],
               noise_category=p.get("noise_category", ""),
               scenario=p["scenario"], onset_style=p["onset_style"],
               target_snr_db=p["target_snr_db"], achieved_snr_db=achieved,
               amplitude_scale=scale if ev else "",
               seed=p["seed"], base_seed=BASE_SEED,
               start_time_utc=str(start), fs=FS, npts=NPTS,
               channels=";".join(CHANNELS), units="m/s",
               duration_s=DURATION,
               model_name=ev["model_name"] if ev else MODEL_NOISE,
               waveform_path=os.path.relpath(wpath, root),
               clean_path=os.path.relpath(cpath, root) if cpath else "",
               noise_path=os.path.relpath(npath, root) if npath else "")
    return rec, ev


def write_metadata(root, plan, recs, events, mode):
    """Write recordings.csv, events.csv and simulation_config.json."""
    mdir = os.path.join(root, "metadata")
    os.makedirs(mdir, exist_ok=True)

    with open(os.path.join(mdir, "recordings.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)

    if events:
        rows = []
        for p, ev in events:
            start = p["start_time"]
            rows.append(dict(
                recording_id=p["recording_id"], event_type=ev["event_type"],
                model_name=ev["model_name"],
                origin_time_utc=str(start + ev["origin_s"]),
                arrival_time_utc=str(start + ev["arrival_s"]),
                end_time_utc=str(start + ev["end_s"]),
                origin_s=round(ev["origin_s"], 3),
                arrival_s=round(ev["arrival_s"], 3),
                end_s=round(ev["end_s"], 3),
                distance_km=round(ev["distance_km"], 2),
                depth_km=ev["depth_km"],
                source_params_json=json.dumps(ev["source_params"]),
                target_snr_db=ev["target_snr_db"],
                achieved_snr_db=round(ev["achieved_snr_db"], 3),
                amplitude_scale=ev["amplitude_scale"],
                seed=p["seed"], onset_style=ev["onset_style"],
                arrival_unc_s=ev["arrival_unc_s"], end_unc_s=ev["end_unc_s"],
                amplitude_unc_factor=ev["amplitude_unc_factor"],
                label_notes=ev["label_notes"]))
        with open(os.path.join(mdir, "events.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    cfg = dict(
        title="Synthetic screening dataset for slope-collapse detection at NK.KKN",
        purpose="Initial screening of poor STA/LTA detector settings only; "
                "final settings require approved real KKN calibration data.",
        mode=mode, generated_utc=str(UTCDateTime.now()),
        fs_hz=FS, duration_s=DURATION, npts=NPTS, units="m/s (ground velocity)",
        format="MiniSEED (FLOAT32 encoding, reclen 4096)",
        synthetic_station=dict(network=SYN_NET, station=SYN_STA,
                               location=SYN_LOC, channels=CHANNELS),
        kkn_reference_metadata=KKN_REFERENCE,
        snr=dict(band_hz=list(SNR_BAND), definition="20log10(RMS_signal_window / "
                 "RMS_noise_reference_window), zero-phase Butterworth order 4",
                 noise_reference_window_s=list(NOISE_REF),
                 levels_db=list(SNR_LEVELS)),
        distance_groups_km=dict(near=[5, 30], regional=[30, 150]),
        path_model=dict(vp_m_s=VP, vs_m_s=VS, rho_kg_m3=RHO,
                        Q=f"{Q0} f^{Q_ALPHA}",
                        spreading="1/R to 50 km then 1/sqrt(R*50km) (EQ); "
                                  "1/sqrt(R_km) with anelastic term (SC)"),
        models=dict(earthquake=MODEL_EQ, slope_collapse=MODEL_SC,
                    noise=MODEL_NOISE),
        valid_frequency_ranges=dict(
            earthquake="~0.3-20 Hz (stochastic, kappa-limited)",
            slope_collapse_LP="<~0.1 Hz (physical single force)",
            slope_collapse_HF="1-18 Hz statistical approximation; 1-8 Hz "
                              "amplitude/distance uncertain by factor >=5",
            noise="0.01-20 Hz"),
        base_seed=BASE_SEED,
        seed_derivation="np.random.SeedSequence(base_seed).spawn(48), plan order",
        noise_categories=NOISE_CATEGORY_PARAMS,
        plan=[{k: (str(v) if isinstance(v, UTCDateTime) else v)
               for k, v in p.items()} for p in plan],
        boundaries="No real KKN recordings, target events or embargoed "
                   "intervals accessed; existing project stages untouched.",
    )
    with open(os.path.join(mdir, "simulation_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2, default=str)


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic screening dataset")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true", help="6-recording pilot")
    g.add_argument("--full", action="store_true", help="all 48 recordings")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_screening_v2"), help="output root (synthetic_screening_v2/)")
    args = ap.parse_args()

    plan = build_plan()
    selected = [p for p in plan if p["recording_id"] in PILOT_IDS] \
        if args.pilot else plan
    mode = "pilot" if args.pilot else "full"

    recs, events = [], []
    import time
    t_start = time.time()
    for p in selected:
        rec, ev = generate_recording(p, args.root)
        recs.append(rec)
        if ev is not None:
            events.append((p, ev))
        extra = "" if ev is None else \
            f" | target {ev['target_snr_db']:+.0f} dB, achieved {ev['achieved_snr_db']:+.2f} dB"
        print(f"{p['recording_id']} ({rec['cls']}) written{extra}")
    write_metadata(args.root, plan, recs, events, mode)
    print(f"{mode}: {len(selected)} recordings in {time.time() - t_start:.1f} s "
          f"-> {args.root}")


if __name__ == "__main__":
    main()
