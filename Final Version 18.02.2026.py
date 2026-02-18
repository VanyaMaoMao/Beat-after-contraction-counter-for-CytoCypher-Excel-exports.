#!/usr/bin/env python
# coding: utf-8

# In[41]:


"""
Beat + after-contraction counter for CytoCypher Excel exports.

Goal:
- Separate MAIN beats from AFTER-contractions (secondary peaks after a main peak)
- Count main beats and compute BPM = (n_main / duration_s) * 60
- Return: BPM, n_main, n_after, a table, and an optional plot

"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Set

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.stats import median_abs_deviation


logger = logging.getLogger(__name__)


# =========================
# Configuration
# =========================

@dataclass(frozen=True)
class BeatCounterConfig:
    # Sensitivity: lower => more greedy for small peaks
    sensitivity: float = 1.2

    # Global rejection for very noisy files
    min_snr: float = 3.0

    # Ultra-sensitive peak detection (first pass)
    prom0: float = 0.002
    min_peak_distance_s: float = 0.015
    min_width_s: float = 0.008
    max_width_s: float = 0.70

    # Absolute floors for prominence thresholds
    min_main_prom: float = 0.012
    min_after_prom: float = 0.011

    # After-contraction window relative to a main beat
    min_after_delay_s: float = 0.07
    max_after_delay_s: float = 1.80
    max_after_delay_last_s: float = 1.20
    min_pre_main_gap_s: float = 0.07
    after_end_guard_s: float = 0.15

    # After-contraction must be weaker than main (prominence ratio)
    after_max_ratio: float = 0.85

    # Local noise-based gate for after candidates
    local_noise_factor_base: float = 4.0
    local_noise_factor_sens: float = 1.0

    # Shape check: peak should drop after itself
    shape_drop_frac: float = 0.30

    # Orientation selection (global, once per file)
    orient_edge_s: float = 0.25
    orient_min_sep_s: float = 0.08
    orient_n_events: int = 12
    orient_smooth_ms: float = 7.0
    orient_conf_min: float = 0.65

    # Plateau deduplication
    dedup_min_sep_s: float = 0.06

    # Plotting (visual reference)
    show_threshold_guides: bool = True  # draws horizontal lines at threshold values for visual reference


# =========================
# I/O
# =========================

def load_cytocypher_excel(file_path: str) -> Tuple[pd.DataFrame, List[str], float, float]:
    """
    Load a CytoCypher export with transient traces stored in columns starting with 'y '.
    Returns:
        df_sorted, y_cols, fs, t0
    """
    df = pd.read_excel(file_path)

    y_cols = [c for c in df.columns if str(c).startswith("y ")]
    if not y_cols:
        raise ValueError("No columns starting with 'y ' found. Export must contain transient traces.")

    fs = float(df["Sampling Frequency"].iloc[0]) if "Sampling Frequency" in df.columns else 250.0
    t0 = float(df["Begin (seconds)"].iloc[0]) if "Begin (seconds)" in df.columns else 0.0

    df = df.copy()
    if "Transientnumber" in df.columns:
        df["_tn"] = df["Transientnumber"].astype(str).str.extract(r"(\d+)").astype(int)
        df = df.sort_values("_tn")
    else:
        df["_tn"] = np.arange(len(df))

    return df, y_cols, fs, t0


# =========================
# Orientation + preprocessing
# =========================

def choose_orientation_make_peaks_positive(
    sig: np.ndarray,
    fs: float,
    edge_s: float = 0.25,
    min_sep_s: float = 0.08,
    n_events: int = 12,
    smooth_ms: float = 7.0,
    conf_min: float = 0.65,
    debug: bool = False,
) -> Tuple[np.ndarray, Dict]:
    """
    Decide whether to invert the signal so that contractions become POSITIVE peaks.
    Returns:
        sig_pos : raw signal possibly inverted (NOT baseline-shifted)
        meta    : decision details
    """
    sig = np.asarray(sig, dtype=float)
    n = len(sig)
    edge_n = int(edge_s * fs)

    if n < 2 * edge_n + 50:
        edge_n = max(0, min(edge_n, n // 10))

    core = sig[edge_n : n - edge_n] if (n - 2 * edge_n) > 50 else sig.copy()

    baseline = np.median(core)
    x = core - baseline

    # Light smoothing
    k = int(max(3, round((smooth_ms / 1000.0) * fs)))
    if k % 2 == 0:
        k += 1

    if k > 3:
        kernel = np.ones(k, dtype=float) / k
        xs = np.convolve(x, kernel, mode="same")
    else:
        xs = x

    abs_x = np.abs(xs)
    peaks, _ = find_peaks(abs_x, distance=int(min_sep_s * fs), width=2)

    meta = {
        "invert": None,
        "method": None,
        "vote_used": False,
        "vote_conf": None,
        "vote_median_sign": None,
    }

    def quick_score(sig_candidate: np.ndarray) -> float:
        s = np.asarray(sig_candidate, dtype=float).copy()
        s = s - np.percentile(s, 5)

        quiet_thr = np.percentile(s, 30)
        quiet = s[s <= quiet_thr]
        noise = median_abs_deviation(quiet, scale="normal")
        noise = float(noise) if noise > 1e-12 else 1e-12

        prom_thr = max(0.002, 3.0 * noise)
        pp, pr = find_peaks(s, prominence=prom_thr, distance=int(min_sep_s * fs), width=2)
        if len(pp) == 0:
            return 0.0

        proms = pr["prominences"]
        return float(len(pp) + (np.median(proms) / noise))

    # Vote-based decision
    if len(peaks) >= 3:
        idx = np.argsort(abs_x[peaks])[::-1]
        peaks_top = peaks[idx[: min(n_events, len(idx))]]

        # --- PATCH 1: magnitude-ratio override (more robust for sarcomere-length traces) ---
        # Sometimes there are many tiny spikes on one side, which can win a majority vote.
        # In those cases, trust the side with clearly larger typical magnitude.
        mag_ratio_trigger = 2.0  # increase to 2.5 if you still see wrong polarity sometimes

        vals = xs[peaks_top]
        pos = np.abs(vals[vals > 0])
        neg = np.abs(vals[vals < 0])

        if pos.size >= 3 and neg.size >= 3:
            pos_med = float(np.median(pos))
            neg_med = float(np.median(neg))

            if neg_med >= mag_ratio_trigger * pos_med:
                invert = True
                meta["invert"] = True
                meta["method"] = "magnitude_ratio"
                if debug:
                    logger.debug("[orientation] magnitude_ratio neg_med=%.4g pos_med=%.4g -> invert=True", neg_med, pos_med)
                return -sig, meta

            if pos_med >= mag_ratio_trigger * neg_med:
                invert = False
                meta["invert"] = False
                meta["method"] = "magnitude_ratio"
                if debug:
                    logger.debug("[orientation] magnitude_ratio pos_med=%.4g neg_med=%.4g -> invert=False", pos_med, neg_med)
                return sig, meta
        # --- END PATCH 1 ---
        
        
        votes = np.sign(xs[peaks_top])
        votes = votes[votes != 0]
        if len(votes) >= 3:
            med = np.sign(np.median(votes))
            conf = float(np.mean(votes == med))

            meta["vote_used"] = True
            meta["vote_conf"] = conf
            meta["vote_median_sign"] = float(med)

            if conf >= conf_min:
                invert = (med < 0)
                meta["invert"] = bool(invert)
                meta["method"] = "vote"
                if debug:
                    logger.debug("[orientation] vote med_sign=%+.0f conf=%.2f -> invert=%s", med, conf, invert)
                return (-sig if invert else sig), meta

    # Fallback: score both orientations
    score_keep = quick_score(sig)
    score_inv = quick_score(-sig)

    invert = (score_inv > score_keep)
    meta["invert"] = bool(invert)
    meta["method"] = "fallback_score"

    if debug:
        logger.debug("[orientation] fallback score_keep=%.2f score_inv=%.2f -> invert=%s", score_keep, score_inv, invert)

    return (-sig if invert else sig), meta


def baseline_shift_percentile(trace: np.ndarray, p: float = 5.0) -> np.ndarray:
    """Shift baseline by subtracting the p-th percentile (default p=5)."""
    tr = np.asarray(trace, dtype=float)
    return tr - np.percentile(tr, p)


def estimate_noise_mad(trace: np.ndarray) -> float:
    """Noise estimate using MAD from the bottom 30% of samples (baseline + noise)."""
    tr = np.asarray(trace, dtype=float)
    quiet_thr = np.percentile(tr, 30)
    quiet = tr[tr <= quiet_thr]
    if quiet.size >= 10:
        nm = median_abs_deviation(quiet, scale="normal")
    else:
        late = tr[int(0.70 * len(tr)) :]
        nm = median_abs_deviation(late, scale="normal") if late.size > 0 else 0.0
    return float(nm)


def build_concatenated_signal(
    df: pd.DataFrame,
    y_cols: List[str],
    fs: float,
    config: BeatCounterConfig,
    debug: bool = False,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, float, int]], Dict]:
    """
    Build a single concatenated signal from transient rows:
    - Decide orientation once (global)
    - Baseline shift each transient
    Returns:
        sig_concat
        seg_meta: (tid, start_idx, end_idx, noise_mad_t, seg_len)
        orient_meta
    """
    # Use first few transients to decide orientation
    sample_traces: List[np.ndarray] = []
    for _, row0 in df.head(5).iterrows():
        tr0 = row0[y_cols].values.astype(float)
        tr0 = tr0[~np.isnan(tr0)]
        if tr0.size > 0:
            sample_traces.append(tr0)

    if sample_traces:
        sig_sample = np.concatenate(sample_traces)
        sig_sample_pos, orient_meta = choose_orientation_make_peaks_positive(
            sig_sample,
            fs,
            edge_s=config.orient_edge_s,
            min_sep_s=config.orient_min_sep_s,
            n_events=config.orient_n_events,
            smooth_ms=config.orient_smooth_ms,
            conf_min=config.orient_conf_min,
            debug=debug,
        )
        invert_all = bool(orient_meta["invert"])
    else:
        orient_meta = {"invert": True, "method": "fallback_empty"}
        invert_all = True

    if debug:
        logger.debug("[orientation/global] invert_all=%s meta=%s", invert_all, orient_meta)

    segs: List[np.ndarray] = []
    seg_meta: List[Tuple[int, int, int, float, int]] = []
    offset = 0

    for tid, (_, row) in enumerate(df.iterrows()):
        trace = row[y_cols].values.astype(float)
        trace = trace[~np.isnan(trace)]
        if trace.size == 0:
            continue

        seg = (-trace) if invert_all else trace
        seg = baseline_shift_percentile(seg, p=5.0)

        nm = estimate_noise_mad(seg)

        segs.append(seg)
        seg_meta.append((tid, offset, offset + len(seg), nm, len(seg)))
        offset += len(seg)

    if not segs:
        return np.array([], dtype=float), [], orient_meta

    return np.concatenate(segs), seg_meta, orient_meta


def compute_global_snr(sig: np.ndarray) -> Tuple[float, float, float]:
    """SNR = MAD(signal) / MAD(quiet bottom 30%)."""
    sig = np.asarray(sig, dtype=float)
    quiet_thr = np.percentile(sig, 30)
    quiet = sig[sig <= quiet_thr]
    noise_mad = median_abs_deviation(quiet, scale="normal") if quiet.size > 0 else 0.0
    signal_mad = median_abs_deviation(sig, scale="normal")
    snr = (signal_mad / noise_mad) if noise_mad > 0 else np.inf
    return float(snr), float(noise_mad), float(signal_mad)


# =========================
# Detection helpers
# =========================

def passes_drop_dynamic(
    sig: np.ndarray,
    pk: int,
    fs: float,
    prom: float,
    width_s: float,
    shape_drop_frac: float = 0.30,
    min_pts: int = 8,
) -> bool:
    """
    Soft shape check:
    - For wider peaks, evaluate the decay later (window depends on width).
    - If there is not enough data for the window, do not reject the peak.
    """
    sig = np.asarray(sig, dtype=float)
    n = len(sig)
    i = int(pk)

    post_start_s = max(0.05, min(0.35, 0.5 * float(width_s)))
    post_end_s = min(0.60, post_start_s + 0.25)

    a = i + int(round(post_start_s * fs))
    b = i + int(round(post_end_s * fs))
    if a < n - 1:
        b = min(b, n)
        if (b - a) >= min_pts:
            post_med = float(np.median(sig[a:b]))
            if (sig[i] - post_med) >= (shape_drop_frac * prom):
                return True

    # Earlier fallback window
    a = i + int(round(0.05 * fs))
    b = i + int(round(0.20 * fs))
    if a < n - 1:
        b = min(b, n)
        if (b - a) >= min_pts:
            post_med = float(np.median(sig[a:b]))
            if (sig[i] - post_med) >= (0.5 * shape_drop_frac * prom):
                return True

    # Compare to a pre-baseline segment
    pre_a = max(0, i - int(round(0.40 * fs)))
    pre_b = max(0, i - int(round(0.10 * fs)))
    if (pre_b - pre_a) >= min_pts:
        pre_med = float(np.median(sig[pre_a:pre_b]))
        if (sig[i] - pre_med) >= (0.5 * shape_drop_frac * prom):
            return True

    return True

def dedup_peaks_by_prom(peaks: List[int], prom_map: Dict[int, float], fs: float, min_sep_s: float) -> List[int]:
    """
    Remove duplicates caused by plateau-like peaks; keep the highest-prominence peak per local group.
    """
    peaks = sorted(set(int(p) for p in peaks))
    if not peaks:
        return []

    min_sep = int(round(min_sep_s * fs))
    kept: List[int] = []
    i = 0

    while i < len(peaks):
        j = i + 1
        group = [peaks[i]]

        while j < len(peaks) and (peaks[j] - peaks[i]) <= min_sep:
            group.append(peaks[j])
            j += 1

        best = max(group, key=lambda p: prom_map.get(int(p), 0.0))
        kept.append(int(best))
        i = j

    return sorted(set(kept))


def dedup_main_candidates(
    main_peaks: np.ndarray,
    main_proms: np.ndarray,
    main_widths: np.ndarray,
    main_tids: np.ndarray,
    fs: float,
    sep_mult: float = 1.25,
    sep_cap_s: float = 0.50,
    sep_min_s: float = 0.06,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Deduplicate main peaks that are too close to represent separate beats.
    Keeps the most prominent peak within each close group.

    Grouping distance is based on a typical peak width (median), capped to avoid merging true beats.
    """
    if main_peaks.size == 0:
        return main_peaks, main_proms, main_widths, main_tids

    order = np.argsort(main_peaks)
    p = main_peaks[order]
    pr = main_proms[order]
    wd = main_widths[order]
    td = main_tids[order]

    group_sep_s = max(sep_min_s, sep_mult * float(np.median(wd)))
    group_sep_s = min(group_sep_s, sep_cap_s)
    min_sep = int(round(group_sep_s * fs))

    keep_idx = []
    i = 0
    while i < len(p):
        j = i + 1
        best = i
        while j < len(p) and (p[j] - p[i]) <= min_sep:
            if pr[j] > pr[best]:
                best = j
            j += 1
        keep_idx.append(best)
        i = j

    keep_idx = np.array(keep_idx, dtype=int)
    return p[keep_idx], pr[keep_idx], wd[keep_idx], td[keep_idx]


def detect_raw_peaks(sig: np.ndarray, fs: float, config: BeatCounterConfig) -> Tuple[np.ndarray, Dict]:
    """Ultra-sensitive peak detection + width filtering."""
    sig = np.asarray(sig, dtype=float)
    min_dist = max(1, int(config.min_peak_distance_s * fs))

    raw_peaks, props = find_peaks(sig, prominence=config.prom0, distance=min_dist, width=2)
    if raw_peaks.size == 0:
        return raw_peaks, {}

    widths_s = props["widths"] / fs
    proms = props["prominences"]

    m = (widths_s >= config.min_width_s) & (widths_s <= config.max_width_s)
    raw_peaks = raw_peaks[m]
    widths_s = widths_s[m]
    proms = proms[m]

    return raw_peaks, {"proms": proms, "widths_s": widths_s}


def compute_prominence_thresholds(proms: np.ndarray, config: BeatCounterConfig) -> Tuple[float, float, Dict]:
    """
    Same logic as your working code:
    - strong_thr = max(min_main_prom, 0.5*p95)
    - weak_thr = max(min_after_prom, median(small) + sensitivity*MAD(small))
      where 'small' is the lower half of prominences
    - if weak_thr >= strong_thr -> weak_thr = 0.6*strong_thr
    """
    proms = np.asarray(proms, dtype=float)

    p95 = float(np.quantile(proms, 0.95))
    strong_thr = float(max(config.min_main_prom, 0.5 * p95))

    p50 = float(np.quantile(proms, 0.50))
    small = proms[proms <= p50]
    if small.size < 5:
        small = proms

    small_med = float(np.median(small))
    small_mad = median_abs_deviation(small, scale="normal") if small.size > 2 else float(np.median(np.abs(small - small_med)))
    weak_thr = float(max(config.min_after_prom, small_med + config.sensitivity * small_mad))

    if weak_thr >= strong_thr:
        weak_thr = float(0.6 * strong_thr)

    meta = {"p95": p95, "p50": p50, "small_med": small_med, "small_mad": float(small_mad)}
    return strong_thr, weak_thr, meta


def build_transient_id_vector(sig_len: int, seg_meta: List[Tuple[int, int, int, float, int]]) -> np.ndarray:
    trans_id = np.empty(sig_len, dtype=int)
    for tid, s, e, _, _ in seg_meta:
        trans_id[s:e] = tid
    return trans_id


def build_noise_vector(sig_len: int, seg_meta: List[Tuple[int, int, int, float, int]]) -> np.ndarray:
    noise_vec = np.zeros(sig_len, dtype=float)
    for _, s, e, nm, _ in seg_meta:
        noise_vec[s:e] = float(nm)
    return noise_vec


def find_after_contractions(
    *,
    fs: float,
    time: np.ndarray,
    sig: np.ndarray,
    raw_peaks: np.ndarray,
    proms: np.ndarray,
    widths_s: np.ndarray,
    main_peaks: np.ndarray,
    main_proms: np.ndarray,
    weak_peaks: np.ndarray,
    weak_proms: np.ndarray,
    weak_widths: np.ndarray,
    noise_vec: np.ndarray,
    strong_thr: float,
    weak_thr: float,
    config: BeatCounterConfig,
) -> List[int]:
    """
    Search after-contractions between:
    main beat -> next main beat (minus a gap), capped by max_after_delay_s,
    or for last main beat capped by max_after_delay_last_s.
    """
    if main_peaks.size == 0 or weak_peaks.size == 0:
        return []

    prom_map = {int(pk): float(pr) for pk, pr in zip(raw_peaks, proms)}

    # Sort weak peaks for window slicing
    worder = np.argsort(weak_peaks)
    weak_peaks = weak_peaks[worder]
    weak_proms = weak_proms[worder]
    weak_widths = weak_widths[worder]
    weak_times = time[weak_peaks]

    local_factor = config.local_noise_factor_base + config.local_noise_factor_sens * config.sensitivity

    after_set: Set[int] = set()
    t_end = float(time[-1]) - config.after_end_guard_s


    for i, (pk_m, pr_m) in enumerate(zip(main_peaks, main_proms)):
        t_main = float(time[pk_m])
        t_next = float(time[main_peaks[i + 1]]) if (i + 1) < len(main_peaks) else None

        win_start = t_main + config.min_after_delay_s
        if t_next is not None:
            win_end = min(t_main + config.max_after_delay_s, t_next - config.min_pre_main_gap_s, t_end)
        else:
            win_end = min(t_main + config.max_after_delay_last_s, t_end)


        if win_end <= win_start:
            continue

        nm = float(noise_vec[pk_m])
        local_thr = nm * local_factor

        # Preserve your behaviour: include weak_thr even though weak peaks already satisfy it
        min_after_prom_t = max(weak_thr, local_thr, config.min_after_prom)

        left = int(np.searchsorted(weak_times, win_start, side="left"))
        right = int(np.searchsorted(weak_times, win_end, side="right"))

        for pk_w, pr_w, wd_w in zip(weak_peaks[left:right], weak_proms[left:right], weak_widths[left:right]):
            if pr_w < min_after_prom_t:
                continue
            if pr_w > config.after_max_ratio * pr_m:
                continue

            if passes_drop_dynamic(
                sig=sig,
                pk=int(pk_w),
                fs=fs,
                prom=float(pr_w),
                width_s=float(wd_w),
                shape_drop_frac=config.shape_drop_frac,
            ):
                after_set.add(int(pk_w))

    after = dedup_peaks_by_prom(
        peaks=list(after_set),
        prom_map=prom_map,
        fs=fs,
        min_sep_s=config.dedup_min_sep_s,
    )
    return after


# =========================
# Output + Plotting
# =========================

def build_events_dataframe(
    time: np.ndarray,
    sig: np.ndarray,
    raw_peaks: np.ndarray,
    proms: np.ndarray,
    widths_s: np.ndarray,
    main_peaks: np.ndarray,
    main_proms: np.ndarray,
    main_widths: np.ndarray,
    main_tids: np.ndarray,
    after_peaks: List[int],
    trans_id: np.ndarray,
) -> pd.DataFrame:
    prom_map = {int(pk): float(pr) for pk, pr in zip(raw_peaks, proms)}
    width_map = {int(pk): float(wd) for pk, wd in zip(raw_peaks, widths_s)}

    rows: List[Dict] = []

    for pk, pr, wd, tid in zip(main_peaks, main_proms, main_widths, main_tids):
        rows.append(
            {
                "Time_s": float(time[pk]),
                "Type": "Main Beat",
                "Amp": float(sig[pk]),
                "Prom": float(pr),
                "Width_s": float(wd),
                "Transient": int(tid) + 1,
            }
        )

    for pk in sorted(after_peaks):
        rows.append(
            {
                "Time_s": float(time[pk]),
                "Type": "After-contraction",
                "Amp": float(sig[pk]),
                "Prom": float(prom_map[int(pk)]),
                "Width_s": float(width_map[int(pk)]),
                "Transient": int(trans_id[int(pk)]) + 1,
            }
        )

    if not rows:
        return pd.DataFrame(columns=["Time_s", "Type", "Amp", "Prom", "Width_s", "Transient"])

    return pd.DataFrame(rows).sort_values("Time_s").reset_index(drop=True)


def plot_events(
    *,
    time: np.ndarray,
    sig: np.ndarray,
    events: pd.DataFrame,
    file_name: str,
    bpm: float,
    n_main: int,
    n_after: int,
    snr: float,
    strong_thr: float,
    weak_thr: float,
    config: BeatCounterConfig,
) -> None:
    plt.figure(figsize=(16, 6))
    plt.plot(time, sig, color="black", alpha=0.6, lw=1, label="Signal")

    if not events.empty:
        m = events[events.Type == "Main Beat"]
        if not m.empty:
            plt.scatter(m.Time_s, m.Amp, s=60, label="Main beats")

        a = events[events.Type == "After-contraction"]
        if not a.empty:
            plt.scatter(a.Time_s, a.Amp, s=45, label="After-contractions")

    # Optional guides to match your screenshot style.
    # These thresholds are computed in PROMINENCE units; here they are drawn on the amplitude axis
    # as a visual reference (often similar scale after baseline shift, but not mathematically identical).
    if config.show_threshold_guides:
        plt.axhline(strong_thr, ls="--", alpha=0.35, label=f"Main thr (prom)={strong_thr:.3f}")
        plt.axhline(weak_thr, ls="-", alpha=0.25, label=f"Weak thr (prom)={weak_thr:.3f}")

    plt.title(
        f"{file_name} | BPM={bpm:.2f} | main={n_main} | after={n_after} | SNR={snr:.2f}"
    )
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (baseline-shifted, oriented)")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.1)
    plt.show()


# =========================
# Public entry point
# =========================

def count_beats_and_aftercontractions_from_excel(
    file_path: str,
    config: BeatCounterConfig = BeatCounterConfig(),
    show_plot: bool = True,
    debug: bool = False,
) -> Tuple[float, int, int, pd.DataFrame, Dict]:
    """
    INPUT:
      file_path: path to .xlsx export with 'y ' columns

    OUTPUT:
      bpm: float
      n_main: int
      n_after: int
      events_df: DataFrame with detected events
      meta: dict with thresholds, snr, duration, orientation decision, etc.
    """
    if debug:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s:%(name)s:%(message)s")

    df, y_cols, fs, t0 = load_cytocypher_excel(file_path)

    sig, seg_meta, orient_meta = build_concatenated_signal(df, y_cols, fs, config, debug=debug)
    empty = pd.DataFrame(columns=["Time_s", "Type", "Amp", "Prom", "Width_s", "Transient"])

    if sig.size == 0:
        meta = {"snr": np.nan, "duration_s": 0.0, "fs": fs, "n_main": 0, "n_after": 0,
                "config": asdict(config), "orientation": orient_meta}
        return 0.0, 0, 0, empty, meta

    time = t0 + np.arange(sig.size) / fs
    duration_s = float(sig.size / fs)

    snr, noise_mad, signal_mad = compute_global_snr(sig)
    if debug:
        logger.debug("SNR=%.2f noise_mad=%.6f signal_mad=%.6f duration_s=%.3f", snr, noise_mad, signal_mad, duration_s)

    if snr < config.min_snr:
        bpm = 0.0
        meta = {"snr": snr, "duration_s": duration_s, "fs": fs, "n_main": 0, "n_after": 0,
                "config": asdict(config), "orientation": orient_meta}
        if show_plot:
            plot_events(
                time=time, sig=sig, events=empty, file_name=os.path.basename(file_path),
                bpm=bpm, n_main=0, n_after=0, snr=snr, strong_thr=np.nan, weak_thr=np.nan, config=config
            )
        return bpm, 0, 0, empty, meta

    raw_peaks, props = detect_raw_peaks(sig, fs, config)
    if raw_peaks.size == 0:
        bpm = 0.0
        meta = {"snr": snr, "duration_s": duration_s, "fs": fs, "n_main": 0, "n_after": 0,
                "config": asdict(config), "orientation": orient_meta}
        if show_plot:
            plot_events(
                time=time, sig=sig, events=empty, file_name=os.path.basename(file_path),
                bpm=bpm, n_main=0, n_after=0, snr=snr, strong_thr=np.nan, weak_thr=np.nan, config=config
            )
        return bpm, 0, 0, empty, meta

    proms = np.asarray(props["proms"], dtype=float)
    widths_s = np.asarray(props["widths_s"], dtype=float)

    trans_id = build_transient_id_vector(sig_len=sig.size, seg_meta=seg_meta)
    peak_tid = trans_id[raw_peaks]

    strong_thr, weak_thr, thr_meta = compute_prominence_thresholds(proms, config)
    
    # --- PATCH 2: heavy-tail guard for strong_thr (prevents shoulders counted as main) ---
    # In rare files, prominence distribution is "heavy-tailed":
    # a few true beats have huge prominence, and many tiny peaks exist.
    # Then p95 can be small and strong_thr collapses to min_main_prom, letting shoulders pass as main.
    max_prom = float(np.max(proms))
    med_prom = float(np.median(proms))
    tail_ratio = max_prom / (med_prom + 1e-12)

    tail_ratio_trigger = 8.0          # if max >> median, we activate guard
    main_rel_prom_of_max = 0.22       # require main prominence to be at least this fraction of max

    if tail_ratio >= tail_ratio_trigger:
        strong_thr = max(strong_thr, main_rel_prom_of_max * max_prom)

    if debug:
        logger.debug(
            "[tail-guard] max_prom=%.4g med_prom=%.4g tail_ratio=%.2f -> strong_thr=%.4g",
            max_prom, med_prom, tail_ratio, strong_thr
        )
    # --- END PATCH 2 ---

    strong_mask = proms >= strong_thr
    if strong_mask.sum() == 0:
        bpm = 0.0
        meta = {"snr": snr, "duration_s": duration_s, "fs": fs, "n_main": 0, "n_after": 0,
                "strong_thr": strong_thr, "weak_thr": weak_thr,
                "config": asdict(config), "orientation": orient_meta, "threshold_meta": thr_meta}
        if show_plot:
            plot_events(
                time=time, sig=sig, events=empty, file_name=os.path.basename(file_path),
                bpm=bpm, n_main=0, n_after=0, snr=snr, strong_thr=strong_thr, weak_thr=weak_thr, config=config
            )
        return bpm, 0, 0, empty, meta

    # Main peaks
    main_peaks = raw_peaks[strong_mask]
    main_proms = proms[strong_mask]
    main_widths = widths_s[strong_mask]
    main_tids = peak_tid[strong_mask]

    # Weak peaks (after candidates)
    weak_mask = (proms >= weak_thr) & (proms < strong_thr)
    weak_peaks = raw_peaks[weak_mask]
    weak_proms = proms[weak_mask]
    weak_widths = widths_s[weak_mask]

    # Keep arrays aligned after sorting (important)
    order = np.argsort(main_peaks)
    main_peaks = main_peaks[order]
    main_proms = main_proms[order]
    main_widths = main_widths[order]
    main_tids = main_tids[order]
    
    # --- PATCH 3: deduplicate main peaks within one beat ---
    main_peaks, main_proms, main_widths, main_tids = dedup_main_candidates(
        main_peaks, main_proms, main_widths, main_tids, fs
    )
    # --- END PATCH 3 ---


    noise_vec = build_noise_vector(sig_len=sig.size, seg_meta=seg_meta)

    after_peaks = find_after_contractions(
        fs=fs,
        time=time,
        sig=sig,
        raw_peaks=raw_peaks,
        proms=proms,
        widths_s=widths_s,
        main_peaks=main_peaks,
        main_proms=main_proms,
        weak_peaks=weak_peaks,
        weak_proms=weak_proms,
        weak_widths=weak_widths,
        noise_vec=noise_vec,
        strong_thr=strong_thr,
        weak_thr=weak_thr,
        config=config,
    )
    
    after_peaks = after_peaks or []

    events = build_events_dataframe(
        time=time,
        sig=sig,
        raw_peaks=raw_peaks,
        proms=proms,
        widths_s=widths_s,
        main_peaks=main_peaks,
        main_proms=main_proms,
        main_widths=main_widths,
        main_tids=main_tids,
        after_peaks=after_peaks,
        trans_id=trans_id,
    )

    n_main = int((events.Type == "Main Beat").sum()) if not events.empty else 0
    n_after = int((events.Type == "After-contraction").sum()) if not events.empty else 0
    bpm = float((n_main / duration_s) * 60.0) if duration_s > 0 else 0.0

    if show_plot:
        plot_events(
            time=time,
            sig=sig,
            events=events,
            file_name=os.path.basename(file_path),
            bpm=bpm,
            n_main=n_main,
            n_after=n_after,
            snr=snr,
            strong_thr=strong_thr,
            weak_thr=weak_thr,
            config=config,
        )

    meta = {
        "fs": fs,
        "t0": t0,
        "duration_s": duration_s,
        "snr": snr,
        "strong_thr": strong_thr,
        "weak_thr": weak_thr,
        "n_main": n_main,
        "n_after": n_after,
        "config": asdict(config),
        "orientation": orient_meta,
        "threshold_meta": thr_meta,
    }
    meta["file"] = os.path.basename(file_path)
    return bpm, n_main, n_after, events, meta


# =========================
# Example usage (Jupyter)
# =========================
# path = r"C:\Users\talif\Desktop\PHD\Turin 4\cytocypher arr paper\pixel high.xlsx"
# bpm, n_main, n_after, events_df, meta = count_beats_and_aftercontractions_from_excel(
#     path,
#     config=BeatCounterConfig(sensitivity=1.2),
#     show_plot=True,
#     debug=False
# )
# display(events_df)
# print("BPM:", bpm, "| main:", n_main, "| after:", n_after)


# In[45]:


path = r"C:\Users\Folder_name\File_name.xlsx"

# User inputs
stim_hz = 1.0 
recording_s = 10.0     # e.g. you KNOW the segment is 10 s (override duration)

bpm_file, n_main, n_after, events_df, meta = count_beats_and_aftercontractions_from_excel(
    path,
    config=BeatCounterConfig(sensitivity=1.2),
    show_plot=True
)

# BPM based on user-supplied duration (override)
bpm_user = (n_main / recording_s) * 60.0

# Optional: expected number of beats from pacing frequency
expected_beats = stim_hz * recording_s

print("BPM (using user duration):", bpm_user)
print("Main beats:", n_main)
print("After-contractions:", n_after)
print("Expected beats (Hz × seconds):", expected_beats)
print("Detected Main Peaks/Expected ratio:", (n_main / expected_beats) if expected_beats > 0 else float("nan"))

display(events_df)


# In[ ]:




