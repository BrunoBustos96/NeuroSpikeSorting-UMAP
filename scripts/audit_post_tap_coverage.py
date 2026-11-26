#!/usr/bin/env python3
"""Audita cobertura de spikes despues del ultimo tap por sesion procesada."""

from pathlib import Path
import time

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
from rutas_pipeline import RESULTS_ROOT
PROCESSED_ROOT = RESULTS_ROOT / "2026"
SAMPLING_RATE = 30000.0
EXTRACTION_VERSION = "fixed_first_tap_window_v2"


def fmt_time(ts):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "none"


def newest(paths):
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0)


def marker_counts(session_dir):
    markers = list(session_dir.glob("LFP_Analysis/e*/extraction_complete.txt"))
    current = 0
    for marker in markers:
        try:
            if f"extraction_version={EXTRACTION_VERSION}" in marker.read_text(encoding="utf-8"):
                current += 1
        except OSError:
            pass
    return len(markers), current


def post_tap_counts(session_dir):
    psy_path = session_dir / "psychometrics.csv"
    if not psy_path.exists():
        return 0, 0, 0
    psy = pd.read_csv(psy_path)
    required = ["Trial", "First Tap", "Last Tap", "trial_end"]
    if any(col not in psy.columns for col in required):
        return 0, 0, 0
    trial_info = {}
    for _, row in psy.dropna(subset=required).iterrows():
        trial_info[int(row["Trial"])] = (
            float(row["First Tap"]),
            float(row["Last Tap"]),
            float(row["trial_end"]),
        )

    total = 0
    post_last_tap = 0
    after_legacy_end = 0
    for stime_path in session_dir.glob("e*/STime.csv"):
        strial_path = stime_path.with_name("STrial.csv")
        if not strial_path.exists():
            continue
        try:
            times = np.loadtxt(stime_path, ndmin=1) / SAMPLING_RATE
            trials = np.loadtxt(strial_path, ndmin=1).astype(int)
        except (OSError, ValueError):
            continue
        for spike_time, trial in zip(times, trials):
            if int(trial) not in trial_info:
                continue
            first_tap, last_tap, trial_end = trial_info[int(trial)]
            rel_to_first_tap = spike_time - first_tap
            total += 1
            if last_tap - first_tap < rel_to_first_tap <= last_tap - first_tap + 0.5:
                post_last_tap += 1
            if spike_time > trial_end:
                after_legacy_end += 1
    return total, post_last_tap, after_legacy_end


def main():
    rows = []
    for session_dir in sorted(PROCESSED_ROOT.glob("2026*")):
        if not session_dir.is_dir():
            continue
        markers, current_markers = marker_counts(session_dir)
        stime_files = list(session_dir.glob("e*/STime.csv"))
        raster_files = list(session_dir.glob("**/Neuron_*_RasterPSTH.png"))
        data_files = list(session_dir.glob("**/Neuron_*_Data.csv"))
        total, post_last_tap, after_legacy_end = post_tap_counts(session_dir)
        rows.append({
            "Session": session_dir.name,
            "MarkersCurrent": f"{current_markers}/{markers}",
            "NewestSTime": fmt_time(newest(stime_files)),
            "NewestNeuronData": fmt_time(newest(data_files)),
            "NewestRaster": fmt_time(newest(raster_files)),
            "NeuronDataFiles": len(data_files),
            "RasterFiles": len(raster_files),
            "SpikesAssigned": total,
            "SpikesPostLastTap500ms": post_last_tap,
            "SpikesAfterLegacyTrialEnd": after_legacy_end,
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
