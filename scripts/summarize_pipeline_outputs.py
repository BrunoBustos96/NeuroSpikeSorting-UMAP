#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build compact CSV indexes for processed pipeline outputs.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
from rutas_pipeline import ANALYTICS_ROOT, RESULTS_ROOT
from canales import es_canal_neural
PROCESSED_ROOT = RESULTS_ROOT
DATA_ROOT = ANALYTICS_ROOT
OUTPUT_FOLDER = "Unsupervised_UMAP"
WINDOW_PRE_SECONDS = 4.0
POST_LAST_STIMULUS_SECONDS = 0.5
POST_LAST_TAP_SECONDS = 0.5


def processed_sessions(root):
    for psy_path in sorted(root.glob("**/psychometrics.csv")):
        yield psy_path.parent


def rel(path):
    return str(path.relative_to(PROCESSED_ROOT))


def rel_if_exists(path):
    return rel(path) if path.exists() else ""


def count_files(session_dir, pattern):
    return len(list(session_dir.glob(pattern)))


def neural_unit_paths(session_dir, pattern):
    return [path for path in sorted(session_dir.glob(pattern)) if es_canal_neural(path.parent.parent.name)]


def load_manifest(year):
    manifest_path = DATA_ROOT / year / "_audit" / f"manifest_categorias_{year}.csv"
    if not manifest_path.exists():
        return {}
    df = pd.read_csv(manifest_path)
    out = {}
    count_cols = ["PSC_550", "PSC_850", "RIU_550", "RIU_850", "PSC_550_solo"]
    def as_int(value):
        parsed = pd.to_numeric(value, errors="coerce")
        return int(parsed) if pd.notna(parsed) else 0
    for _, row in df.iterrows():
        batch = str(row.get("batch_name", "")).strip()
        if not batch:
            continue
        counts = {col: as_int(row.get(col, 0)) for col in count_cols}
        if counts["PSC_550_solo"] > 0:
            design = "PSC_550_solo"
        elif all(counts[col] > 0 for col in ["PSC_550", "PSC_850", "RIU_550", "RIU_850"]):
            design = "PSC_RIU"
        elif counts["PSC_550"] > 0 or counts["PSC_850"] > 0:
            design = "PSC_parcial"
        elif counts["RIU_550"] > 0 or counts["RIU_850"] > 0:
            design = "RIU_parcial"
        else:
            design = "sin_clasificar"
        out[batch] = {
            "SessionDesign": design,
            "ManifestPSC550": counts["PSC_550"],
            "ManifestPSC850": counts["PSC_850"],
            "ManifestRIU550": counts["RIU_550"],
            "ManifestRIU850": counts["RIU_850"],
            "ManifestPSC550Solo": counts["PSC_550_solo"],
        }
    return out


def normalize_condition_for_design(condition, design):
    if design == "PSC_550_solo" and str(condition) == "PSC_550":
        return "PSC_550_solo"
    return condition

def session_plot_window(df):
    if "First Tap" not in df.columns:
        return [-4.0, 4.0]
    rel_candidates = []
    for event_col in ("Last Tap", "Last Stimulus"):
        if event_col not in df.columns:
            continue
        rel = pd.to_numeric(df[event_col], errors="coerce") - pd.to_numeric(df["First Tap"], errors="coerce")
        rel = rel.replace([float("inf"), float("-inf")], pd.NA).dropna()
        if len(rel):
            rel_candidates.append(float(rel.max()))
    if rel_candidates:
        return [-WINDOW_PRE_SECONDS, max(4.0, max(rel_candidates) + POST_LAST_TAP_SECONDS)]
    return [-4.0, 4.0]

def spike_columns(df):
    return [col for col in df.columns if col.startswith("Spike_")]

def neuron_density_stats(data_path):
    if not data_path.exists():
        return {
            "n_selected_trials": 0,
            "n_strict_correct": 0,
            "n_complete_trials": 0,
            "mean_spike_density_hz": 0.0,
            "peak_gaussian_density_hz": 0.0,
        }
    df = pd.read_csv(data_path)
    if len(df) == 0:
        return {
            "n_selected_trials": 0,
            "n_strict_correct": 0,
            "n_complete_trials": 0,
            "mean_spike_density_hz": 0.0,
            "peak_gaussian_density_hz": 0.0,
        }
    plot_window = session_plot_window(df)
    duration = max(1e-9, plot_window[1] - plot_window[0])
    spk_cols = spike_columns(df)
    n_spikes = int(df[spk_cols].notna().sum().sum()) if spk_cols else 0
    mean_hz = n_spikes / (len(df) * duration)
    density_path = data_path.with_name(data_path.name.replace("_Data.csv", "_GaussianDensity.csv"))
    peak_hz = 0.0
    if density_path.exists():
        try:
            density_df = pd.read_csv(density_path, usecols=["DensityHz"])
            if len(density_df):
                peak_hz = float(pd.to_numeric(density_df["DensityHz"], errors="coerce").max())
        except Exception:
            peak_hz = 0.0
    return {
        "n_selected_trials": int(len(df)),
        "n_strict_correct": int(pd.to_numeric(df.get("StrictCorrect", 0), errors="coerce").fillna(0).sum()),
        "n_complete_trials": int(pd.to_numeric(df.get("CompleteTrial", 0), errors="coerce").fillna(0).sum()),
        "mean_spike_density_hz": round(float(mean_hz), 4),
        "peak_gaussian_density_hz": round(float(peak_hz), 4),
    }


def waveform_cluster_stats(output_dir, neuron):
    labels_path = output_dir / "labels_umap.npy"
    wf_path = output_dir.parent / "Waveforms.csv"
    empty = {
        "n_cluster_spikes": 0,
        "waveform_ptp_mean": 0.0,
        "waveform_ptp_sd": 0.0,
        "waveform_trough_mean": 0.0,
    }
    if not labels_path.exists() or not wf_path.exists():
        return empty
    try:
        labels = pd.Series(np.load(labels_path))
        waveforms = pd.read_csv(wf_path, header=None).values.astype(float)
        neuron_id = int(neuron)
    except Exception:
        return empty
    if len(labels) != len(waveforms):
        return empty
    mask = labels.to_numpy() == neuron_id
    if not mask.any():
        return empty
    cluster = waveforms[mask]
    ptp = cluster.max(axis=1) - cluster.min(axis=1)
    trough = cluster.min(axis=1)
    return {
        "n_cluster_spikes": int(cluster.shape[0]),
        "waveform_ptp_mean": round(float(ptp.mean()), 4),
        "waveform_ptp_sd": round(float(ptp.std(ddof=1)), 4) if ptp.size > 1 else 0.0,
        "waveform_trough_mean": round(float(trough.mean()), 4),
    }


def neuron_condition_rows(session_dir, raster_path, density_stats, design=""):
    output_dir = raster_path.parent
    electrode = output_dir.parent.name
    neuron = raster_path.name.replace("Neuron_", "").replace("_RasterPSTH.png", "")
    condition_summary = output_dir / f"Neuron_{neuron}_ConditionSummary.csv"
    rows = []
    if not condition_summary.exists():
        return rows
    try:
        cdf = pd.read_csv(condition_summary)
    except Exception:
        return rows
    for _, row in cdf.iterrows():
        rows.append({
            "Session": rel(session_dir),
            "Electrode": electrode,
            "Neuron": neuron,
            "Condition": normalize_condition_for_design(row.get("Condition", ""), design),
            "status": row.get("status", ""),
            "trial_selection_mode": row.get("trial_selection_mode", ""),
            "n_selected_trials": pd.to_numeric(row.get("n_selected_trials", 0), errors="coerce"),
            "n_strict_correct": pd.to_numeric(row.get("n_strict_correct", 0), errors="coerce"),
            "n_complete_trials": pd.to_numeric(row.get("n_complete_trials", 0), errors="coerce"),
            "n_with_first_tap": pd.to_numeric(row.get("n_with_first_tap", 0), errors="coerce"),
            "mean_spike_density_hz": density_stats.get("mean_spike_density_hz", 0.0),
            "peak_gaussian_density_hz": density_stats.get("peak_gaussian_density_hz", 0.0),
        })
    return rows


def aggregate_condition_neural_summary(condition_neuron_rows):
    if not condition_neuron_rows:
        return pd.DataFrame()
    df = pd.DataFrame(condition_neuron_rows)
    rows = []
    for (session, condition), sub in df.groupby(["Session", "Condition"], dropna=False):
        ok_mask = sub["status"].astype(str) == "OK"
        rows.append({
            "Session": session,
            "Condition": condition,
            "n_neurons": int(len(sub)),
            "n_neurons_ok": int(ok_mask.sum()),
            "n_neurons_low_n": int((~ok_mask).sum()),
            "pct_neurons_ok": float(100.0 * ok_mask.mean()) if len(sub) else 0.0,
            "pct_neurons_low_n": float(100.0 * (~ok_mask).mean()) if len(sub) else 0.0,
            "mean_selected_trials_per_neuron": float(pd.to_numeric(sub["n_selected_trials"], errors="coerce").mean()),
            "mean_strict_correct_per_neuron": float(pd.to_numeric(sub["n_strict_correct"], errors="coerce").mean()),
            "mean_complete_trials_per_neuron": float(pd.to_numeric(sub["n_complete_trials"], errors="coerce").mean()),
            "mean_first_tap_trials_per_neuron": float(pd.to_numeric(sub["n_with_first_tap"], errors="coerce").mean()),
            "mean_spike_density_hz": float(pd.to_numeric(sub["mean_spike_density_hz"], errors="coerce").mean()),
            "mean_peak_density_hz": float(pd.to_numeric(sub["peak_gaussian_density_hz"], errors="coerce").mean()),
            "dominant_trial_mode": sub["trial_selection_mode"].astype(str).mode().iloc[0] if len(sub) else "",
        })
    return pd.DataFrame(rows)


def condition_counts(psy, design=""):
    rows = []
    if "Condition" not in psy.columns:
        return rows
    psy = psy.copy()
    psy["Condition"] = psy["Condition"].map(lambda c: normalize_condition_for_design(c, design))
    correct = pd.to_numeric(psy.get("correct", psy.get("Hits")), errors="coerce").fillna(0) == 1
    complete = pd.to_numeric(psy.get("complete"), errors="coerce").fillna(0) == 1
    has_tap = psy.get("First Tap", pd.Series(index=psy.index, dtype=float)).notna()
    for condition, sub in psy.groupby("Condition", dropna=False):
        idx = sub.index
        rows.append({
            "Condition": condition,
            "n_total": len(sub),
            "n_correct": int(correct.loc[idx].sum()),
            "n_complete": int(complete.loc[idx].sum()),
            "n_first_tap": int(has_tap.loc[idx].sum()),
        })
    return rows


def summarize_session(session_dir, manifest):
    psy_path = session_dir / "psychometrics.csv"
    psy = pd.read_csv(psy_path)
    manifest_row = manifest.get(session_dir.name, {})
    design = manifest_row.get("SessionDesign", "")
    summary = {
        "Session": rel(session_dir),
        "SessionDesign": design,
        "ManifestPSC550": manifest_row.get("ManifestPSC550", ""),
        "ManifestPSC850": manifest_row.get("ManifestPSC850", ""),
        "ManifestRIU550": manifest_row.get("ManifestRIU550", ""),
        "ManifestRIU850": manifest_row.get("ManifestRIU850", ""),
        "ManifestPSC550Solo": manifest_row.get("ManifestPSC550Solo", ""),
        "n_trials": len(psy),
        "n_rasters": len(neural_unit_paths(session_dir, f"*/{OUTPUT_FOLDER}/Neuron_*_RasterPSTH.png")),
        "n_activity_metrics": len(neural_unit_paths(session_dir, f"*/{OUTPUT_FOLDER}/Neuron_*_ActivityMetrics.png")),
        "n_epoch_metrics": len(neural_unit_paths(session_dir, f"*/{OUTPUT_FOLDER}/Neuron_*_EpochMetrics.csv")),
        "n_tap_psth": len(neural_unit_paths(session_dir, f"*/{OUTPUT_FOLDER}/Neuron_*_TapAlignedPSTH.csv")),
    }

    condition_rows = []
    for row in condition_counts(psy, design=design):
        condition_rows.append({"Session": rel(session_dir), **row})

    neuron_rows = []
    condition_neuron_rows = []
    for raster in neural_unit_paths(session_dir, f"*/{OUTPUT_FOLDER}/Neuron_*_RasterPSTH.png"):
        output_dir = raster.parent
        electrode = output_dir.parent.name
        neuron = raster.name.replace("Neuron_", "").replace("_RasterPSTH.png", "")
        condition_summary = output_dir / f"Neuron_{neuron}_ConditionSummary.csv"
        data_path = output_dir / f"Neuron_{neuron}_Data.csv"
        mode = ""
        low_n = ""
        any_low_n = False
        if condition_summary.exists():
            cdf = pd.read_csv(condition_summary)
            if "trial_selection_mode" in cdf.columns and len(cdf) > 0:
                mode = str(cdf["trial_selection_mode"].iloc[0])
            if "status" in cdf.columns:
                low_n = ";".join(
                    normalize_condition_for_design(cond, design)
                    for cond in cdf.loc[cdf["status"] != "OK", "Condition"].astype(str).tolist()
                )
                any_low_n = bool((cdf["status"] != "OK").any())
        density_stats = neuron_density_stats(data_path)
        waveform_stats = waveform_cluster_stats(output_dir, neuron)
        condition_neuron_rows.extend(neuron_condition_rows(session_dir, raster, density_stats, design=design))
        neuron_rows.append({
            "Session": rel(session_dir),
            "Electrode": electrode,
            "Neuron": neuron,
            "TrialSelectionMode": mode,
            "LowNConditions": low_n,
            "AnyLowN": any_low_n,
            **density_stats,
            **waveform_stats,
            "RasterPSTH": rel(raster),
            "ActivityMetrics": rel_if_exists(output_dir / f"Neuron_{neuron}_ActivityMetrics.png"),
            "GaussianDensity": rel_if_exists(output_dir / f"Neuron_{neuron}_GaussianDensity.png"),
            "GaussianDensityCsv": rel_if_exists(output_dir / f"Neuron_{neuron}_GaussianDensity.csv"),
            "EpochMetrics": rel_if_exists(output_dir / f"Neuron_{neuron}_EpochMetrics.csv"),
            "TapAlignedPSTH": rel_if_exists(output_dir / f"Neuron_{neuron}_TapAlignedPSTH.csv"),
        })

    return summary, condition_rows, neuron_rows, condition_neuron_rows


def main():
    year = os.environ.get("PIPELINE_SUMMARY_YEAR", "2026").strip()
    root = RESULTS_ROOT / year
    out_dir = ANALYTICS_ROOT / year / "_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(year)

    session_rows = []
    condition_rows = []
    neuron_rows = []
    condition_neuron_rows = []
    for session_dir in processed_sessions(root):
        if "_summary" in session_dir.parts:
            continue
        summary, conditions, neurons, neuron_conditions = summarize_session(session_dir, manifest)
        session_rows.append(summary)
        condition_rows.extend(conditions)
        neuron_rows.extend(neurons)
        condition_neuron_rows.extend(neuron_conditions)

    pd.DataFrame(session_rows).to_csv(out_dir / "session_summary.csv", index=False)
    pd.DataFrame(condition_rows).to_csv(out_dir / "condition_trial_summary.csv", index=False)
    pd.DataFrame(neuron_rows).to_csv(out_dir / "neuron_outputs.csv", index=False)
    aggregate_condition_neural_summary(condition_neuron_rows).to_csv(out_dir / "condition_neural_summary.csv", index=False)
    print(f"Wrote summaries to {out_dir}")
    print(f"Sessions: {len(session_rows)} | Neurons: {len(neuron_rows)}")


if __name__ == "__main__":
    main()
