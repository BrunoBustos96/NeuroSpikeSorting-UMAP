#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build neural feature tables, selectivity summaries, latency metrics and
cross-validated decoding outputs for the dashboard and downstream ML.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]
from rutas_pipeline import ANALYTICS_ROOT, RESULTS_ROOT
from canales import es_canal_neural
PROCESSED_ROOT = RESULTS_ROOT
OUTPUT_FOLDER = "Unsupervised_UMAP"

CONDITION_ORDER = ["PSC_550", "PSC_550_solo", "PSC_850", "RIU_550", "RIU_850"]
CONDITION_COLORS = {
    "PSC_550": "#0072b2",
    "PSC_550_solo": "#56b4e9",
    "PSC_850": "#8f3f97",
    "RIU_550": "#009e73",
    "RIU_850": "#d55e00",
}
EPOCH_ORDER = [
    "Basal pre-estimulo",
    "Estimulo a primer tap",
    "Respuesta tap 0-500ms",
    "Secuencia motora",
    "Post ultimo tap",
]
EPS = 1e-9


def infer_task(condition):
    text = str(condition)
    if text.startswith("PSC"):
        return "PSC"
    if text.startswith("RIU"):
        return "RIU"
    return ""


def infer_target_ms(condition):
    match = re.search(r"(550|850)", str(condition))
    return int(match.group(1)) if match else np.nan


def load_session_design_map(year_root):
    summary_path = year_root / "_summary" / "session_summary.csv"
    if not summary_path.exists():
        return {}
    summary = pd.read_csv(summary_path, usecols=["Session", "SessionDesign"])
    return dict(zip(summary["Session"].astype(str), summary["SessionDesign"].astype(str)))


def contextual_condition(session, condition, session_design_map):
    condition = str(condition)
    if session_design_map.get(str(session), "") == "PSC_550_solo" and condition == "PSC_550":
        return "PSC_550_solo"
    return condition


def apply_contextual_conditions(df, session_design_map):
    if df.empty or "Session" not in df.columns or "Condition" not in df.columns:
        return df
    df = df.copy()
    mask = df["Session"].astype(str).map(session_design_map).eq("PSC_550_solo") & df["Condition"].astype(str).eq("PSC_550")
    df.loc[mask, "Condition"] = "PSC_550_solo"
    if "ExactCondition" in df.columns:
        df.loc[mask, "ExactCondition"] = "PSC_550_solo"
    if "Task" in df.columns:
        df["Task"] = df["Condition"].map(infer_task)
    if "TargetMs" in df.columns:
        df["TargetMs"] = df["Condition"].map(infer_target_ms)
    return df


def unit_id(session, electrode, neuron):
    return f"{session}|{electrode}|N{int(neuron)}"


def session_from_path(path):
    session_dir = path.parents[2]
    return f"{session_dir.parent.name}/{session_dir.name}"


def electrode_from_path(path):
    return path.parents[1].name


def neural_unit_paths(year_root, pattern):
    return [path for path in sorted(year_root.glob(pattern)) if es_canal_neural(electrode_from_path(path))]


def safe_ratio_index(a, b):
    return (a - b) / (abs(a) + abs(b) + EPS)


def mannwhitney_p(values_a, values_b):
    values_a = pd.to_numeric(pd.Series(values_a), errors="coerce").dropna()
    values_b = pd.to_numeric(pd.Series(values_b), errors="coerce").dropna()
    if len(values_a) < 3 or len(values_b) < 3:
        return np.nan
    try:
        return float(stats.mannwhitneyu(values_a, values_b, alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def cliffs_delta(values_a, values_b):
    values_a = pd.to_numeric(pd.Series(values_a), errors="coerce").dropna().to_numpy(dtype=float)
    values_b = pd.to_numeric(pd.Series(values_b), errors="coerce").dropna().to_numpy(dtype=float)
    if len(values_a) == 0 or len(values_b) == 0:
        return np.nan
    diffs = values_a[:, None] - values_b[None, :]
    return float((np.sum(diffs > 0) - np.sum(diffs < 0)) / diffs.size)


def wilcoxon_p(values_a, values_b):
    values_a = pd.to_numeric(pd.Series(values_a), errors="coerce")
    values_b = pd.to_numeric(pd.Series(values_b), errors="coerce")
    paired = pd.DataFrame({"a": values_a, "b": values_b}).dropna()
    if len(paired) < 4:
        return np.nan
    diffs = paired["a"] - paired["b"]
    if np.allclose(diffs, 0):
        return 1.0
    try:
        return float(stats.wilcoxon(paired["a"], paired["b"], zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def add_epoch_order(df):
    order_map = {name: idx for idx, name in enumerate(EPOCH_ORDER)}
    df["EpochOrder"] = df["Epoch"].map(order_map).fillna(99).astype(int)
    return df


def load_neuron_trial_features(year_root):
    paths = neural_unit_paths(year_root, f"*/**/{OUTPUT_FOLDER}/Neuron_*_EpochMetrics.csv")
    session_design_map = load_session_design_map(year_root)
    frames = []
    for idx, path in enumerate(paths, start=1):
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            print(f"[warn] No pude leer {path}: {exc}")
            continue
        if df.empty:
            continue
        session = session_from_path(path)
        electrode = electrode_from_path(path)
        df["Session"] = session
        df["Electrode"] = electrode
        df = apply_contextual_conditions(df, session_design_map)
        df["Neuron"] = pd.to_numeric(df["Neuron"], errors="coerce").fillna(-1).astype(int)
        df["UnitId"] = [unit_id(session, electrode, n) for n in df["Neuron"]]
        df["Task"] = df["Condition"].map(infer_task)
        df["TargetMs"] = df["Condition"].map(infer_target_ms)
        df["Trial"] = pd.to_numeric(df["Trial"], errors="coerce").astype("Int64")
        df["SpikeCount"] = pd.to_numeric(df["SpikeCount"], errors="coerce")
        df["FiringRateHz"] = pd.to_numeric(df["FiringRateHz"], errors="coerce")
        df["EpochDurationS"] = pd.to_numeric(df["EpochDurationS"], errors="coerce")
        frames.append(df)
        if idx % 500 == 0:
            print(f"  -> tablas de época leídas: {idx}/{len(paths)}")

    if not frames:
        return pd.DataFrame()
    features = pd.concat(frames, ignore_index=True)
    features = add_epoch_order(features)

    baseline = (
        features[features["Epoch"].eq("Basal pre-estimulo")]
        [["UnitId", "Trial", "FiringRateHz"]]
        .rename(columns={"FiringRateHz": "BaselineRateHz"})
    )
    features = features.merge(baseline, on=["UnitId", "Trial"], how="left")
    features["DeltaFromBaselineHz"] = features["FiringRateHz"] - features["BaselineRateHz"]
    features["AbsDeltaFromBaselineHz"] = features["DeltaFromBaselineHz"].abs()
    features["TrialKey"] = features["Session"].astype(str) + "|T" + features["Trial"].astype(str)
    keep_cols = [
        "Session", "Electrode", "Neuron", "UnitId", "TrialKey", "Trial",
        "Trial_Original_Idx", "Class", "Condition", "Task", "TargetMs",
        "StrictCorrect", "CompleteTrial", "TrialOutcome", "TrialSelectionMode",
        "Epoch", "EpochOrder", "EpochStartRelS", "EpochEndRelS", "EpochDurationS",
        "SpikeCount", "FiringRateHz", "BaselineRateHz", "DeltaFromBaselineHz",
        "AbsDeltaFromBaselineHz",
    ]
    return features[[c for c in keep_cols if c in features.columns]]


def build_epoch_summary(features):
    if features.empty:
        return pd.DataFrame()
    group_cols = ["Session", "Electrode", "Neuron", "UnitId", "Condition", "Task", "TargetMs", "Epoch", "EpochOrder"]
    summary = (
        features.groupby(group_cols, dropna=False)
        .agg(
            n_trials=("Trial", "nunique"),
            mean_rate_hz=("FiringRateHz", "mean"),
            sd_rate_hz=("FiringRateHz", "std"),
            median_rate_hz=("FiringRateHz", "median"),
            mean_spike_count=("SpikeCount", "mean"),
            var_spike_count=("SpikeCount", "var"),
            mean_delta_baseline_hz=("DeltaFromBaselineHz", "mean"),
            mean_abs_delta_baseline_hz=("AbsDeltaFromBaselineHz", "mean"),
        )
        .reset_index()
    )
    summary["sem_rate_hz"] = summary["sd_rate_hz"] / np.sqrt(summary["n_trials"].clip(lower=1))
    summary["fano_factor"] = summary["var_spike_count"] / (summary["mean_spike_count"] + EPS)
    summary["trial_rate_cv"] = summary["sd_rate_hz"] / (summary["mean_rate_hz"].abs() + EPS)
    summary["trial_reliability_index"] = summary["mean_rate_hz"].abs() / (
        summary["mean_rate_hz"].abs() + summary["sd_rate_hz"].fillna(0) + EPS
    )
    return summary.sort_values(["Session", "Electrode", "Neuron", "EpochOrder", "Condition"])


def build_selectivity(features):
    rows = []
    for (session, electrode, neuron, unit, epoch, epoch_order), sub in features.groupby(
        ["Session", "Electrode", "Neuron", "UnitId", "Epoch", "EpochOrder"], dropna=False
    ):
        cond_mean = sub.groupby("Condition")["FiringRateHz"].mean()
        row = {
            "Session": session,
            "Electrode": electrode,
            "Neuron": int(neuron),
            "UnitId": unit,
            "Epoch": epoch,
            "EpochOrder": int(epoch_order),
            "n_trials": int(sub["Trial"].nunique()),
            "n_conditions": int(sub["Condition"].nunique()),
        }

        psc = sub[sub["Task"].eq("PSC") & ~sub["Condition"].eq("PSC_550_solo")]["FiringRateHz"]
        riu = sub[sub["Task"].eq("RIU")]["FiringRateHz"]
        row["mean_psc_hz"] = float(psc.mean()) if len(psc) else np.nan
        row["mean_riu_hz"] = float(riu.mean()) if len(riu) else np.nan
        row["selectivity_psc_riu"] = safe_ratio_index(row["mean_psc_hz"], row["mean_riu_hz"]) if len(psc) and len(riu) else np.nan
        row["p_psc_vs_riu"] = mannwhitney_p(psc, riu)

        target_550 = sub[sub["TargetMs"].eq(550) & ~sub["Condition"].eq("PSC_550_solo")]["FiringRateHz"]
        target_850 = sub[sub["TargetMs"].eq(850)]["FiringRateHz"]
        row["mean_550_hz"] = float(target_550.mean()) if len(target_550) else np.nan
        row["mean_850_hz"] = float(target_850.mean()) if len(target_850) else np.nan
        row["selectivity_550_850"] = safe_ratio_index(row["mean_550_hz"], row["mean_850_hz"]) if len(target_550) and len(target_850) else np.nan
        row["p_550_vs_850"] = mannwhitney_p(target_550, target_850)

        psc550 = sub[sub["Condition"].eq("PSC_550")]["FiringRateHz"]
        solo = sub[sub["Condition"].eq("PSC_550_solo")]["FiringRateHz"]
        row["mean_psc550_hz"] = float(psc550.mean()) if len(psc550) else np.nan
        row["mean_psc550solo_hz"] = float(solo.mean()) if len(solo) else np.nan
        row["selectivity_psc550solo_psc550"] = safe_ratio_index(row["mean_psc550solo_hz"], row["mean_psc550_hz"]) if len(solo) and len(psc550) else np.nan
        row["p_psc550solo_vs_psc550"] = mannwhitney_p(solo, psc550)

        available = cond_mean.dropna()
        if len(available):
            row["preferred_condition"] = str(available.idxmax())
            row["preferred_rate_hz"] = float(available.max())
        else:
            row["preferred_condition"] = ""
            row["preferred_rate_hz"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["Session", "Electrode", "Neuron", "EpochOrder"])


def build_latency_table(year_root):
    paths = neural_unit_paths(year_root, f"*/**/{OUTPUT_FOLDER}/Neuron_*_TapAlignedPSTH.csv")
    session_design_map = load_session_design_map(year_root)
    rows = []
    for path in paths:
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if df.empty or "TapAlignedTimeS" not in df.columns:
            continue
        session = session_from_path(path)
        electrode = electrode_from_path(path)
        neuron = int(pd.to_numeric(df["Neuron"].iloc[0], errors="coerce"))
        unit = unit_id(session, electrode, neuron)
        rate_col = "SmoothedRateHz" if "SmoothedRateHz" in df.columns else "RateHz"
        df["Condition"] = [contextual_condition(session, c, session_design_map) for c in df["Condition"]]
        for condition, sub in df.groupby("Condition", dropna=False):
            sub = sub.copy()
            sub["TapAlignedTimeS"] = pd.to_numeric(sub["TapAlignedTimeS"], errors="coerce")
            sub[rate_col] = pd.to_numeric(sub[rate_col], errors="coerce")
            sub = sub.dropna(subset=["TapAlignedTimeS", rate_col])
            if sub.empty:
                continue
            baseline = sub[(sub["TapAlignedTimeS"] >= -0.75) & (sub["TapAlignedTimeS"] < -0.10)][rate_col]
            post = sub[sub["TapAlignedTimeS"] >= 0]
            if post.empty:
                continue
            peak_row = post.loc[post[rate_col].idxmax()]
            baseline_mean = float(baseline.mean()) if len(baseline) else np.nan
            baseline_sd = float(baseline.std()) if len(baseline) else np.nan
            threshold = baseline_mean + 2 * baseline_sd if np.isfinite(baseline_mean) and np.isfinite(baseline_sd) else np.nan
            onset = np.nan
            if np.isfinite(threshold):
                above = post[post[rate_col] > threshold]
                if len(above):
                    onset = float(above["TapAlignedTimeS"].iloc[0])
            rows.append({
                "Session": session,
                "Electrode": electrode,
                "Neuron": neuron,
                "UnitId": unit,
                "Condition": condition,
                "Task": infer_task(condition),
                "TargetMs": infer_target_ms(condition),
                "n_taps": int(pd.to_numeric(sub.get("n_taps", pd.Series([0])), errors="coerce").max()),
                "baseline_rate_hz": baseline_mean,
                "baseline_sd_hz": baseline_sd,
                "peak_latency_s": float(peak_row["TapAlignedTimeS"]),
                "peak_rate_hz": float(peak_row[rate_col]),
                "onset_latency_s": onset,
            })
    return pd.DataFrame(rows)


def finite_float(value):
    try:
        out = float(value)
    except Exception:
        return np.nan
    return out if np.isfinite(out) else np.nan


def boolish(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "si", "sí")
    return bool(value)


def build_normalized_sequences(year_root, n_phase_bins=40):
    paths = neural_unit_paths(year_root, f"*/**/{OUTPUT_FOLDER}/Neuron_*_Data.csv")
    session_design_map = load_session_design_map(year_root)
    accum = {}
    for idx, path in enumerate(paths, start=1):
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            print(f"[warn] No pude leer secuencia {path}: {exc}")
            continue
        if df.empty:
            continue
        session = session_from_path(path)
        electrode = electrode_from_path(path)
        match = re.search(r"Neuron_(\d+)_Data", path.name)
        neuron = int(match.group(1)) if match else -1
        unit = unit_id(session, electrode, neuron)
        spike_cols = [c for c in df.columns if c.startswith("Spike_")]
        tap_cols = sorted(
            [c for c in df.columns if re.match(r"Tap_\d+$", c)],
            key=lambda text: int(text.split("_")[1]),
        )
        if not spike_cols or len(tap_cols) < 2:
            continue
        for _, row in df.iterrows():
            if "StrictCorrect" in row.index and not boolish(row.get("StrictCorrect")):
                continue
            first_tap = finite_float(row.get("First Tap", np.nan))
            if not np.isfinite(first_tap):
                continue
            taps = np.array([finite_float(row.get(c, np.nan)) for c in tap_cols], dtype=float)
            taps = taps[np.isfinite(taps)]
            if len(taps) < 2:
                continue
            spikes = np.array([finite_float(row.get(c, np.nan)) for c in spike_cols], dtype=float)
            spikes = spikes[np.isfinite(spikes)]
            if len(spikes) == 0:
                continue
            condition = contextual_condition(session, row.get("Condition", ""), session_design_map)
            task = infer_task(condition)
            target_ms = infer_target_ms(condition)
            trial = row.get("Trial", np.nan)
            for serial_idx in range(len(taps) - 1):
                start_rel = taps[serial_idx] - first_tap
                end_rel = taps[serial_idx + 1] - first_tap
                duration = end_rel - start_rel
                if not np.isfinite(duration) or duration <= 0.10:
                    continue
                edges = np.linspace(start_rel, end_rel, n_phase_bins + 1)
                counts, _ = np.histogram(spikes, bins=edges)
                rates = counts / (duration / n_phase_bins)
                serial_order = serial_idx + 1
                for phase_bin, rate in enumerate(rates):
                    key = (
                        session, electrode, neuron, unit, condition, task, target_ms,
                        serial_order, phase_bin,
                    )
                    current = accum.get(key)
                    if current is None:
                        current = [0.0, 0.0, 0, set()]
                        accum[key] = current
                    current[0] += float(rate)
                    current[1] += float(rate) ** 2
                    current[2] += 1
                    current[3].add(str(trial))
        if idx % 500 == 0:
            print(f"  -> secuencias leídas: {idx}/{len(paths)}")

    rows = []
    for key, (sum_rate, sumsq_rate, n_intervals, trials) in accum.items():
        session, electrode, neuron, unit, condition, task, target_ms, serial_order, phase_bin = key
        mean_rate = sum_rate / max(1, n_intervals)
        var_rate = max(0.0, (sumsq_rate / max(1, n_intervals)) - mean_rate ** 2)
        rows.append({
            "Session": session,
            "Electrode": electrode,
            "Neuron": neuron,
            "UnitId": unit,
            "Condition": condition,
            "Task": task,
            "TargetMs": target_ms,
            "SerialOrder": serial_order,
            "PhaseBin": phase_bin,
            "PhaseCenter": (phase_bin + 0.5) / n_phase_bins,
            "GlobalPhase": (serial_order - 1) + ((phase_bin + 0.5) / n_phase_bins),
            "n_intervals": n_intervals,
            "n_trials": len(trials),
            "mean_rate_hz": mean_rate,
            "sd_rate_hz": np.sqrt(var_rate),
        })
    seq = pd.DataFrame(rows)
    if seq.empty:
        return seq, pd.DataFrame()

    seq = seq.sort_values(["Session", "Electrode", "Neuron", "Condition", "SerialOrder", "PhaseBin"])
    unit_stats = seq.groupby("UnitId")["mean_rate_hz"].agg(["mean", "std"]).rename(columns={"mean": "unit_mean_hz", "std": "unit_sd_hz"})
    seq = seq.merge(unit_stats, on="UnitId", how="left")
    seq["z_rate"] = (seq["mean_rate_hz"] - seq["unit_mean_hz"]) / (seq["unit_sd_hz"].replace(0, np.nan))
    seq["z_rate"] = seq["z_rate"].replace([np.inf, -np.inf], np.nan).fillna(0)

    peak_rows = []
    for (unit, condition), sub in seq.groupby(["UnitId", "Condition"], dropna=False):
        if sub.empty:
            continue
        peak = sub.loc[sub["z_rate"].idxmax()]
        peak_rows.append({
            "Session": peak["Session"],
            "Electrode": peak["Electrode"],
            "Neuron": int(peak["Neuron"]),
            "UnitId": unit,
            "Condition": condition,
            "Task": peak["Task"],
            "TargetMs": peak["TargetMs"],
            "PeakSerialOrder": int(peak["SerialOrder"]),
            "PeakPhaseBin": int(peak["PhaseBin"]),
            "PeakPhase": float(peak["PhaseCenter"]),
            "PeakGlobalPhase": float(peak["GlobalPhase"]),
            "PeakZRate": float(peak["z_rate"]),
            "DynamicRangeZ": float(sub["z_rate"].max() - sub["z_rate"].min()),
            "n_trials": int(sub["n_trials"].max()),
            "n_intervals": int(sub["n_intervals"].max()),
        })
    peaks = pd.DataFrame(peak_rows)
    peaks = classify_sequence_peaks(peaks)
    return seq, peaks


def classify_sequence_peaks(peaks, boundary_width=0.12, min_dynamic_range_z=1.0):
    if peaks.empty:
        return peaks
    peaks = peaks.copy()
    peaks["PeakPhase"] = pd.to_numeric(peaks["PeakPhase"], errors="coerce")
    peaks["DynamicRangeZ"] = pd.to_numeric(peaks["DynamicRangeZ"], errors="coerce")
    peaks["SequenceGroup"] = "secuencia"
    peaks.loc[peaks["DynamicRangeZ"] < min_dynamic_range_z, "SequenceGroup"] = "baja_modulacion"
    tap_mask = (peaks["PeakPhase"] <= boundary_width) | (peaks["PeakPhase"] >= (1.0 - boundary_width))
    peaks.loc[tap_mask & peaks["DynamicRangeZ"].ge(min_dynamic_range_z), "SequenceGroup"] = "tap_reset"
    peaks["SequenceGroupLabel"] = peaks["SequenceGroup"].map({
        "secuencia": "Secuencia",
        "tap_reset": "Tap/reset",
        "baja_modulacion": "Baja modulación",
    }).fillna(peaks["SequenceGroup"])
    return peaks


def save_sequence_group_summary(peaks, out_dir):
    if peaks.empty:
        pd.DataFrame().to_csv(out_dir / "neural_sequence_group_summary.csv", index=False)
        return
    rows = []
    for (condition, group), sub in peaks.groupby(["Condition", "SequenceGroupLabel"], dropna=False):
        rows.append({
            "Condition": condition,
            "SequenceGroup": group,
            "n_unit_condition": int(len(sub)),
            "n_units": int(sub["UnitId"].nunique()),
            "median_peak_phase": float(pd.to_numeric(sub["PeakPhase"], errors="coerce").median()),
            "median_peak_global_phase": float(pd.to_numeric(sub["PeakGlobalPhase"], errors="coerce").median()),
            "median_dynamic_range_z": float(pd.to_numeric(sub["DynamicRangeZ"], errors="coerce").median()),
            "median_peak_z": float(pd.to_numeric(sub["PeakZRate"], errors="coerce").median()),
            "median_trials": float(pd.to_numeric(sub["n_trials"], errors="coerce").median()),
        })
    pd.DataFrame(rows).sort_values(["Condition", "SequenceGroup"]).to_csv(
        out_dir / "neural_sequence_group_summary.csv",
        index=False,
    )


def build_sequence_feature_table(peaks, unit_quality, epoch_summary):
    if peaks.empty:
        return pd.DataFrame()
    features = peaks.copy()
    if "SequenceGroup" not in features.columns:
        features = classify_sequence_peaks(features)

    quality_cols = [
        "UnitId", "BiologicallyPlausible", "ExclusionReasons", "mean_spike_density_hz",
        "n_cluster_spikes", "waveform_ptp_mean", "waveform_ptp_sd", "median_fano",
        "p95_fano", "median_reliability", "n_selected_trials",
    ]
    if unit_quality is not None and not unit_quality.empty:
        features = features.merge(
            unit_quality[[c for c in quality_cols if c in unit_quality.columns]],
            on="UnitId",
            how="left",
        )
    else:
        features["BiologicallyPlausible"] = True
        features["ExclusionReasons"] = ""

    if epoch_summary is not None and not epoch_summary.empty:
        compact = (
            epoch_summary.groupby(["UnitId", "Condition"], dropna=False)
            .agg(
                mean_epoch_rate_hz=("mean_rate_hz", "mean"),
                median_epoch_rate_hz=("mean_rate_hz", "median"),
                max_epoch_rate_hz=("mean_rate_hz", "max"),
                median_epoch_fano=("fano_factor", "median"),
                median_epoch_reliability=("trial_reliability_index", "median"),
            )
            .reset_index()
        )
        features = features.merge(compact, on=["UnitId", "Condition"], how="left")

    features["BiologicallyPlausible"] = features["BiologicallyPlausible"].fillna(False).astype(bool)
    features["PeakPhase"] = pd.to_numeric(features["PeakPhase"], errors="coerce")
    features["PeakGlobalPhase"] = pd.to_numeric(features["PeakGlobalPhase"], errors="coerce")
    features["DynamicRangeZ"] = pd.to_numeric(features["DynamicRangeZ"], errors="coerce")
    features["PeakZRate"] = pd.to_numeric(features["PeakZRate"], errors="coerce")
    features["PeakPhaseCategory"] = pd.cut(
        features["PeakPhase"],
        bins=[-0.001, 0.125, 0.375, 0.625, 0.875, 1.001],
        labels=["tap_inicio", "temprana", "media", "tardia", "tap_final"],
    ).astype(str)
    features["IsTapLocked"] = features["SequenceGroup"].eq("tap_reset")
    features["IsSequenceLike"] = features["SequenceGroup"].eq("secuencia")
    preferred_cols = [
        "Session", "Electrode", "Neuron", "UnitId", "Condition", "Task", "TargetMs",
        "BiologicallyPlausible", "ExclusionReasons", "SequenceGroup", "SequenceGroupLabel",
        "PeakPhaseCategory", "PeakSerialOrder", "PeakPhase", "PeakGlobalPhase",
        "PeakZRate", "DynamicRangeZ", "n_trials", "n_intervals", "mean_spike_density_hz",
        "n_cluster_spikes", "waveform_ptp_mean", "waveform_ptp_sd", "median_fano",
        "p95_fano", "median_reliability", "median_epoch_fano", "median_epoch_reliability",
        "mean_epoch_rate_hz", "median_epoch_rate_hz", "max_epoch_rate_hz",
        "n_selected_trials", "IsTapLocked", "IsSequenceLike",
    ]
    return features[[c for c in preferred_cols if c in features.columns]].sort_values(
        ["Condition", "BiologicallyPlausible", "SequenceGroup", "PeakGlobalPhase"],
        ascending=[True, False, True, True],
    )


def save_sequence_feature_summary(sequence_features, out_dir):
    if sequence_features.empty:
        pd.DataFrame().to_csv(out_dir / "neural_sequence_feature_summary.csv", index=False)
        return
    rows = []
    grouped = sequence_features.groupby(["Condition", "SequenceGroupLabel", "BiologicallyPlausible"], dropna=False)
    for (condition, group, plausible), sub in grouped:
        rows.append({
            "Condition": condition,
            "SequenceGroup": group,
            "BiologicallyPlausible": bool(plausible),
            "n_unit_condition": int(len(sub)),
            "n_units": int(sub["UnitId"].nunique()),
            "median_peak_phase": float(pd.to_numeric(sub["PeakPhase"], errors="coerce").median()),
            "iqr_peak_phase": float(
                pd.to_numeric(sub["PeakPhase"], errors="coerce").quantile(0.75)
                - pd.to_numeric(sub["PeakPhase"], errors="coerce").quantile(0.25)
            ),
            "median_dynamic_range_z": float(pd.to_numeric(sub["DynamicRangeZ"], errors="coerce").median()),
            "median_peak_z": float(pd.to_numeric(sub["PeakZRate"], errors="coerce").median()),
            "median_rate_hz": float(pd.to_numeric(sub.get("mean_spike_density_hz", pd.Series(dtype=float)), errors="coerce").median()),
            "median_fano": float(pd.to_numeric(sub.get("median_fano", pd.Series(dtype=float)), errors="coerce").median()),
            "median_reliability": float(pd.to_numeric(sub.get("median_reliability", pd.Series(dtype=float)), errors="coerce").median()),
        })
    pd.DataFrame(rows).sort_values(["Condition", "BiologicallyPlausible", "SequenceGroup"]).to_csv(
        out_dir / "neural_sequence_feature_summary.csv",
        index=False,
    )


def fisher_2x2_p(table):
    try:
        odds_ratio, p_value = stats.fisher_exact(table)
        return float(odds_ratio), float(p_value)
    except Exception:
        return np.nan, np.nan


def ks_p(values_a, values_b):
    values_a = pd.to_numeric(pd.Series(values_a), errors="coerce").dropna()
    values_b = pd.to_numeric(pd.Series(values_b), errors="coerce").dropna()
    if len(values_a) < 5 or len(values_b) < 5:
        return np.nan
    try:
        return float(stats.ks_2samp(values_a, values_b).pvalue)
    except Exception:
        return np.nan


def build_sequence_session_summary(sequence_features):
    if sequence_features.empty:
        return pd.DataFrame()
    df = sequence_features[sequence_features["BiologicallyPlausible"]].copy()
    if df.empty:
        return pd.DataFrame()
    rows = []
    for (session, condition), sub in df.groupby(["Session", "Condition"], dropna=False):
        n_total = int(len(sub))
        n_sequence = int(sub["SequenceGroup"].eq("secuencia").sum())
        n_tap_reset = int(sub["SequenceGroup"].eq("tap_reset").sum())
        n_low_mod = int(sub["SequenceGroup"].eq("baja_modulacion").sum())
        seq_sub = sub[sub["SequenceGroup"].eq("secuencia")]
        rows.append({
            "Session": session,
            "Condition": condition,
            "Task": infer_task(condition),
            "TargetMs": infer_target_ms(condition),
            "n_unit_condition": n_total,
            "n_sequence": n_sequence,
            "n_tap_reset": n_tap_reset,
            "n_low_modulation": n_low_mod,
            "fraction_sequence": n_sequence / n_total if n_total else np.nan,
            "fraction_tap_reset": n_tap_reset / n_total if n_total else np.nan,
            "fraction_low_modulation": n_low_mod / n_total if n_total else np.nan,
            "median_peak_phase_sequence": float(pd.to_numeric(seq_sub["PeakPhase"], errors="coerce").median()) if len(seq_sub) else np.nan,
            "median_dynamic_range_z_sequence": float(pd.to_numeric(seq_sub["DynamicRangeZ"], errors="coerce").median()) if len(seq_sub) else np.nan,
            "median_rate_hz": float(pd.to_numeric(sub.get("mean_spike_density_hz", pd.Series(dtype=float)), errors="coerce").median()),
            "median_fano": float(pd.to_numeric(sub.get("median_fano", pd.Series(dtype=float)), errors="coerce").median()),
            "median_reliability": float(pd.to_numeric(sub.get("median_reliability", pd.Series(dtype=float)), errors="coerce").median()),
        })
    return pd.DataFrame(rows).sort_values(["Session", "Condition"])


def build_sequence_condition_statistics(sequence_features, session_summary=None):
    if sequence_features.empty:
        return pd.DataFrame()
    df = sequence_features[sequence_features["BiologicallyPlausible"]].copy()
    if df.empty:
        return pd.DataFrame()
    if session_summary is None:
        session_summary = build_sequence_session_summary(sequence_features)
    contrasts = [
        ("PSC_550_solo", "PSC_550", "Predictibilidad PSC 550: solo vs mixto"),
        ("PSC_550", "PSC_850", "Intervalo PSC: 550 vs 850"),
        ("RIU_550", "RIU_850", "Intervalo RIU: 550 vs 850"),
        ("PSC_550", "RIU_550", "Tarea 550: PSC vs RIU"),
        ("PSC_850", "RIU_850", "Tarea 850: PSC vs RIU"),
    ]
    rows = []
    for condition_a, condition_b, label in contrasts:
        a = df[df["Condition"].eq(condition_a)]
        b = df[df["Condition"].eq(condition_b)]
        if a.empty or b.empty:
            continue
        n_a = int(len(a))
        n_b = int(len(b))
        seq_a = int(a["SequenceGroup"].eq("secuencia").sum())
        seq_b = int(b["SequenceGroup"].eq("secuencia").sum())
        tap_a = int(a["SequenceGroup"].eq("tap_reset").sum())
        tap_b = int(b["SequenceGroup"].eq("tap_reset").sum())
        seq_or, seq_p = fisher_2x2_p([[seq_a, n_a - seq_a], [seq_b, n_b - seq_b]])
        tap_or, tap_p = fisher_2x2_p([[tap_a, n_a - tap_a], [tap_b, n_b - tap_b]])
        seq_phase_a = a.loc[a["SequenceGroup"].eq("secuencia"), "PeakPhase"]
        seq_phase_b = b.loc[b["SequenceGroup"].eq("secuencia"), "PeakPhase"]
        seq_dyn_a = a.loc[a["SequenceGroup"].eq("secuencia"), "DynamicRangeZ"]
        seq_dyn_b = b.loc[b["SequenceGroup"].eq("secuencia"), "DynamicRangeZ"]
        sess_a = session_summary[session_summary["Condition"].eq(condition_a)] if session_summary is not None and not session_summary.empty else pd.DataFrame()
        sess_b = session_summary[session_summary["Condition"].eq(condition_b)] if session_summary is not None and not session_summary.empty else pd.DataFrame()
        rows.append({
            "Contrast": label,
            "ConditionA": condition_a,
            "ConditionB": condition_b,
            "n_A": n_a,
            "n_B": n_b,
            "sequence_fraction_A": seq_a / n_a if n_a else np.nan,
            "sequence_fraction_B": seq_b / n_b if n_b else np.nan,
            "delta_sequence_fraction_A_minus_B": (seq_a / n_a - seq_b / n_b) if n_a and n_b else np.nan,
            "sequence_fisher_odds_ratio": seq_or,
            "sequence_fisher_p": seq_p,
            "tap_reset_fraction_A": tap_a / n_a if n_a else np.nan,
            "tap_reset_fraction_B": tap_b / n_b if n_b else np.nan,
            "delta_tap_reset_fraction_A_minus_B": (tap_a / n_a - tap_b / n_b) if n_a and n_b else np.nan,
            "tap_reset_fisher_odds_ratio": tap_or,
            "tap_reset_fisher_p": tap_p,
            "sequence_peak_phase_median_A": float(pd.to_numeric(seq_phase_a, errors="coerce").median()),
            "sequence_peak_phase_median_B": float(pd.to_numeric(seq_phase_b, errors="coerce").median()),
            "sequence_peak_phase_ks_p": ks_p(seq_phase_a, seq_phase_b),
            "sequence_peak_phase_mannwhitney_p": mannwhitney_p(seq_phase_a, seq_phase_b),
            "sequence_dynamic_range_median_A": float(pd.to_numeric(seq_dyn_a, errors="coerce").median()),
            "sequence_dynamic_range_median_B": float(pd.to_numeric(seq_dyn_b, errors="coerce").median()),
            "sequence_dynamic_range_mannwhitney_p": mannwhitney_p(seq_dyn_a, seq_dyn_b),
            "session_n_A": int(len(sess_a)),
            "session_n_B": int(len(sess_b)),
            "session_sequence_fraction_median_A": float(pd.to_numeric(sess_a.get("fraction_sequence", pd.Series(dtype=float)), errors="coerce").median()),
            "session_sequence_fraction_median_B": float(pd.to_numeric(sess_b.get("fraction_sequence", pd.Series(dtype=float)), errors="coerce").median()),
            "session_sequence_fraction_mannwhitney_p": mannwhitney_p(
                sess_a.get("fraction_sequence", pd.Series(dtype=float)),
                sess_b.get("fraction_sequence", pd.Series(dtype=float)),
            ),
        })
    return pd.DataFrame(rows)


def build_unit_quality(epoch_summary, year_root):
    if epoch_summary.empty:
        return pd.DataFrame()
    quality = (
        epoch_summary.groupby(["Session", "Electrode", "Neuron", "UnitId"], dropna=False)
        .agg(
            n_condition_epochs=("mean_rate_hz", "size"),
            n_conditions=("Condition", "nunique"),
            median_trials_per_condition_epoch=("n_trials", "median"),
            mean_rate_hz_global=("mean_rate_hz", "mean"),
            median_rate_hz_global=("mean_rate_hz", "median"),
            p95_rate_hz=("mean_rate_hz", lambda x: pd.to_numeric(x, errors="coerce").quantile(0.95)),
            max_rate_hz=("mean_rate_hz", "max"),
            median_fano=("fano_factor", "median"),
            p95_fano=("fano_factor", lambda x: pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan).quantile(0.95)),
            median_reliability=("trial_reliability_index", "median"),
        )
        .reset_index()
    )
    summary_path = ANALYTICS_ROOT / year_root.name / "_summary" / "neuron_outputs.csv"
    if summary_path.exists():
        neuron_outputs = pd.read_csv(summary_path)
        neuron_outputs["UnitId"] = (
            neuron_outputs["Session"].astype(str)
            + "|"
            + neuron_outputs["Electrode"].astype(str)
            + "|N"
            + pd.to_numeric(neuron_outputs["Neuron"], errors="coerce").fillna(-1).astype(int).astype(str)
        )
        keep = [
            "UnitId", "TrialSelectionMode", "AnyLowN", "n_selected_trials",
            "n_cluster_spikes", "mean_spike_density_hz", "waveform_ptp_mean",
            "waveform_ptp_sd",
        ]
        quality = quality.merge(neuron_outputs[[c for c in keep if c in neuron_outputs.columns]], on="UnitId", how="left")

    for col in [
        "median_trials_per_condition_epoch", "mean_rate_hz_global", "median_rate_hz_global",
        "p95_rate_hz", "max_rate_hz", "median_fano", "p95_fano", "median_reliability",
        "n_selected_trials", "n_cluster_spikes", "mean_spike_density_hz", "waveform_ptp_mean",
        "waveform_ptp_sd",
    ]:
        if col in quality.columns:
            quality[col] = pd.to_numeric(quality[col], errors="coerce")

    criteria = {
        "mean_rate_min_hz": 0.3,
        "mean_rate_max_hz": 80.0,
        "p95_rate_max_hz": 120.0,
        "max_rate_max_hz": 180.0,
        "median_fano_max": 25.0,
        "p95_fano_max": 80.0,
        "min_selected_trials": 8,
        "min_cluster_spikes": 100,
        "waveform_ptp_min": 3.0,
        "waveform_ptp_max": 1200.0,
    }

    reasons = []
    plausible = []
    for _, row in quality.iterrows():
        row_reasons = []
        mean_rate = row.get("mean_spike_density_hz")
        if not np.isfinite(mean_rate):
            mean_rate = row.get("mean_rate_hz_global")
        if not np.isfinite(mean_rate) or mean_rate < criteria["mean_rate_min_hz"]:
            row_reasons.append("tasa_media_muy_baja")
        if np.isfinite(mean_rate) and mean_rate > criteria["mean_rate_max_hz"]:
            row_reasons.append("tasa_media_muy_alta")
        if np.isfinite(row.get("p95_rate_hz", np.nan)) and row["p95_rate_hz"] > criteria["p95_rate_max_hz"]:
            row_reasons.append("p95_tasa_extrema")
        if np.isfinite(row.get("max_rate_hz", np.nan)) and row["max_rate_hz"] > criteria["max_rate_max_hz"]:
            row_reasons.append("max_tasa_extrema")
        if np.isfinite(row.get("median_fano", np.nan)) and row["median_fano"] > criteria["median_fano_max"]:
            row_reasons.append("fano_mediano_alto")
        if np.isfinite(row.get("p95_fano", np.nan)) and row["p95_fano"] > criteria["p95_fano_max"]:
            row_reasons.append("fano_p95_alto")
        if np.isfinite(row.get("n_selected_trials", np.nan)) and row["n_selected_trials"] < criteria["min_selected_trials"]:
            row_reasons.append("pocos_ensayos")
        if np.isfinite(row.get("n_cluster_spikes", np.nan)) and row["n_cluster_spikes"] < criteria["min_cluster_spikes"]:
            row_reasons.append("pocas_espigas_cluster")
        if np.isfinite(row.get("waveform_ptp_mean", np.nan)) and row["waveform_ptp_mean"] < criteria["waveform_ptp_min"]:
            row_reasons.append("waveform_muy_pequena")
        if np.isfinite(row.get("waveform_ptp_mean", np.nan)) and row["waveform_ptp_mean"] > criteria["waveform_ptp_max"]:
            row_reasons.append("waveform_extrema")
        reasons.append(";".join(row_reasons))
        plausible.append(len(row_reasons) == 0)
    quality["BiologicallyPlausible"] = plausible
    quality["ExclusionReasons"] = reasons
    for key, value in criteria.items():
        quality[f"criterion_{key}"] = value
    return quality


def build_decoding(features):
    rows = []
    if features.empty:
        return pd.DataFrame()
    label_specs = [
        ("Condition", "condicion"),
        ("Task", "tarea"),
        ("TargetMs", "intervalo"),
    ]
    scorer = {
        "accuracy": "accuracy",
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
    }

    for session, sub in features.groupby("Session", dropna=False):
        session_trials = sub[["TrialKey", "Trial", "Condition", "Task", "TargetMs"]].drop_duplicates("TrialKey")
        if len(session_trials) < 12:
            continue
        wide = sub.pivot_table(
            index="TrialKey",
            columns=["UnitId", "Epoch"],
            values="FiringRateHz",
            aggfunc="mean",
        )
        wide.columns = [f"{unit}::{epoch}" for unit, epoch in wide.columns]
        wide = wide.merge(session_trials.set_index("TrialKey"), left_index=True, right_index=True, how="inner")
        feature_cols = [c for c in wide.columns if "::" in c]
        if len(feature_cols) < 4:
            continue
        for label_col, label_name in label_specs:
            y = wide[label_col].astype(str)
            counts = y.value_counts()
            counts = counts[counts > 0]
            if len(counts) < 2 or counts.min() < 3:
                continue
            cv_splits = int(min(5, counts.min()))
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(with_mean=True),
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=13,
                ),
            )
            try:
                result = cross_validate(
                    model,
                    wide[feature_cols],
                    y,
                    cv=StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=13),
                    scoring=scorer,
                    n_jobs=None,
                )
            except Exception as exc:
                print(f"[warn] Decodificación omitida {session} {label_name}: {exc}")
                continue
            rows.append({
                "Session": session,
                "DecodeTarget": label_name,
                "LabelColumn": label_col,
                "n_trials": int(len(wide)),
                "n_features": int(len(feature_cols)),
                "n_classes": int(len(counts)),
                "min_class_n": int(counts.min()),
                "chance": float(1.0 / len(counts)),
                "accuracy_mean": float(np.mean(result["test_accuracy"])),
                "accuracy_sd": float(np.std(result["test_accuracy"], ddof=1)) if len(result["test_accuracy"]) > 1 else 0.0,
                "balanced_accuracy_mean": float(np.mean(result["test_balanced_accuracy"])),
                "balanced_accuracy_sd": float(np.std(result["test_balanced_accuracy"], ddof=1)) if len(result["test_balanced_accuracy"]) > 1 else 0.0,
                "cv_splits": cv_splits,
                "classes": ";".join(counts.index.astype(str)),
            })
    return pd.DataFrame(rows).sort_values(["DecodeTarget", "Session"]) if rows else pd.DataFrame()


def save_global_summary(features, epoch_summary, selectivity, latency, decoding, sequence_phase, out_dir, unit_quality=None):
    rows = [{
        "n_feature_rows": int(len(features)),
        "n_sessions": int(features["Session"].nunique()) if not features.empty else 0,
        "n_units": int(features["UnitId"].nunique()) if not features.empty else 0,
        "n_trials": int(features["TrialKey"].nunique()) if not features.empty else 0,
        "n_epoch_summary_rows": int(len(epoch_summary)),
        "n_selectivity_rows": int(len(selectivity)),
        "n_latency_rows": int(len(latency)),
        "n_decoding_rows": int(len(decoding)),
        "n_sequence_phase_rows": int(len(sequence_phase)),
        "n_quality_units": int(len(unit_quality)) if unit_quality is not None else 0,
        "n_plausible_units": int(unit_quality["BiologicallyPlausible"].sum()) if unit_quality is not None and len(unit_quality) else 0,
    }]
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "ml_global_summary.csv", index=False)


def plot_epoch_rates(epoch_summary, out_path):
    if epoch_summary.empty:
        return
    df = epoch_summary.copy()
    df = df[df["Condition"].isin(CONDITION_ORDER)]
    agg = (
        df.groupby(["Condition", "Epoch", "EpochOrder"], dropna=False)
        .agg(mean=("mean_rate_hz", "mean"), sem=("mean_rate_hz", lambda x: x.std() / np.sqrt(max(1, len(x)))))
        .reset_index()
        .sort_values(["EpochOrder", "Condition"])
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(EPOCH_ORDER))
    for condition in CONDITION_ORDER:
        sub = agg[agg["Condition"].eq(condition)].set_index("Epoch").reindex(EPOCH_ORDER)
        if sub["mean"].notna().sum() == 0:
            continue
        ax.errorbar(
            x,
            sub["mean"],
            yerr=sub["sem"].fillna(0),
            marker="o",
            linewidth=1.8,
            color=CONDITION_COLORS.get(condition, "#4b5563"),
            label=condition.replace("_", " "),
            capsize=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["Basal", "Estímulo\na 1er tap", "Tap\n0-500 ms", "Secuencia", "Post tap"], fontsize=10)
    ax.set_ylabel("Tasa media por neurona (Hz)")
    ax.set_title("Dinámica poblacional por época y condición")
    ax.grid(True, axis="y", alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, fontsize="small")
    fig.tight_layout()
    fig.savefig(out_path, dpi=190)
    plt.close(fig)


def plot_selectivity(selectivity, out_path):
    if selectivity.empty:
        return
    metrics = [
        ("selectivity_psc_riu", "PSC vs RIU"),
        ("selectivity_550_850", "550 vs 850"),
        ("selectivity_psc550solo_psc550", "PSC 550 solo vs PSC 550"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, (col, title) in zip(axes, metrics):
        data = [
            pd.to_numeric(selectivity[selectivity["Epoch"].eq(epoch)][col], errors="coerce").dropna().values
            for epoch in EPOCH_ORDER
        ]
        positions = np.arange(1, len(EPOCH_ORDER) + 1)
        ax.axhline(0, color="#111827", linewidth=0.8, alpha=0.5)
        nonempty = [(pos, vals) for pos, vals in zip(positions, data) if len(vals)]
        if nonempty:
            plot_positions, plot_data = zip(*nonempty)
            ax.violinplot(plot_data, positions=plot_positions, showmeans=True, showextrema=False, widths=0.76)
        ax.set_title(title)
        ax.set_xticks(positions)
        ax.set_xticklabels(["Basal", "Est.", "Tap", "Sec.", "Post"], rotation=0)
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True, axis="y", alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Índice normalizado de selectividad")
    fig.suptitle("Distribución de selectividad por época", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_fano(epoch_summary, out_path):
    if epoch_summary.empty:
        return
    df = epoch_summary.copy()
    df["fano_factor"] = pd.to_numeric(df["fano_factor"], errors="coerce")
    df["trial_reliability_index"] = pd.to_numeric(df["trial_reliability_index"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["fano_factor", "trial_reliability_index"])
    df = df[(df["fano_factor"] >= 0) & (df["fano_factor"] <= df["fano_factor"].quantile(0.98))]
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    for epoch in EPOCH_ORDER:
        sub = df[df["Epoch"].eq(epoch)]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["fano_factor"],
            sub["trial_reliability_index"],
            s=14,
            alpha=0.28,
            label=epoch.replace(" pre-estimulo", "").replace(" ultimo", ""),
        )
    ax.set_xlabel("Fano factor de conteos")
    ax.set_ylabel("Índice de confiabilidad ensayo-a-ensayo")
    ax.set_title("Variabilidad de conteos vs estabilidad de tasa")
    ax.grid(True, alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize="x-small")
    fig.tight_layout()
    fig.savefig(out_path, dpi=190)
    plt.close(fig)


def plot_decoding(decoding, out_path):
    if decoding.empty:
        return
    agg = (
        decoding.groupby("DecodeTarget", dropna=False)
        .agg(
            balanced=("balanced_accuracy_mean", "mean"),
            sem=("balanced_accuracy_mean", lambda x: x.std() / np.sqrt(max(1, len(x)))),
            chance=("chance", "mean"),
            n=("Session", "nunique"),
        )
        .reset_index()
    )
    order = ["condicion", "tarea", "intervalo"]
    agg["order"] = agg["DecodeTarget"].map({k: i for i, k in enumerate(order)}).fillna(99)
    agg = agg.sort_values("order")
    x = np.arange(len(agg))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.bar(x, agg["balanced"], yerr=agg["sem"].fillna(0), color="#386fa4", alpha=0.82, capsize=4)
    ax.scatter(x, agg["chance"], color="#111827", marker="_", s=280, linewidths=2, label="Azar")
    for xi, row in zip(x, agg.itertuples()):
        ax.text(xi, row.balanced + 0.025, f"n={int(row.n)}", ha="center", va="bottom", fontsize=9)
    label_map = {"condicion": "Condición", "tarea": "Tarea", "intervalo": "Intervalo"}
    ax.set_xticks(x)
    ax.set_xticklabels([label_map.get(str(v), str(v).capitalize()) for v in agg["DecodeTarget"]])
    ax.set_ylim(0, min(1.05, max(0.65, float((agg["balanced"] + agg["sem"].fillna(0)).max()) + 0.12)))
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Decodificación poblacional con validación cruzada")
    ax.grid(True, axis="y", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=190)
    plt.close(fig)


def plot_neural_sequences(sequence_phase, peaks, out_path, max_units=420):
    if sequence_phase.empty or peaks.empty:
        return
    conditions = [c for c in CONDITION_ORDER if c in set(sequence_phase["Condition"])]
    if not conditions:
        return
    fig_height = max(3.6, 2.8 * len(conditions))
    fig = plt.figure(figsize=(13.8, fig_height))
    grid = fig.add_gridspec(
        len(conditions),
        2,
        width_ratios=[1.0, 0.028],
        wspace=0.035,
        hspace=0.34,
    )
    axes = [fig.add_subplot(grid[row, 0]) for row in range(len(conditions))]
    cax = fig.add_subplot(grid[:, 1])
    last_image = None
    global_abs = np.nanpercentile(np.abs(sequence_phase["z_rate"].values), 98)
    global_abs = max(float(global_abs), 0.5)
    for ax, condition in zip(axes, conditions):
        sub = sequence_phase[sequence_phase["Condition"].eq(condition)].copy()
        peak_sub = peaks[peaks["Condition"].eq(condition)].copy()
        if sub.empty or peak_sub.empty:
            ax.axis("off")
            continue
        good_units = peak_sub[peak_sub["n_trials"] >= 3].sort_values("DynamicRangeZ", ascending=False).head(max_units)
        sub = sub[sub["UnitId"].isin(good_units["UnitId"])]
        if sub.empty:
            ax.axis("off")
            continue
        max_serial = int(sub["SerialOrder"].max())
        n_phase_bins = int(sub["PhaseBin"].max()) + 1
        sub["GlobalBin"] = (sub["SerialOrder"].astype(int) - 1) * n_phase_bins + sub["PhaseBin"].astype(int)
        matrix = sub.pivot_table(index="UnitId", columns="GlobalBin", values="z_rate", aggfunc="mean")
        all_cols = np.arange(max_serial * n_phase_bins)
        matrix = matrix.reindex(columns=all_cols)
        order = (
            peak_sub[peak_sub["UnitId"].isin(matrix.index)]
            .sort_values(["PeakGlobalPhase", "DynamicRangeZ"], ascending=[True, False])["UnitId"]
            .drop_duplicates()
        )
        matrix = matrix.reindex(order).fillna(0)
        if len(matrix) > max_units:
            matrix = matrix.iloc[:max_units]
        last_image = ax.imshow(
            matrix.values,
            aspect="auto",
            cmap="viridis",
            vmin=-global_abs,
            vmax=global_abs,
            interpolation="nearest",
            extent=[0, max_serial, len(matrix), 0],
        )
        for boundary in range(1, max_serial):
            ax.axvline(boundary, color="white", linewidth=1.0, alpha=0.78)
        ax.set_ylabel("Unidades\nordenadas", fontsize=9)
        ax.set_title(
            f"{condition.replace('_', ' ')} | n={len(matrix)} unidades | "
            f"{max_serial} intervalo(s) tap-a-tap",
            loc="left",
            fontsize=10.5,
            pad=6,
        )
        ax.set_yticks([0, len(matrix)])
        ax.set_yticklabels(["1", f"{len(matrix)}"], fontsize=8)
        tick_positions = np.arange(0, max_serial + 1, 1)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([f"Tap {i + 1}" for i in range(len(tick_positions))], fontsize=8)
        ax.set_xlabel("Tiempo normalizado entre taps consecutivos", fontsize=9)
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(
            0.995, 0.08, f"orden por fase de pico",
            transform=ax.transAxes, ha="right", va="bottom", color="white", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.35, edgecolor="none"),
        )
    if last_image is not None:
        cbar = fig.colorbar(last_image, cax=cax)
        cbar.set_label("Actividad normalizada por neurona (z)", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle(
        "Secuencias neuronales normalizadas durante la tarea",
        y=0.985,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.012,
        "Cada intervalo entre taps consecutivos se reescala a fase 0-1; las filas se ordenan por el pico de actividad z-score dentro de cada condición.",
        fontsize=9,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.07, right=0.93, top=0.92, bottom=0.08)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_neural_sequence_groups(sequence_phase, peaks, out_path, max_units_per_group=260):
    if sequence_phase.empty or peaks.empty or "SequenceGroup" not in peaks.columns:
        return
    group_order = [("secuencia", "Secuencia"), ("tap_reset", "Tap/reset")]
    panels = []
    for condition in CONDITION_ORDER:
        for group_key, group_label in group_order:
            peak_sub = peaks[(peaks["Condition"].eq(condition)) & (peaks["SequenceGroup"].eq(group_key))].copy()
            if len(peak_sub) >= 8:
                panels.append((condition, group_key, group_label, peak_sub))
    if not panels:
        return

    fig_height = max(4.2, 2.45 * len(panels))
    fig = plt.figure(figsize=(13.8, fig_height))
    grid = fig.add_gridspec(
        len(panels),
        2,
        width_ratios=[1.0, 0.028],
        wspace=0.035,
        hspace=0.42,
    )
    axes = [fig.add_subplot(grid[row, 0]) for row in range(len(panels))]
    cax = fig.add_subplot(grid[:, 1])
    global_abs = np.nanpercentile(np.abs(sequence_phase["z_rate"].values), 98)
    global_abs = max(float(global_abs), 0.5)
    last_image = None

    for ax, (condition, group_key, group_label, peak_sub) in zip(axes, panels):
        sub = sequence_phase[sequence_phase["Condition"].eq(condition)].copy()
        peak_sub = peak_sub[peak_sub["n_trials"] >= 3].sort_values("DynamicRangeZ", ascending=False)
        peak_sub = peak_sub.head(max_units_per_group)
        sub = sub[sub["UnitId"].isin(peak_sub["UnitId"])]
        if sub.empty or peak_sub.empty:
            ax.axis("off")
            continue
        max_serial = int(sub["SerialOrder"].max())
        n_phase_bins = int(sub["PhaseBin"].max()) + 1
        sub["GlobalBin"] = (sub["SerialOrder"].astype(int) - 1) * n_phase_bins + sub["PhaseBin"].astype(int)
        matrix = sub.pivot_table(index="UnitId", columns="GlobalBin", values="z_rate", aggfunc="mean")
        matrix = matrix.reindex(columns=np.arange(max_serial * n_phase_bins))
        order = (
            peak_sub[peak_sub["UnitId"].isin(matrix.index)]
            .sort_values(["PeakGlobalPhase", "DynamicRangeZ"], ascending=[True, False])["UnitId"]
            .drop_duplicates()
        )
        matrix = matrix.reindex(order).fillna(0)
        last_image = ax.imshow(
            matrix.values,
            aspect="auto",
            cmap="viridis",
            vmin=-global_abs,
            vmax=global_abs,
            interpolation="nearest",
            extent=[0, max_serial, len(matrix), 0],
        )
        for boundary in range(1, max_serial):
            ax.axvline(boundary, color="white", linewidth=1.0, alpha=0.78)
        ax.set_ylabel("Unidades\nordenadas", fontsize=9)
        ax.set_title(
            f"{condition.replace('_', ' ')} | {group_label} | n={len(matrix)} unidades | "
            f"{max_serial} intervalo(s)",
            loc="left",
            fontsize=10.5,
            pad=6,
        )
        ax.set_yticks([0, len(matrix)])
        ax.set_yticklabels(["1", f"{len(matrix)}"], fontsize=8)
        tick_positions = np.arange(0, max_serial + 1, 1)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([f"Tap {i + 1}" for i in range(len(tick_positions))], fontsize=8)
        ax.set_xlabel("Tiempo normalizado entre taps consecutivos", fontsize=9)
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if last_image is not None:
        cbar = fig.colorbar(last_image, cax=cax)
        cbar.set_label("Actividad normalizada por neurona (z)", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle(
        "Subpoblaciones: secuencia vs tap/reset",
        y=0.988,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.012,
        "Tap/reset: pico cerca del límite del intervalo; Secuencia: pico dentro del intervalo. Clasificación inicial basada en fase de pico y rango dinámico.",
        fontsize=9,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.07, right=0.93, top=0.94, bottom=0.06)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_quality_filtered_sequences(sequence_phase, peaks, unit_quality, out_path, max_units_per_condition=None):
    if sequence_phase.empty or peaks.empty or unit_quality.empty:
        return
    valid_units = set(unit_quality.loc[unit_quality["BiologicallyPlausible"], "UnitId"].astype(str))
    peaks = peaks[peaks["UnitId"].astype(str).isin(valid_units)].copy()
    peaks = peaks[peaks.get("SequenceGroup", "secuencia").isin(["secuencia", "tap_reset"])]
    if peaks.empty:
        return
    conditions = [c for c in CONDITION_ORDER if c in set(peaks["Condition"])]
    if not conditions:
        return

    fig_height = max(4.0, 2.9 * len(conditions))
    fig = plt.figure(figsize=(14.2, fig_height))
    grid = fig.add_gridspec(
        len(conditions),
        2,
        width_ratios=[1.0, 0.028],
        wspace=0.035,
        hspace=0.36,
    )
    axes = [fig.add_subplot(grid[row, 0]) for row in range(len(conditions))]
    cax = fig.add_subplot(grid[:, 1])
    global_abs = np.nanpercentile(np.abs(sequence_phase["z_rate"].values), 98)
    global_abs = max(float(global_abs), 0.5)
    last_image = None

    for ax, condition in zip(axes, conditions):
        peak_sub = peaks[peaks["Condition"].eq(condition)].copy()
        if peak_sub.empty:
            ax.axis("off")
            continue
        peak_sub = peak_sub.sort_values(["PeakGlobalPhase", "DynamicRangeZ"], ascending=[True, False])
        if max_units_per_condition is not None and len(peak_sub) > max_units_per_condition:
            peak_sub = peak_sub.head(max_units_per_condition)
        sub = sequence_phase[
            sequence_phase["Condition"].eq(condition)
            & sequence_phase["UnitId"].astype(str).isin(set(peak_sub["UnitId"].astype(str)))
        ].copy()
        if sub.empty:
            ax.axis("off")
            continue
        max_serial = int(sub["SerialOrder"].max())
        n_phase_bins = int(sub["PhaseBin"].max()) + 1
        sub["GlobalBin"] = (sub["SerialOrder"].astype(int) - 1) * n_phase_bins + sub["PhaseBin"].astype(int)
        matrix = sub.pivot_table(index="UnitId", columns="GlobalBin", values="z_rate", aggfunc="mean")
        matrix = matrix.reindex(columns=np.arange(max_serial * n_phase_bins))
        order = peak_sub[peak_sub["UnitId"].isin(matrix.index)]["UnitId"].drop_duplicates()
        matrix = matrix.reindex(order).fillna(0)
        if matrix.empty:
            ax.axis("off")
            continue
        last_image = ax.imshow(
            matrix.values,
            aspect="auto",
            cmap="viridis",
            vmin=-global_abs,
            vmax=global_abs,
            interpolation="nearest",
            extent=[0, max_serial, len(matrix), 0],
        )
        for boundary in range(1, max_serial):
            ax.axvline(boundary, color="white", linewidth=0.9, alpha=0.78)
        group_counts = peak_sub["SequenceGroupLabel"].value_counts().to_dict() if "SequenceGroupLabel" in peak_sub else {}
        detail = ", ".join(f"{k}: {v}" for k, v in group_counts.items())
        ax.set_title(
            f"{condition.replace('_', ' ')} | n={len(matrix)} unidades plausibles | {max_serial} intervalo(s)",
            loc="left",
            fontsize=10.5,
            pad=6,
        )
        ax.set_ylabel("Unidades\nordenadas", fontsize=9)
        ax.set_yticks([0, len(matrix)])
        ax.set_yticklabels(["1", f"{len(matrix)}"], fontsize=8)
        ax.set_xticks(np.arange(0, max_serial + 1, 1))
        ax.set_xticklabels([f"Tap {i + 1}" for i in range(max_serial + 1)], fontsize=8)
        ax.set_xlabel("Tiempo normalizado entre taps consecutivos", fontsize=9)
        ax.text(
            0.995,
            0.08,
            detail,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color="white",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.35, edgecolor="none"),
        )
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if last_image is not None:
        cbar = fig.colorbar(last_image, cax=cax)
        cbar.set_label("Actividad normalizada por neurona (z)", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle(
        "Secuencias con unidades biologicamente plausibles",
        y=0.986,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.012,
        "Filtro conservador para SMA/preSMA: excluye unidades casi silenciosas, tasas extremas, Fano extremo, pocos spikes/ensayos o formas de onda extremas. No limita a 420 unidades.",
        fontsize=9,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.07, right=0.93, top=0.92, bottom=0.075)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_sequence_peak_phase_distributions(sequence_features, out_path):
    df = sequence_features.copy()
    df = df[df["BiologicallyPlausible"]]
    df = df[df["SequenceGroup"].isin(["secuencia", "tap_reset"])]
    if df.empty:
        return
    conditions = [c for c in CONDITION_ORDER if c in set(df["Condition"])]
    n_cols = 2
    n_rows = int(np.ceil(len(conditions) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11.5, 3.55 * n_rows), sharex=True, sharey=False)
    axes = np.atleast_1d(axes).ravel()
    bins = np.linspace(0, 1, 33)
    for ax, condition in zip(axes, conditions):
        sub = df[df["Condition"].eq(condition)]
        if sub.empty:
            ax.axis("off")
            continue
        for group_key, group_label, color in [
            ("secuencia", "Secuencia", "#386fa4"),
            ("tap_reset", "Tap/reset", "#c84b31"),
        ]:
            vals = pd.to_numeric(sub[sub["SequenceGroup"].eq(group_key)]["PeakPhase"], errors="coerce").dropna()
            if len(vals):
                ax.hist(vals, bins=bins, histtype="stepfilled", alpha=0.42, density=True, color=color, label=f"{group_label} n={len(vals)}")
                ax.hist(vals, bins=bins, histtype="step", linewidth=1.2, density=True, color=color)
        ax.axvspan(0, 0.12, color="#111827", alpha=0.07)
        ax.axvspan(0.88, 1, color="#111827", alpha=0.07)
        ax.set_title(condition.replace("_", " "), loc="left", fontsize=11)
        ax.set_xlabel("Fase de pico dentro del intervalo")
        ax.set_ylabel("Densidad")
        ax.grid(True, axis="y", alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize="x-small")
    for ax in axes[len(conditions):]:
        ax.axis("off")
    fig.suptitle("Distribución del tiempo de pico por fenotipo", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_sequence_modulation_scatter(sequence_features, out_path):
    df = sequence_features.copy()
    df = df[df["BiologicallyPlausible"]]
    df = df[df["SequenceGroup"].isin(["secuencia", "tap_reset"])]
    if df.empty:
        return
    conditions = [c for c in CONDITION_ORDER if c in set(df["Condition"])]
    n_cols = 2
    n_rows = int(np.ceil(len(conditions) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11.5, 3.65 * n_rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    group_colors = {"secuencia": "#386fa4", "tap_reset": "#c84b31"}
    ymax = min(12, max(3.0, float(pd.to_numeric(df["DynamicRangeZ"], errors="coerce").quantile(0.98))))
    for ax, condition in zip(axes, conditions):
        sub = df[df["Condition"].eq(condition)]
        if sub.empty:
            ax.axis("off")
            continue
        for group_key, group_label in [("secuencia", "Secuencia"), ("tap_reset", "Tap/reset")]:
            vals = sub[sub["SequenceGroup"].eq(group_key)]
            if vals.empty:
                continue
            ax.scatter(
                vals["PeakPhase"],
                vals["DynamicRangeZ"].clip(upper=ymax),
                s=7,
                alpha=0.18,
                color=group_colors[group_key],
                label=f"{group_label} n={len(vals)}",
                linewidths=0,
            )
        ax.axvspan(0, 0.12, color="#111827", alpha=0.07)
        ax.axvspan(0.88, 1, color="#111827", alpha=0.07)
        ax.set_title(condition.replace("_", " "), loc="left", fontsize=11)
        ax.set_xlabel("Fase de pico")
        ax.set_ylabel("Rango dinámico (z)")
        ax.set_ylim(0, ymax * 1.04)
        ax.grid(True, alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize="x-small", markerscale=2.0)
    for ax in axes[len(conditions):]:
        ax.axis("off")
    fig.suptitle("Fase de pico vs fuerza de modulación", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_sequence_recruitment_curves(sequence_features, out_path):
    df = sequence_features.copy()
    df = df[df["BiologicallyPlausible"] & df["SequenceGroup"].eq("secuencia")]
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for condition in CONDITION_ORDER:
        vals = pd.to_numeric(df[df["Condition"].eq(condition)]["PeakPhase"], errors="coerce").dropna().sort_values().values
        if len(vals) == 0:
            continue
        y = np.arange(1, len(vals) + 1) / len(vals) * 100
        ax.step(vals, y, where="post", color=CONDITION_COLORS.get(condition, "#4b5563"), linewidth=1.9, label=f"{condition.replace('_', ' ')} n={len(vals)}")
    ax.set_xlabel("Fase de pico dentro del intervalo")
    ax.set_ylabel("Reclutamiento acumulado de unidades (%)")
    ax.set_title("Reclutamiento temporal acumulado de unidades tipo secuencia")
    ax.grid(True, alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize="small")
    fig.tight_layout()
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_sequence_group_composition(sequence_features, out_path):
    df = sequence_features.copy()
    if df.empty:
        return
    df["DisplayGroup"] = np.where(
        df["BiologicallyPlausible"],
        df["SequenceGroupLabel"],
        "Excluida por calidad",
    )
    order = ["Secuencia", "Tap/reset", "Baja modulación", "Excluida por calidad"]
    colors = {
        "Secuencia": "#386fa4",
        "Tap/reset": "#c84b31",
        "Baja modulación": "#8c959f",
        "Excluida por calidad": "#d8dee4",
    }
    counts = df.pivot_table(index="Condition", columns="DisplayGroup", values="UnitId", aggfunc="count", fill_value=0)
    counts = counts.reindex(CONDITION_ORDER).fillna(0)
    percentages = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    fig, ax = plt.subplots(figsize=(9.4, 5.3))
    bottom = np.zeros(len(percentages))
    x = np.arange(len(percentages))
    for group in order:
        vals = percentages[group].values if group in percentages.columns else np.zeros(len(percentages))
        ax.bar(x, vals, bottom=bottom, color=colors[group], label=group, width=0.68)
        bottom += vals
    for xi, condition in zip(x, percentages.index):
        total = int(counts.loc[condition].sum())
        ax.text(xi, 102, f"n={total}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ") for c in percentages.index])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Unidades-condición (%)")
    ax.set_title("Composición de fenotipos temporales por condición")
    ax.grid(True, axis="y", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=2, fontsize="small")
    fig.tight_layout()
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_sequence_session_fractions(session_summary, out_path):
    if session_summary is None or session_summary.empty:
        return
    df = session_summary.copy()
    conditions = [c for c in CONDITION_ORDER if c in set(df["Condition"])]
    if not conditions:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    metrics = [
        ("fraction_sequence", "Fracción tipo secuencia"),
        ("fraction_tap_reset", "Fracción tipo tap/reset"),
    ]
    rng = np.random.default_rng(42)
    for ax, (metric, ylabel) in zip(axes, metrics):
        for i, condition in enumerate(conditions):
            vals = pd.to_numeric(df[df["Condition"].eq(condition)][metric], errors="coerce").dropna().values
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-0.10, 0.10, size=len(vals))
            ax.scatter(
                np.full(len(vals), i) + jitter,
                vals * 100,
                s=26,
                color=CONDITION_COLORS.get(condition, "#4b5563"),
                alpha=0.55,
                linewidths=0,
            )
            med = np.nanmedian(vals) * 100
            q1 = np.nanpercentile(vals, 25) * 100
            q3 = np.nanpercentile(vals, 75) * 100
            ax.plot([i - 0.22, i + 0.22], [med, med], color="#111827", linewidth=2.0)
            ax.plot([i, i], [q1, q3], color="#111827", linewidth=1.4)
            ax.text(i, min(103, med + 5), f"n={len(vals)}", ha="center", va="bottom", fontsize=8, color="#374151")
        ax.set_xticks(np.arange(len(conditions)))
        ax.set_xticklabels([c.replace("_", " ") for c in conditions], rotation=20, ha="right")
        ax.set_ylim(-2, 108)
        ax.set_ylabel(ylabel + " (%)")
        ax.grid(True, axis="y", alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Fenotipos temporales por sesión", fontsize=13, fontweight="bold")
    fig.text(
        0.02,
        0.015,
        "Cada punto resume una sesión-condición con unidades biologicamente plausibles; línea horizontal = mediana, línea vertical = IQR.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_sequence_contrast_effects(condition_stats, out_path):
    if condition_stats is None or condition_stats.empty:
        return
    df = condition_stats.copy()
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10.6, max(4.6, 0.72 * len(df) + 1.6)))
    seq_delta = pd.to_numeric(df["delta_sequence_fraction_A_minus_B"], errors="coerce") * 100
    tap_delta = pd.to_numeric(df["delta_tap_reset_fraction_A_minus_B"], errors="coerce") * 100
    ax.axvline(0, color="#111827", linewidth=1.0)
    ax.barh(y - 0.17, seq_delta, height=0.28, color="#386fa4", alpha=0.85, label="Secuencia")
    ax.barh(y + 0.17, tap_delta, height=0.28, color="#c84b31", alpha=0.85, label="Tap/reset")
    for yi, row in enumerate(df.to_dict(orient="records")):
        p_seq = row.get("sequence_fisher_p", np.nan)
        p_tap = row.get("tap_reset_fisher_p", np.nan)
        txt = f"p seq={p_seq:.1e} | p tap={p_tap:.1e}" if np.isfinite(p_seq) and np.isfinite(p_tap) else ""
        ax.text(0.99, yi, txt, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, color="#4b5563")
    ax.set_yticks(y)
    ax.set_yticklabels(df["Contrast"].astype(str))
    ax.set_xlabel("Diferencia de proporción A - B (puntos porcentuales)")
    ax.set_title("Tamaños de efecto por contraste de condición")
    ax.grid(True, axis="x", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def prepare_population_phase_matrix(sequence_phase, sequence_features, shared_conditions=None, smoothing_sigma_bins=1.0):
    if sequence_phase.empty or sequence_features.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), []
    valid_pairs = sequence_features[
        sequence_features["BiologicallyPlausible"]
        & sequence_features["SequenceGroup"].isin(["secuencia", "tap_reset"])
    ][["UnitId", "Condition"]].drop_duplicates()
    if shared_conditions is not None:
        shared_conditions = list(shared_conditions)
        valid_pairs = valid_pairs[valid_pairs["Condition"].isin(shared_conditions)]
        condition_counts = valid_pairs.groupby("UnitId")["Condition"].nunique()
        shared_units = set(condition_counts[condition_counts.eq(len(shared_conditions))].index.astype(str))
        valid_pairs = valid_pairs[valid_pairs["UnitId"].astype(str).isin(shared_units)]
    if valid_pairs.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), []
    phase = sequence_phase.merge(valid_pairs, on=["UnitId", "Condition"], how="inner")
    if phase.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), []
    grouped = (
        phase.groupby(["Condition", "SerialOrder", "PhaseBin", "PhaseCenter", "GlobalPhase", "UnitId"], dropna=False)
        .agg(
            z_rate=("z_rate", "mean"),
            mean_rate_hz=("mean_rate_hz", "mean"),
            n_trials=("n_trials", "max"),
            n_intervals=("n_intervals", "max"),
        )
        .reset_index()
    )
    grouped = grouped.sort_values(["Condition", "UnitId", "SerialOrder", "PhaseBin"])
    if smoothing_sigma_bins and smoothing_sigma_bins > 0:
        grouped["pca_signal"] = (
            grouped.groupby(["Condition", "UnitId", "SerialOrder"], group_keys=False)["z_rate"]
            .transform(lambda x: gaussian_filter1d(x.to_numpy(dtype=float), sigma=smoothing_sigma_bins, mode="nearest"))
        )
        signal_label = f"z_rate suavizado gaussiano en fase (sigma={smoothing_sigma_bins:g} bin)"
    else:
        grouped["pca_signal"] = grouped["z_rate"]
        signal_label = "z_rate por bin de fase sin suavizar"
    index_cols = ["Condition", "SerialOrder", "PhaseBin", "PhaseCenter", "GlobalPhase"]
    state = grouped.pivot_table(index=index_cols, columns="UnitId", values="pca_signal", aggfunc="mean")
    n_units_by_state = state.notna().sum(axis=1).rename("n_units_contributing")
    state = state.fillna(0.0)
    variable_cols = state.columns[state.std(axis=0).gt(1e-9)]
    state = state[variable_cols]
    return grouped, state, n_units_by_state, signal_label


def build_population_phase_pca(sequence_phase, sequence_features, n_components=6, shared_conditions=None, smoothing_sigma_bins=1.0):
    grouped, state, n_units_by_state, signal_label = prepare_population_phase_matrix(
        sequence_phase,
        sequence_features,
        shared_conditions=shared_conditions,
        smoothing_sigma_bins=smoothing_sigma_bins,
    )
    if state.empty or len(state) < 4:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    index_cols = ["Condition", "SerialOrder", "PhaseBin", "PhaseCenter", "GlobalPhase"]
    n_components = min(n_components, state.shape[0], state.shape[1])
    pca = PCA(n_components=n_components, random_state=0)
    scores = pca.fit_transform(state.values)
    trajectory = state.reset_index()[index_cols].copy()
    for idx in range(n_components):
        trajectory[f"PC{idx + 1}"] = scores[:, idx]
    trajectory["n_units_contributing"] = n_units_by_state.values
    trajectory["PCASignal"] = signal_label
    trajectory["PCAOrientation"] = "filas=estados condición/serial/fase; columnas=unidades"
    trajectory["ConditionOrder"] = trajectory["Condition"].map({c: i for i, c in enumerate(CONDITION_ORDER)}).fillna(99)
    trajectory = trajectory.sort_values(["ConditionOrder", "SerialOrder", "PhaseBin"]).drop(columns=["ConditionOrder"])
    explained = pd.DataFrame({
        "Component": [f"PC{i + 1}" for i in range(n_components)],
        "ExplainedVarianceRatio": pca.explained_variance_ratio_,
        "CumulativeExplainedVariance": np.cumsum(pca.explained_variance_ratio_),
        "n_states": int(state.shape[0]),
        "n_units": int(state.shape[1]),
        "PCASignal": signal_label,
        "PCAOrientation": "filas=estados condición/serial/fase; columnas=unidades",
    })
    loading_rows = []
    for component_idx in range(n_components):
        loadings = pd.Series(pca.components_[component_idx], index=state.columns)
        top = loadings.abs().sort_values(ascending=False).head(60)
        for unit in top.index:
            loading_rows.append({
                "Component": f"PC{component_idx + 1}",
                "UnitId": unit,
                "Loading": float(loadings.loc[unit]),
                "AbsLoading": float(abs(loadings.loc[unit])),
            })
    loadings = pd.DataFrame(loading_rows)
    return trajectory, explained, loadings


def build_population_trajectory_geometry(trajectory):
    if trajectory.empty:
        return pd.DataFrame()
    pc_cols = [c for c in ["PC1", "PC2", "PC3"] if c in trajectory.columns]
    if len(pc_cols) < 2:
        return pd.DataFrame()
    rows = []
    for (condition, serial), sub in trajectory.groupby(["Condition", "SerialOrder"], dropna=False):
        sub = sub.sort_values("PhaseBin")
        coords = sub[pc_cols].to_numpy(dtype=float)
        if len(coords) < 3:
            continue
        diffs = np.diff(coords, axis=0)
        step_dist = np.linalg.norm(diffs, axis=1)
        radius_2d = np.linalg.norm(sub[["PC1", "PC2"]].to_numpy(dtype=float), axis=1)
        closure = float(np.linalg.norm(coords[-1] - coords[0]))
        path_length = float(step_dist.sum())
        straightness = closure / path_length if path_length > 0 else np.nan
        x = sub["PC1"].to_numpy(dtype=float)
        y = sub["PC2"].to_numpy(dtype=float)
        area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        rows.append({
            "Condition": condition,
            "Task": infer_task(condition),
            "TargetMs": infer_target_ms(condition),
            "SerialOrder": int(serial),
            "n_phase_bins": int(len(sub)),
            "median_units_contributing": float(pd.to_numeric(sub["n_units_contributing"], errors="coerce").median()),
            "mean_radius_pc12": float(np.mean(radius_2d)),
            "max_radius_pc12": float(np.max(radius_2d)),
            "path_length_pc123": path_length,
            "mean_speed_pc123_per_bin": float(np.mean(step_dist)) if len(step_dist) else np.nan,
            "peak_speed_pc123_per_bin": float(np.max(step_dist)) if len(step_dist) else np.nan,
            "loop_closure_pc123": closure,
            "straightness_closure_over_path": straightness,
            "area_pc12": area,
        })
    return pd.DataFrame(rows).sort_values(["Condition", "SerialOrder"])


def build_population_phase_distances(trajectory):
    if trajectory.empty:
        return pd.DataFrame()
    pc_cols = [c for c in ["PC1", "PC2", "PC3"] if c in trajectory.columns]
    if len(pc_cols) < 2:
        return pd.DataFrame()
    pairs = [
        ("PSC_550_solo", "PSC_550", "Predictibilidad PSC 550: solo vs mixto"),
        ("PSC_550", "PSC_850", "Intervalo PSC: 550 vs 850"),
        ("RIU_550", "RIU_850", "Intervalo RIU: 550 vs 850"),
        ("PSC_550", "RIU_550", "Tarea 550: PSC vs RIU"),
        ("PSC_850", "RIU_850", "Tarea 850: PSC vs RIU"),
    ]
    rows = []
    for a, b, label in pairs:
        ta = trajectory[trajectory["Condition"].eq(a)]
        tb = trajectory[trajectory["Condition"].eq(b)]
        if ta.empty or tb.empty:
            continue
        merged = ta.merge(
            tb,
            on=["SerialOrder", "PhaseBin"],
            suffixes=("_A", "_B"),
            how="inner",
        )
        if merged.empty:
            continue
        da = merged[[f"{c}_A" for c in pc_cols]].to_numpy(dtype=float)
        db = merged[[f"{c}_B" for c in pc_cols]].to_numpy(dtype=float)
        dist = np.linalg.norm(da - db, axis=1)
        rows.append({
            "Contrast": label,
            "ConditionA": a,
            "ConditionB": b,
            "n_matched_phase_bins": int(len(merged)),
            "mean_distance_pc123": float(np.mean(dist)),
            "median_distance_pc123": float(np.median(dist)),
            "peak_distance_pc123": float(np.max(dist)),
            "early_distance_pc123": float(np.mean(dist[merged["PhaseCenter_A"].le(0.25)])) if merged["PhaseCenter_A"].le(0.25).any() else np.nan,
            "late_distance_pc123": float(np.mean(dist[merged["PhaseCenter_A"].ge(0.75)])) if merged["PhaseCenter_A"].ge(0.75).any() else np.nan,
        })
    return pd.DataFrame(rows)


def build_session_population_trajectory_metrics(
    sequence_phase,
    sequence_features,
    n_components=3,
    smoothing_sigma_bins=1.0,
    min_units=12,
    min_states=12,
):
    if sequence_phase.empty or sequence_features.empty:
        return pd.DataFrame()
    valid_pairs = sequence_features[
        sequence_features["BiologicallyPlausible"]
        & sequence_features["SequenceGroup"].isin(["secuencia", "tap_reset"])
    ][["Session", "UnitId", "Condition", "SequenceGroup"]].drop_duplicates()
    if valid_pairs.empty:
        return pd.DataFrame()
    phase = sequence_phase.merge(valid_pairs, on=["Session", "UnitId", "Condition"], how="inner")
    if phase.empty:
        return pd.DataFrame()
    phase = phase.copy()
    for col in ["SerialOrder", "PhaseBin", "PhaseCenter", "GlobalPhase", "z_rate", "mean_rate_hz", "n_trials", "n_intervals"]:
        if col in phase.columns:
            phase[col] = pd.to_numeric(phase[col], errors="coerce")
    grouped = (
        phase.groupby(
            ["Session", "Condition", "SerialOrder", "PhaseBin", "PhaseCenter", "GlobalPhase", "UnitId"],
            dropna=False,
        )
        .agg(
            z_rate=("z_rate", "mean"),
            mean_rate_hz=("mean_rate_hz", "mean"),
            n_trials=("n_trials", "max"),
            n_intervals=("n_intervals", "max"),
        )
        .reset_index()
        .dropna(subset=["SerialOrder", "PhaseBin"])
    )
    grouped = grouped.sort_values(["Session", "Condition", "UnitId", "SerialOrder", "PhaseBin"])
    if smoothing_sigma_bins and smoothing_sigma_bins > 0:
        grouped["pca_signal"] = (
            grouped.groupby(["Session", "Condition", "UnitId", "SerialOrder"], group_keys=False)["z_rate"]
            .transform(lambda x: gaussian_filter1d(x.to_numpy(dtype=float), sigma=smoothing_sigma_bins, mode="nearest"))
        )
        signal_label = f"z_rate suavizado gaussiano en fase (sigma={smoothing_sigma_bins:g} bin)"
    else:
        grouped["pca_signal"] = grouped["z_rate"]
        signal_label = "z_rate por bin de fase sin suavizar"

    rows = []
    index_cols = ["SerialOrder", "PhaseBin", "PhaseCenter", "GlobalPhase"]
    for (session, condition), sub in grouped.groupby(["Session", "Condition"], dropna=False):
        state = sub.pivot_table(index=index_cols, columns="UnitId", values="pca_signal", aggfunc="mean")
        n_units_by_state = state.notna().sum(axis=1)
        state = state.fillna(0.0)
        variable_cols = state.columns[state.std(axis=0).gt(1e-9)]
        state = state[variable_cols]
        n_units = int(state.shape[1])
        n_states = int(state.shape[0])
        if n_units < min_units or n_states < min_states:
            rows.append({
                "Session": session,
                "Condition": condition,
                "Task": infer_task(condition),
                "TargetMs": infer_target_ms(condition),
                "status": "omitida_por_cobertura",
                "n_units": n_units,
                "n_states": n_states,
                "n_serial_orders": int(sub["SerialOrder"].nunique()),
                "n_phase_bins": int(sub["PhaseBin"].nunique()),
                "median_units_per_state": float(n_units_by_state.median()) if len(n_units_by_state) else np.nan,
                "median_trials_per_unit": float(sub.groupby("UnitId")["n_trials"].max().median()) if len(sub) else np.nan,
                "PCASignal": signal_label,
                "PCAOrientation": "filas=estados serial/fase dentro de sesión-condición; columnas=unidades",
            })
            continue
        n_comp = min(n_components, state.shape[0], state.shape[1])
        if n_comp < 2:
            continue
        pca = PCA(n_components=n_comp, random_state=0)
        scores = pca.fit_transform(state.values)
        traj = state.reset_index()[index_cols].copy()
        for idx in range(n_comp):
            traj[f"PC{idx + 1}"] = scores[:, idx]
        traj["n_units_contributing"] = n_units_by_state.values
        pc_cols = [c for c in ["PC1", "PC2", "PC3"] if c in traj.columns]
        coords_all = traj[pc_cols].to_numpy(dtype=float)
        radius_2d = np.linalg.norm(traj[["PC1", "PC2"]].to_numpy(dtype=float), axis=1)
        step_all = np.linalg.norm(np.diff(coords_all, axis=0), axis=1) if len(coords_all) > 1 else np.array([])
        serial_rows = []
        boundary_distances = []
        for serial, serial_sub in traj.groupby("SerialOrder", dropna=False):
            serial_sub = serial_sub.sort_values("PhaseBin")
            coords = serial_sub[pc_cols].to_numpy(dtype=float)
            if len(coords) < 3:
                continue
            diffs = np.diff(coords, axis=0)
            step_dist = np.linalg.norm(diffs, axis=1)
            closure = float(np.linalg.norm(coords[-1] - coords[0]))
            path_length = float(step_dist.sum())
            x = serial_sub["PC1"].to_numpy(dtype=float)
            y = serial_sub["PC2"].to_numpy(dtype=float)
            area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
            serial_rows.append({
                "serial": int(serial),
                "path_length": path_length,
                "mean_speed": float(np.mean(step_dist)) if len(step_dist) else np.nan,
                "peak_speed": float(np.max(step_dist)) if len(step_dist) else np.nan,
                "closure": closure,
                "straightness": closure / path_length if path_length > 0 else np.nan,
                "area": area,
            })
        serial_ids = sorted(traj["SerialOrder"].dropna().unique())
        for left, right in zip(serial_ids[:-1], serial_ids[1:]):
            left_sub = traj[traj["SerialOrder"].eq(left)].sort_values("PhaseBin")
            right_sub = traj[traj["SerialOrder"].eq(right)].sort_values("PhaseBin")
            if len(left_sub) and len(right_sub):
                boundary_distances.append(
                    float(np.linalg.norm(left_sub[pc_cols].iloc[-1].to_numpy(dtype=float) - right_sub[pc_cols].iloc[0].to_numpy(dtype=float)))
                )
        serial_df = pd.DataFrame(serial_rows)
        rows.append({
            "Session": session,
            "Condition": condition,
            "Task": infer_task(condition),
            "TargetMs": infer_target_ms(condition),
            "status": "ok",
            "n_units": n_units,
            "n_states": n_states,
            "n_serial_orders": int(traj["SerialOrder"].nunique()),
            "n_phase_bins": int(traj["PhaseBin"].nunique()),
            "median_units_per_state": float(n_units_by_state.median()) if len(n_units_by_state) else np.nan,
            "median_trials_per_unit": float(sub.groupby("UnitId")["n_trials"].max().median()) if len(sub) else np.nan,
            "explained_pc1": float(pca.explained_variance_ratio_[0]) if n_comp >= 1 else np.nan,
            "explained_pc2": float(pca.explained_variance_ratio_[1]) if n_comp >= 2 else np.nan,
            "explained_pc3": float(pca.explained_variance_ratio_[2]) if n_comp >= 3 else np.nan,
            "cumulative_pc3": float(np.sum(pca.explained_variance_ratio_[: min(3, n_comp)])),
            "mean_radius_pc12": float(np.mean(radius_2d)),
            "median_radius_pc12": float(np.median(radius_2d)),
            "max_radius_pc12": float(np.max(radius_2d)),
            "path_length_pc123": float(serial_df["path_length"].sum()) if len(serial_df) else np.nan,
            "mean_speed_pc123_per_bin": float(np.nanmean(serial_df["mean_speed"])) if len(serial_df) else (float(np.mean(step_all)) if len(step_all) else np.nan),
            "peak_speed_pc123_per_bin": float(np.nanmax(serial_df["peak_speed"])) if len(serial_df) else (float(np.max(step_all)) if len(step_all) else np.nan),
            "loop_closure_pc123": float(np.nanmedian(serial_df["closure"])) if len(serial_df) else np.nan,
            "straightness_closure_over_path": float(np.nanmedian(serial_df["straightness"])) if len(serial_df) else np.nan,
            "area_pc12": float(np.nansum(serial_df["area"])) if len(serial_df) else np.nan,
            "tap_boundary_distance_pc123": float(np.nanmedian(boundary_distances)) if boundary_distances else np.nan,
            "PCASignal": signal_label,
            "PCAOrientation": "filas=estados serial/fase dentro de sesión-condición; columnas=unidades",
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["ConditionOrder"] = out["Condition"].map({c: i for i, c in enumerate(CONDITION_ORDER)}).fillna(99)
        out = out.sort_values(["ConditionOrder", "Session"]).drop(columns=["ConditionOrder"])
    return out


def compare_session_metric(combined, condition_a, condition_b, metric, label):
    a = combined[combined["Condition"].eq(condition_a)][["Session", metric]].dropna()
    b = combined[combined["Condition"].eq(condition_b)][["Session", metric]].dropna()
    if a.empty or b.empty:
        return None
    a_vals = pd.to_numeric(a[metric], errors="coerce").dropna()
    b_vals = pd.to_numeric(b[metric], errors="coerce").dropna()
    paired = a.merge(b, on="Session", suffixes=("_A", "_B")).dropna()
    use_paired = len(paired) >= 4
    if use_paired:
        values_a = pd.to_numeric(paired[f"{metric}_A"], errors="coerce")
        values_b = pd.to_numeric(paired[f"{metric}_B"], errors="coerce")
        p_value = wilcoxon_p(values_a, values_b)
        delta = float(np.nanmedian(values_a - values_b))
        effect = float(delta / (np.nanmedian(np.abs(values_a - np.nanmedian(values_a))) + np.nanmedian(np.abs(values_b - np.nanmedian(values_b))) + EPS))
        test = "Wilcoxon pareado por sesión"
        paired_n = int(len(paired))
    else:
        p_value = mannwhitney_p(a_vals, b_vals)
        delta = float(np.nanmedian(a_vals) - np.nanmedian(b_vals))
        effect = cliffs_delta(a_vals, b_vals)
        test = "Mann-Whitney U entre sesiones"
        paired_n = int(len(paired))
    return {
        "Contrast": label,
        "ConditionA": condition_a,
        "ConditionB": condition_b,
        "Metric": metric,
        "MetricLabel": metric.replace("_", " "),
        "Test": test,
        "n_A": int(len(a_vals)),
        "n_B": int(len(b_vals)),
        "paired_n": paired_n,
        "median_A": float(np.nanmedian(a_vals)) if len(a_vals) else np.nan,
        "median_B": float(np.nanmedian(b_vals)) if len(b_vals) else np.nan,
        "delta_median_A_minus_B": delta,
        "effect_size": effect,
        "p_value": p_value,
    }


def build_session_level_condition_statistics(sequence_session_summary, session_trajectory_metrics=None):
    if sequence_session_summary is None or sequence_session_summary.empty:
        return pd.DataFrame()
    combined = sequence_session_summary.copy()
    if session_trajectory_metrics is not None and not session_trajectory_metrics.empty:
        traj = session_trajectory_metrics[session_trajectory_metrics["status"].eq("ok")].copy()
        keep = [
            "Session", "Condition", "n_units", "n_states", "cumulative_pc3",
            "mean_radius_pc12", "path_length_pc123", "mean_speed_pc123_per_bin",
            "peak_speed_pc123_per_bin", "loop_closure_pc123",
            "straightness_closure_over_path", "tap_boundary_distance_pc123",
        ]
        traj = traj[[c for c in keep if c in traj.columns]]
        combined = combined.merge(traj, on=["Session", "Condition"], how="outer", suffixes=("", "_trajectory"))
    contrasts = [
        ("PSC_550_solo", "PSC_550", "Predictibilidad PSC 550: solo vs mixto"),
        ("PSC_550", "PSC_850", "Intervalo PSC: 550 vs 850"),
        ("RIU_550", "RIU_850", "Intervalo RIU: 550 vs 850"),
        ("PSC_550", "RIU_550", "Tarea 550: PSC vs RIU"),
        ("PSC_850", "RIU_850", "Tarea 850: PSC vs RIU"),
    ]
    metrics = [
        "fraction_sequence",
        "fraction_tap_reset",
        "median_dynamic_range_z_sequence",
        "median_rate_hz",
        "median_fano",
        "median_reliability",
        "cumulative_pc3",
        "mean_radius_pc12",
        "path_length_pc123",
        "mean_speed_pc123_per_bin",
        "loop_closure_pc123",
        "straightness_closure_over_path",
        "tap_boundary_distance_pc123",
    ]
    labels = {
        "fraction_sequence": "Fracción secuencia",
        "fraction_tap_reset": "Fracción tap/reset",
        "median_dynamic_range_z_sequence": "Rango dinámico z de secuencia",
        "median_rate_hz": "Tasa mediana",
        "median_fano": "Fano mediano",
        "median_reliability": "Confiabilidad mediana",
        "cumulative_pc3": "Varianza acumulada PC1-PC3",
        "mean_radius_pc12": "Radio medio PC1-PC2",
        "path_length_pc123": "Longitud de trayectoria PC1-PC3",
        "mean_speed_pc123_per_bin": "Velocidad media PC1-PC3",
        "loop_closure_pc123": "Cierre de bucle PC1-PC3",
        "straightness_closure_over_path": "Rectitud cierre/longitud",
        "tap_boundary_distance_pc123": "Distancia entre intervalos consecutivos",
    }
    rows = []
    for condition_a, condition_b, contrast_label in contrasts:
        for metric in metrics:
            if metric not in combined.columns:
                continue
            row = compare_session_metric(combined, condition_a, condition_b, metric, contrast_label)
            if row is None:
                continue
            row["MetricLabel"] = labels.get(metric, metric)
            row["MetricFamily"] = "Trayectoria PCA" if metric in {
                "cumulative_pc3", "mean_radius_pc12", "path_length_pc123",
                "mean_speed_pc123_per_bin", "loop_closure_pc123",
                "straightness_closure_over_path", "tap_boundary_distance_pc123",
            } else "Fenotipo/tasa"
            rows.append(row)
    stats_df = pd.DataFrame(rows)
    if stats_df.empty:
        return stats_df
    stats_df["abs_effect_size"] = pd.to_numeric(stats_df["effect_size"], errors="coerce").abs()
    stats_df["minus_log10_p"] = -np.log10(pd.to_numeric(stats_df["p_value"], errors="coerce").clip(lower=1e-300))
    return stats_df.sort_values(["MetricFamily", "Contrast", "Metric"])


def build_population_pca_audit(sequence_phase, sequence_features, trajectory_tables):
    if sequence_phase.empty or sequence_features.empty:
        return pd.DataFrame()
    valid_pairs = sequence_features[
        sequence_features["BiologicallyPlausible"]
        & sequence_features["SequenceGroup"].isin(["secuencia", "tap_reset"])
    ][["UnitId", "Condition"]].drop_duplicates()
    phase = sequence_phase.merge(valid_pairs, on=["UnitId", "Condition"], how="inner")
    rows = []
    for label, trajectory in trajectory_tables:
        if trajectory is None or trajectory.empty:
            continue
        signal = trajectory["PCASignal"].iloc[0] if "PCASignal" in trajectory.columns else "no documentado"
        orientation = trajectory["PCAOrientation"].iloc[0] if "PCAOrientation" in trajectory.columns else "no documentada"
        for condition, traj_sub in trajectory.groupby("Condition", dropna=False):
            phase_sub = phase[phase["Condition"].eq(condition)]
            if phase_sub.empty:
                continue
            n_projected = float(pd.to_numeric(traj_sub["n_units_contributing"], errors="coerce").median())
            rows.append({
                "Analysis": label,
                "Condition": condition,
                "PCASignal": signal,
                "PCAOrientation": orientation,
                "n_states_points": int(len(traj_sub)),
                "n_serial_orders": int(traj_sub["SerialOrder"].nunique()),
                "n_phase_bins": int(traj_sub["PhaseBin"].nunique()),
                "n_units_projected_median_per_state": n_projected,
                "n_units_total": int(n_projected),
                "n_units_available_condition": int(phase_sub["UnitId"].nunique()),
                "median_trials_per_unit": float(pd.to_numeric(phase_sub.groupby("UnitId")["n_trials"].max(), errors="coerce").median()),
                "min_trials_per_unit": float(pd.to_numeric(phase_sub.groupby("UnitId")["n_trials"].max(), errors="coerce").min()),
                "median_intervals_per_unit": float(pd.to_numeric(phase_sub.groupby("UnitId")["n_intervals"].max(), errors="coerce").median()),
                "n_rows_phase_table": int(len(phase_sub)),
            })
    return pd.DataFrame(rows).sort_values(["Analysis", "Condition"])


def plot_population_pca_audit(audit, out_path):
    if audit is None or audit.empty:
        return
    df = audit.copy()
    analysis_label = {
        "PCA compartido mixto": "Compartido",
        "PCA global": "Global",
        "PCA por condicion": "Por condicion",
    }
    df["ShortLabel"] = [
        f"{analysis_label.get(str(row.Analysis), str(row.Analysis))} | {str(row.Condition).replace('_', ' ')}"
        for row in df.itertuples()
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, max(5.8, 0.36 * len(df) + 1.4)), sharey=True)
    y = np.arange(len(df))
    for ax, metric, title, ylabel in [
        (axes[0], "n_states_points", "Puntos temporales proyectados", "Estados condición-fase"),
        (axes[1], "n_units_total", "Unidades usadas", "Unidades plausibles moduladas"),
    ]:
        vals = pd.to_numeric(df[metric], errors="coerce").fillna(0).values
        colors = [CONDITION_COLORS.get(c, "#4b5563") for c in df["Condition"]]
        ax.barh(y, vals, color=colors, alpha=0.82)
        for yi, val in zip(y, vals):
            ax.text(val, yi, f" {val:.0f}", va="center", ha="left", fontsize=8, color="#374151")
        ax.set_xlabel(ylabel)
        ax.set_title(title, loc="left")
        ax.grid(True, axis="x", alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["ShortLabel"], fontsize=8)
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    axes[0].invert_yaxis()
    signal = str(df["PCASignal"].iloc[0]) if "PCASignal" in df.columns and len(df) else ""
    fig.suptitle("Auditoría de matrices PCA poblacionales", fontsize=13, fontweight="bold")
    fig.text(
        0.02,
        0.012,
        f"Señal: {signal}. Orientación: filas = estados temporales/fase; columnas = unidades. Cada punto de trayectoria es un estado neural poblacional.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def build_conditionwise_phase_pca(sequence_phase, sequence_features, n_components=4, smoothing_sigma_bins=1.0):
    if sequence_phase.empty or sequence_features.empty:
        return pd.DataFrame(), pd.DataFrame()
    grouped, _, _, signal_label = prepare_population_phase_matrix(
        sequence_phase,
        sequence_features,
        smoothing_sigma_bins=smoothing_sigma_bins,
    )
    if grouped.empty:
        return pd.DataFrame(), pd.DataFrame()
    trajectory_rows = []
    explained_rows = []
    for condition in [c for c in CONDITION_ORDER if c in set(grouped["Condition"])]:
        sub = grouped[grouped["Condition"].eq(condition)].copy()
        state = sub.pivot_table(
            index=["SerialOrder", "PhaseBin", "PhaseCenter", "GlobalPhase"],
            columns="UnitId",
            values="pca_signal",
            aggfunc="mean",
        )
        n_units = state.notna().sum(axis=1)
        state = state.fillna(0.0)
        variable_cols = state.columns[state.std(axis=0).gt(1e-9)]
        state = state[variable_cols]
        if state.empty or len(state) < 4:
            continue
        n_comp = min(n_components, state.shape[0], state.shape[1])
        pca = PCA(n_components=n_comp, random_state=0)
        scores = pca.fit_transform(state.values)
        traj = state.reset_index()[["SerialOrder", "PhaseBin", "PhaseCenter", "GlobalPhase"]].copy()
        traj.insert(0, "Condition", condition)
        for idx in range(n_comp):
            traj[f"PC{idx + 1}"] = scores[:, idx]
        traj["n_units_contributing"] = n_units.values
        traj["PCASignal"] = signal_label
        traj["PCAOrientation"] = "filas=estados serial/fase; columnas=unidades"
        trajectory_rows.append(traj)
        for idx, variance in enumerate(pca.explained_variance_ratio_):
            explained_rows.append({
                "Condition": condition,
                "Component": f"PC{idx + 1}",
                "ExplainedVarianceRatio": float(variance),
                "CumulativeExplainedVariance": float(np.sum(pca.explained_variance_ratio_[: idx + 1])),
                "n_units": int(state.shape[1]),
                "n_states": int(state.shape[0]),
                "PCASignal": signal_label,
                "PCAOrientation": "filas=estados serial/fase; columnas=unidades",
            })
    trajectory = pd.concat(trajectory_rows, ignore_index=True) if trajectory_rows else pd.DataFrame()
    explained = pd.DataFrame(explained_rows)
    if not trajectory.empty:
        trajectory["ConditionOrder"] = trajectory["Condition"].map({c: i for i, c in enumerate(CONDITION_ORDER)}).fillna(99)
        trajectory = trajectory.sort_values(["ConditionOrder", "SerialOrder", "PhaseBin"]).drop(columns=["ConditionOrder"])
    return trajectory, explained


def plot_population_pca_trajectories(trajectory, explained, out_path):
    if trajectory.empty or "PC2" not in trajectory.columns:
        return
    conditions = [c for c in CONDITION_ORDER if c in set(trajectory["Condition"])]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    ax = axes[0]
    for condition in conditions:
        sub_condition = trajectory[trajectory["Condition"].eq(condition)]
        color = CONDITION_COLORS.get(condition, "#4b5563")
        for serial, sub in sub_condition.groupby("SerialOrder"):
            sub = sub.sort_values("PhaseBin")
            alpha = 0.92 if int(serial) == 1 else 0.52
            ax.plot(sub["PC1"], sub["PC2"], color=color, linewidth=2.0, alpha=alpha)
            ax.scatter(sub["PC1"].iloc[0], sub["PC2"].iloc[0], s=28, color=color, marker="o", edgecolor="white", linewidth=0.5)
            ax.scatter(sub["PC1"].iloc[-1], sub["PC2"].iloc[-1], s=34, color=color, marker="s", edgecolor="white", linewidth=0.5)
        ax.plot([], [], color=color, linewidth=2.4, label=condition.replace("_", " "))
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Trayectorias poblacionales en PC1-PC2", loc="left")
    ax.grid(True, alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize="small", ncol=1)

    ax = axes[1]
    top = explained.head(6).copy()
    ax.bar(top["Component"], top["ExplainedVarianceRatio"] * 100, color="#386fa4", alpha=0.82, label="Varianza por PC")
    ax.plot(top["Component"], top["CumulativeExplainedVariance"] * 100, color="#c84b31", marker="o", linewidth=1.8, label="Acumulada")
    for i, row in top.iterrows():
        ax.text(i, row["ExplainedVarianceRatio"] * 100 + 0.8, f"{row['ExplainedVarianceRatio']*100:.1f}%", ha="center", fontsize=8)
    ax.set_ylabel("Varianza explicada (%)")
    ax.set_title("Dimensionalidad efectiva inicial", loc="left")
    ax.set_ylim(0, max(10, min(100, float(top["CumulativeExplainedVariance"].max() * 110))))
    ax.grid(True, axis="y", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize="small")
    fig.suptitle("Reducción dimensional de trayectorias tap-a-tap", fontsize=13, fontweight="bold")
    fig.text(
        0.02,
        0.012,
        "PCA común sobre estados condición-fase de una pseudopoblación: unidades plausibles y moduladas, actividad z-score por neurona; círculo=inicio de intervalo, cuadrado=fin.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.055, 1, 0.94])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_population_pc123_pairwise(trajectory, explained, out_path, title):
    if trajectory.empty or not {"PC1", "PC2", "PC3"}.issubset(trajectory.columns):
        return
    conditions = [c for c in CONDITION_ORDER if c in set(trajectory["Condition"])]
    pairs = [("PC1", "PC2"), ("PC1", "PC3"), ("PC2", "PC3")]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.2))
    for ax, (x_pc, y_pc) in zip(axes, pairs):
        for condition in conditions:
            sub_condition = trajectory[trajectory["Condition"].eq(condition)]
            color = CONDITION_COLORS.get(condition, "#4b5563")
            for serial, sub in sub_condition.groupby("SerialOrder"):
                sub = sub.sort_values("PhaseBin")
                alpha = 0.94 if int(serial) == 1 else 0.50
                ax.plot(sub[x_pc], sub[y_pc], color=color, linewidth=1.9, alpha=alpha)
                ax.scatter(
                    sub[x_pc].iloc[0],
                    sub[y_pc].iloc[0],
                    s=30,
                    color=color,
                    marker="o",
                    edgecolor="white",
                    linewidth=0.55,
                    zorder=3,
                )
                ax.scatter(
                    sub[x_pc].iloc[-1],
                    sub[y_pc].iloc[-1],
                    s=36,
                    color=color,
                    marker="s",
                    edgecolor="white",
                    linewidth=0.55,
                    zorder=3,
                )
            if (x_pc, y_pc) == pairs[0]:
                ax.plot([], [], color=color, linewidth=2.4, label=condition.replace("_", " "))
        ax.set_xlabel(x_pc)
        ax.set_ylabel(y_pc)
        ax.set_title(f"{x_pc}-{y_pc}", loc="left", fontsize=11)
        ax.axhline(0, color="#d8dee4", linewidth=0.8, zorder=0)
        ax.axvline(0, color="#d8dee4", linewidth=0.8, zorder=0)
        ax.grid(True, alpha=0.16)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize="small", loc="best")
    if explained is not None and not explained.empty and "CumulativeExplainedVariance" in explained.columns:
        pc3 = explained[explained["Component"].eq("PC3")]
        suffix = f" | PC1-PC3={float(pc3['CumulativeExplainedVariance'].iloc[0]) * 100:.1f}%" if len(pc3) else ""
    else:
        suffix = ""
    fig.suptitle(f"{title}{suffix}", fontsize=13, fontweight="bold")
    fig.text(
        0.02,
        0.012,
        "Tres proyecciones ortogonales de los primeros PCs. Cada punto/segmento sigue el orden temporal de fase; círculo=inicio del intervalo, cuadrado=fin.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_population_pc123_3d(trajectory, explained, out_path, title):
    if trajectory.empty or not {"PC1", "PC2", "PC3"}.issubset(trajectory.columns):
        return
    conditions = [c for c in CONDITION_ORDER if c in set(trajectory["Condition"])]
    fig = plt.figure(figsize=(10.8, 8.4))
    ax = fig.add_subplot(111, projection="3d")
    for condition in conditions:
        sub_condition = trajectory[trajectory["Condition"].eq(condition)]
        color = CONDITION_COLORS.get(condition, "#4b5563")
        for serial, sub in sub_condition.groupby("SerialOrder"):
            sub = sub.sort_values("PhaseBin")
            alpha = 0.95 if int(serial) == 1 else 0.55
            ax.plot(
                sub["PC1"],
                sub["PC2"],
                sub["PC3"],
                color=color,
                linewidth=2.1,
                alpha=alpha,
            )
            ax.scatter(
                sub["PC1"].iloc[0],
                sub["PC2"].iloc[0],
                sub["PC3"].iloc[0],
                s=42,
                color=color,
                marker="o",
                edgecolor="white",
                linewidth=0.7,
                depthshade=False,
            )
            ax.scatter(
                sub["PC1"].iloc[-1],
                sub["PC2"].iloc[-1],
                sub["PC3"].iloc[-1],
                s=48,
                color=color,
                marker="s",
                edgecolor="white",
                linewidth=0.7,
                depthshade=False,
            )
        ax.plot([], [], [], color=color, linewidth=2.6, label=condition.replace("_", " "))
    ax.set_xlabel("PC1", labelpad=8)
    ax.set_ylabel("PC2", labelpad=8)
    ax.set_zlabel("PC3", labelpad=8)
    ax.view_init(elev=22, azim=-58)
    ax.grid(True, alpha=0.22)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.98))
    if explained is not None and not explained.empty and "CumulativeExplainedVariance" in explained.columns:
        pc3 = explained[explained["Component"].eq("PC3")]
        suffix = f" | PC1-PC3={float(pc3['CumulativeExplainedVariance'].iloc[0]) * 100:.1f}%" if len(pc3) else ""
    else:
        suffix = ""
    fig.suptitle(f"{title}{suffix}", fontsize=13, fontweight="bold", y=0.965)
    fig.text(
        0.02,
        0.018,
        "Trayectoria 3D en los tres primeros PCs. Círculo=inicio de intervalo, cuadrado=fin; los segmentos siguen el orden temporal de fase.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.94])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_conditionwise_pc123_3d(trajectory, explained, out_path):
    if trajectory.empty or not {"PC1", "PC2", "PC3"}.issubset(trajectory.columns):
        return
    conditions = [c for c in CONDITION_ORDER if c in set(trajectory["Condition"])]
    n_cols = 2
    n_rows = int(np.ceil(len(conditions) / n_cols))
    fig = plt.figure(figsize=(12.8, 5.4 * n_rows))
    for idx, condition in enumerate(conditions, start=1):
        ax = fig.add_subplot(n_rows, n_cols, idx, projection="3d")
        sub_condition = trajectory[trajectory["Condition"].eq(condition)]
        color = CONDITION_COLORS.get(condition, "#4b5563")
        for serial, sub in sub_condition.groupby("SerialOrder"):
            sub = sub.sort_values("PhaseBin")
            ax.plot(sub["PC1"], sub["PC2"], sub["PC3"], color=color, linewidth=1.9, alpha=0.82)
            ax.scatter(sub["PC1"].iloc[0], sub["PC2"].iloc[0], sub["PC3"].iloc[0], s=34, color=color, marker="o", edgecolor="white", linewidth=0.55, depthshade=False)
            ax.scatter(sub["PC1"].iloc[-1], sub["PC2"].iloc[-1], sub["PC3"].iloc[-1], s=40, color=color, marker="s", edgecolor="white", linewidth=0.55, depthshade=False)
        ev3 = explained[(explained["Condition"].eq(condition)) & (explained["Component"].eq("PC3"))]
        n_units = int(ev3["n_units"].iloc[0]) if len(ev3) and "n_units" in ev3.columns else int(sub_condition["n_units_contributing"].median())
        suffix = f" | PC1-PC3={float(ev3['CumulativeExplainedVariance'].iloc[0]) * 100:.1f}% | n={n_units}" if len(ev3) else f" | n={n_units}"
        ax.set_title(condition.replace("_", " ") + suffix, loc="left", fontsize=9.5)
        ax.set_xlabel("PC1", labelpad=5)
        ax.set_ylabel("PC2", labelpad=5)
        ax.set_zlabel("PC3", labelpad=5)
        ax.view_init(elev=22, azim=-58)
        ax.grid(True, alpha=0.2)
    fig.suptitle("Trayectorias 3D PCA por condición", fontsize=13, fontweight="bold", y=0.985)
    fig.text(
        0.02,
        0.014,
        "Cada panel usa PCs propios de esa condición; no se interpretan distancias entre paneles, sólo geometría interna de la trayectoria.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.96])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_conditionwise_pca_trajectories(trajectory, explained, out_path):
    if trajectory.empty or "PC2" not in trajectory.columns:
        return
    conditions = [c for c in CONDITION_ORDER if c in set(trajectory["Condition"])]
    n_cols = 2
    n_rows = int(np.ceil(len(conditions) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12.8, 4.6 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, condition in zip(axes, conditions):
        sub_condition = trajectory[trajectory["Condition"].eq(condition)]
        color = CONDITION_COLORS.get(condition, "#4b5563")
        for serial, sub in sub_condition.groupby("SerialOrder"):
            sub = sub.sort_values("PhaseBin")
            ax.plot(sub["PC1"], sub["PC2"], color=color, linewidth=2.0, alpha=0.82)
            ax.scatter(sub["PC1"].iloc[0], sub["PC2"].iloc[0], s=28, color=color, marker="o", edgecolor="white", linewidth=0.5)
            ax.scatter(sub["PC1"].iloc[-1], sub["PC2"].iloc[-1], s=34, color=color, marker="s", edgecolor="white", linewidth=0.5)
        ev = explained[(explained["Condition"].eq(condition)) & (explained["Component"].eq("PC1"))]
        ev2 = explained[(explained["Condition"].eq(condition)) & (explained["Component"].eq("PC2"))]
        n_units = int(ev["n_units"].iloc[0]) if len(ev) and "n_units" in ev.columns else sub_condition["n_units_contributing"].median()
        title = condition.replace("_", " ")
        if len(ev) and len(ev2):
            title += f" | PC1+PC2={(float(ev['ExplainedVarianceRatio'].iloc[0])+float(ev2['ExplainedVarianceRatio'].iloc[0]))*100:.1f}% | n={n_units}"
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel("PC1 propio de condición")
        ax.set_ylabel("PC2 propio de condición")
        ax.grid(True, alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes[len(conditions):]:
        ax.axis("off")
    fig.suptitle("Trayectorias PCA por condición", fontsize=13, fontweight="bold")
    fig.text(
        0.02,
        0.012,
        "Cada condición se proyecta en su propio subespacio PCA; útil para detectar bucles/radio aun cuando las unidades no son compartidas entre diseños. Círculo=inicio, cuadrado=fin de intervalo.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.95])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_population_geometry(trajectory, geometry, out_path):
    if trajectory.empty or geometry.empty:
        return
    conditions = [c for c in CONDITION_ORDER if c in set(trajectory["Condition"])]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5))
    ax_radius, ax_speed = axes
    for condition in conditions:
        sub = trajectory[trajectory["Condition"].eq(condition)].copy()
        if sub.empty:
            continue
        sub["RadiusPC12"] = np.sqrt(sub["PC1"] ** 2 + sub["PC2"] ** 2)
        mean_radius = sub.groupby("PhaseCenter")["RadiusPC12"].mean().reset_index()
        ax_radius.plot(
            mean_radius["PhaseCenter"],
            mean_radius["RadiusPC12"],
            color=CONDITION_COLORS.get(condition, "#4b5563"),
            linewidth=2.0,
            label=condition.replace("_", " "),
        )
        speed_rows = []
        for _, serial_sub in sub.groupby("SerialOrder"):
            serial_sub = serial_sub.sort_values("PhaseBin")
            coords = serial_sub[[c for c in ["PC1", "PC2", "PC3"] if c in serial_sub.columns]].to_numpy(dtype=float)
            if len(coords) < 2:
                continue
            speed = np.linalg.norm(np.diff(coords, axis=0), axis=1)
            phase = serial_sub["PhaseCenter"].iloc[1:].to_numpy(dtype=float)
            speed_rows.append(pd.DataFrame({"PhaseCenter": phase, "Speed": speed}))
        if speed_rows:
            speed_df = pd.concat(speed_rows, ignore_index=True)
            mean_speed = speed_df.groupby("PhaseCenter")["Speed"].mean().reset_index()
            ax_speed.plot(
                mean_speed["PhaseCenter"],
                mean_speed["Speed"],
                color=CONDITION_COLORS.get(condition, "#4b5563"),
                linewidth=2.0,
                label=condition.replace("_", " "),
            )
    for ax, ylabel, title in [
        (ax_radius, "Radio en PC1-PC2", "Amplitud/radio de la trayectoria"),
        (ax_speed, "Velocidad local en PC1-PC3", "Velocidad de recorrido"),
    ]:
        ax.set_xlabel("Fase normalizada dentro del intervalo tap-a-tap")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.grid(True, alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize="small")
    fig.suptitle("Geometría de trayectorias poblacionales", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_population_condition_distances(distance_summary, out_path):
    if distance_summary is None or distance_summary.empty:
        return
    df = distance_summary.copy()
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10.6, max(4.5, 0.7 * len(df) + 1.6)))
    ax.barh(y, pd.to_numeric(df["mean_distance_pc123"], errors="coerce"), color="#4b5563", alpha=0.78)
    for yi, row in enumerate(df.to_dict(orient="records")):
        ax.text(
            row["mean_distance_pc123"],
            yi,
            f"  pico={row['peak_distance_pc123']:.2f}, bins={int(row['n_matched_phase_bins'])}",
            va="center",
            fontsize=8,
            color="#374151",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(df["Contrast"].astype(str))
    ax.set_xlabel("Distancia media entre trayectorias en PC1-PC3")
    ax.set_title("Separación geométrica entre condiciones")
    ax.grid(True, axis="x", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_session_trajectory_metrics(session_trajectory_metrics, out_path):
    if session_trajectory_metrics is None or session_trajectory_metrics.empty:
        return
    df = session_trajectory_metrics[session_trajectory_metrics["status"].eq("ok")].copy()
    if df.empty:
        return
    metrics = [
        ("cumulative_pc3", "Varianza acumulada PC1-PC3", "% varianza"),
        ("mean_radius_pc12", "Radio medio PC1-PC2", "Radio PCA"),
        ("mean_speed_pc123_per_bin", "Velocidad media PC1-PC3", "Distancia/bin"),
        ("loop_closure_pc123", "Cierre del bucle", "Distancia inicio-fin"),
    ]
    conditions = [c for c in CONDITION_ORDER if c in set(df["Condition"])]
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6))
    axes = axes.ravel()
    rng = np.random.default_rng(21)
    for ax, (metric, title, ylabel) in zip(axes, metrics):
        ymax = None
        for i, condition in enumerate(conditions):
            vals = pd.to_numeric(df[df["Condition"].eq(condition)][metric], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().values
            if len(vals) == 0:
                continue
            plot_vals = vals * 100 if metric == "cumulative_pc3" else vals
            jitter = rng.uniform(-0.12, 0.12, size=len(plot_vals))
            ax.scatter(
                np.full(len(plot_vals), i) + jitter,
                plot_vals,
                s=32,
                color=CONDITION_COLORS.get(condition, "#4b5563"),
                alpha=0.58,
                linewidths=0,
            )
            med = float(np.nanmedian(plot_vals))
            q1 = float(np.nanpercentile(plot_vals, 25))
            q3 = float(np.nanpercentile(plot_vals, 75))
            ax.plot([i - 0.24, i + 0.24], [med, med], color="#111827", linewidth=2.0)
            ax.plot([i, i], [q1, q3], color="#111827", linewidth=1.5)
            ax.text(i, med, f" n={len(plot_vals)}", ha="left", va="bottom", fontsize=8, color="#374151")
            ymax = max(ymax or np.nanmax(plot_vals), np.nanmax(plot_vals))
        ax.set_xticks(np.arange(len(conditions)))
        ax.set_xticklabels([c.replace("_", " ") for c in conditions], rotation=22, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(True, axis="y", alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Métricas de trayectoria por sesión-condición", fontsize=13, fontweight="bold")
    fig.text(
        0.02,
        0.014,
        "Cada punto es una sesión-condición con >=12 unidades plausibles moduladas. Línea horizontal = mediana, línea vertical = IQR. PCA calculado dentro de cada sesión-condición.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.055, 1, 0.95])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_session_level_effect_sizes(session_condition_stats, out_path):
    if session_condition_stats is None or session_condition_stats.empty:
        return
    df = session_condition_stats.copy()
    df["effect_size"] = pd.to_numeric(df["effect_size"], errors="coerce")
    df["p_value"] = pd.to_numeric(df["p_value"], errors="coerce")
    focus_metrics = [
        "fraction_sequence",
        "fraction_tap_reset",
        "mean_radius_pc12",
        "mean_speed_pc123_per_bin",
        "loop_closure_pc123",
        "cumulative_pc3",
    ]
    df = df[df["Metric"].isin(focus_metrics)].dropna(subset=["effect_size"])
    if df.empty:
        return
    df["ShortContrast"] = df["Contrast"].astype(str).str.replace("Predictibilidad PSC 550: ", "", regex=False)
    df["RowLabel"] = df["MetricLabel"].astype(str) + " | " + df["ShortContrast"]
    df = df.sort_values(["MetricFamily", "Metric", "Contrast"])
    y = np.arange(len(df))
    colors = np.where(df["MetricFamily"].eq("Trayectoria PCA"), "#386fa4", "#c84b31")
    fig, ax = plt.subplots(figsize=(12.2, max(6.2, 0.38 * len(df) + 1.8)))
    ax.axvline(0, color="#111827", linewidth=1.0, alpha=0.75)
    ax.barh(y, df["effect_size"], color=colors, alpha=0.82)
    xmin = min(-0.25, float(df["effect_size"].min()) - 0.18)
    xmax = max(0.25, float(df["effect_size"].max()) + 0.18)
    for yi, row in enumerate(df.to_dict(orient="records")):
        p = row.get("p_value", np.nan)
        if not np.isfinite(p) or p >= 0.05:
            continue
        if p < 0.001:
            p_txt = "***"
        elif p < 0.01:
            p_txt = "**"
        else:
            p_txt = "*"
        x_text = row["effect_size"] + (0.035 if row["effect_size"] >= 0 else -0.035)
        x_text = min(max(x_text, xmin + 0.04), xmax - 0.04)
        ax.text(
            x_text,
            yi,
            p_txt,
            ha="left" if row["effect_size"] >= 0 else "right",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#374151",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(df["RowLabel"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Tamaño de efecto a nivel sesión (A - B)")
    ax.set_title("Contrastes estadísticos: efectos por sesión", loc="left")
    ax.set_xlim(xmin, xmax)
    ax.grid(True, axis="x", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.plot([], [], color="#c84b31", linewidth=7, alpha=0.82, label="Fenotipo/tasa")
    ax.plot([], [], color="#386fa4", linewidth=7, alpha=0.82, label="Trayectoria PCA")
    ax.legend(frameon=False, loc="lower right")
    fig.text(
        0.02,
        0.014,
        "Prueba pareada Wilcoxon si hay sesiones con ambas condiciones; si no, Mann-Whitney. * p<0.05, ** p<0.01, *** p<0.001. p exactos y n están en la tabla/CSV.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.055, 1, 0.96])
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def save_selectivity_summary(selectivity, out_dir):
    if selectivity.empty:
        pd.DataFrame().to_csv(out_dir / "selectivity_summary.csv", index=False)
        return
    rows = []
    for epoch, sub in selectivity.groupby("Epoch", dropna=False):
        row = {"Epoch": epoch, "EpochOrder": int(sub["EpochOrder"].iloc[0])}
        for col in ["selectivity_psc_riu", "selectivity_550_850", "selectivity_psc550solo_psc550"]:
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            row[f"{col}_n"] = int(len(vals))
            row[f"{col}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{col}_mean_abs"] = float(vals.abs().mean()) if len(vals) else np.nan
            p_col = {
                "selectivity_psc_riu": "p_psc_vs_riu",
                "selectivity_550_850": "p_550_vs_850",
                "selectivity_psc550solo_psc550": "p_psc550solo_vs_psc550",
            }[col]
            pvals = pd.to_numeric(sub[p_col], errors="coerce").dropna()
            row[f"{col}_p_lt_0_05"] = float((pvals < 0.05).mean()) if len(pvals) else np.nan
        rows.append(row)
    pd.DataFrame(rows).sort_values("EpochOrder").to_csv(out_dir / "selectivity_summary.csv", index=False)


def rebuild_session_statistics_from_existing(out_dir):
    required = {
        "sequence_phase": out_dir / "neural_sequence_unit_phase.csv",
        "sequence_features": out_dir / "neural_sequence_features.csv",
        "sequence_session_summary": out_dir / "neural_sequence_session_summary.csv",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Faltan tablas ML previas para modo rapido: {', '.join(missing)}")
    print("[*] Modo rapido: recalculando estadistica de sesion desde CSV existentes")
    sequence_phase = pd.read_csv(required["sequence_phase"])
    sequence_features = pd.read_csv(required["sequence_features"])
    sequence_session_summary = pd.read_csv(required["sequence_session_summary"])
    session_trajectory_metrics = build_session_population_trajectory_metrics(sequence_phase, sequence_features)
    session_level_condition_stats = build_session_level_condition_statistics(
        sequence_session_summary,
        session_trajectory_metrics,
    )
    session_trajectory_metrics.to_csv(out_dir / "population_session_trajectory_metrics.csv", index=False)
    session_level_condition_stats.to_csv(out_dir / "session_level_condition_statistics.csv", index=False)
    plot_session_trajectory_metrics(
        session_trajectory_metrics,
        out_dir / "population_session_trajectory_metrics.png",
    )
    plot_session_level_effect_sizes(
        session_level_condition_stats,
        out_dir / "session_level_effect_sizes.png",
    )
    print(
        "    -> estadistica de sesion: "
        f"{len(session_trajectory_metrics)} filas de trayectorias | "
        f"{len(session_level_condition_stats)} contrastes-metrica"
    )


def main():
    year = os.environ.get("PIPELINE_SUMMARY_YEAR", "2026").strip()
    year_root = RESULTS_ROOT / year
    out_dir = ANALYTICS_ROOT / year / "_ml"
    out_dir.mkdir(parents=True, exist_ok=True)
    if boolish(os.environ.get("PIPELINE_ML_REUSE_EXISTING", "0")):
        rebuild_session_statistics_from_existing(out_dir)
        return

    print(f"[*] Construyendo tabla neuron_trial_features para {year}")
    features = load_neuron_trial_features(year_root)
    features.to_csv(out_dir / "neuron_trial_features.csv", index=False)
    print(f"    -> filas: {len(features)} | unidades: {features['UnitId'].nunique() if not features.empty else 0}")

    print("[*] Resumiendo épocas, selectividad y latencias")
    epoch_summary = build_epoch_summary(features)
    selectivity = build_selectivity(features)
    latency = build_latency_table(year_root)
    decoding = build_decoding(features)
    unit_quality = build_unit_quality(epoch_summary, year_root)
    print("[*] Construyendo secuencias normalizadas tap-a-tap")
    sequence_phase, sequence_peaks = build_normalized_sequences(year_root)
    sequence_features = build_sequence_feature_table(sequence_peaks, unit_quality, epoch_summary)
    sequence_session_summary = build_sequence_session_summary(sequence_features)
    sequence_condition_stats = build_sequence_condition_statistics(sequence_features, sequence_session_summary)
    population_trajectory, population_pca_explained, population_pca_loadings = build_population_phase_pca(
        sequence_phase,
        sequence_features,
    )
    population_geometry = build_population_trajectory_geometry(population_trajectory)
    population_distances = build_population_phase_distances(population_trajectory)
    conditionwise_trajectory, conditionwise_explained = build_conditionwise_phase_pca(sequence_phase, sequence_features)
    mixed_shared_conditions = ["PSC_550", "PSC_850", "RIU_550", "RIU_850"]
    mixed_shared_trajectory, mixed_shared_explained, mixed_shared_loadings = build_population_phase_pca(
        sequence_phase,
        sequence_features,
        shared_conditions=mixed_shared_conditions,
    )
    mixed_shared_geometry = build_population_trajectory_geometry(mixed_shared_trajectory)
    mixed_shared_distances = build_population_phase_distances(mixed_shared_trajectory)
    population_pca_audit = build_population_pca_audit(
        sequence_phase,
        sequence_features,
        [
            ("PCA global", population_trajectory),
            ("PCA por condicion", conditionwise_trajectory),
            ("PCA compartido mixto", mixed_shared_trajectory),
        ],
    )
    session_trajectory_metrics = build_session_population_trajectory_metrics(sequence_phase, sequence_features)
    session_level_condition_stats = build_session_level_condition_statistics(
        sequence_session_summary,
        session_trajectory_metrics,
    )

    epoch_summary.to_csv(out_dir / "neuron_epoch_summary.csv", index=False)
    selectivity.to_csv(out_dir / "neuron_selectivity.csv", index=False)
    latency.to_csv(out_dir / "neuron_latency.csv", index=False)
    decoding.to_csv(out_dir / "population_decoding.csv", index=False)
    unit_quality.to_csv(out_dir / "neural_unit_quality.csv", index=False)
    sequence_phase.to_csv(out_dir / "neural_sequence_unit_phase.csv", index=False)
    sequence_peaks.to_csv(out_dir / "neural_sequence_peak_order.csv", index=False)
    sequence_features.to_csv(out_dir / "neural_sequence_features.csv", index=False)
    sequence_session_summary.to_csv(out_dir / "neural_sequence_session_summary.csv", index=False)
    sequence_condition_stats.to_csv(out_dir / "neural_sequence_condition_statistics.csv", index=False)
    population_trajectory.to_csv(out_dir / "population_phase_pca_trajectory.csv", index=False)
    population_pca_explained.to_csv(out_dir / "population_phase_pca_explained_variance.csv", index=False)
    population_pca_loadings.to_csv(out_dir / "population_phase_pca_top_loadings.csv", index=False)
    population_geometry.to_csv(out_dir / "population_phase_geometry.csv", index=False)
    population_distances.to_csv(out_dir / "population_phase_condition_distances.csv", index=False)
    conditionwise_trajectory.to_csv(out_dir / "population_conditionwise_pca_trajectory.csv", index=False)
    conditionwise_explained.to_csv(out_dir / "population_conditionwise_pca_explained_variance.csv", index=False)
    mixed_shared_trajectory.to_csv(out_dir / "population_mixed_shared_pca_trajectory.csv", index=False)
    mixed_shared_explained.to_csv(out_dir / "population_mixed_shared_pca_explained_variance.csv", index=False)
    mixed_shared_loadings.to_csv(out_dir / "population_mixed_shared_pca_top_loadings.csv", index=False)
    mixed_shared_geometry.to_csv(out_dir / "population_mixed_shared_geometry.csv", index=False)
    mixed_shared_distances.to_csv(out_dir / "population_mixed_shared_condition_distances.csv", index=False)
    population_pca_audit.to_csv(out_dir / "population_pca_audit.csv", index=False)
    session_trajectory_metrics.to_csv(out_dir / "population_session_trajectory_metrics.csv", index=False)
    session_level_condition_stats.to_csv(out_dir / "session_level_condition_statistics.csv", index=False)
    save_selectivity_summary(selectivity, out_dir)
    save_sequence_group_summary(sequence_peaks, out_dir)
    save_sequence_feature_summary(sequence_features, out_dir)
    save_global_summary(features, epoch_summary, selectivity, latency, decoding, sequence_phase, out_dir, unit_quality)

    print("[*] Generando figuras integradoras")
    plot_epoch_rates(epoch_summary, out_dir / "global_epoch_rates.png")
    plot_selectivity(selectivity, out_dir / "selectivity_distributions.png")
    plot_reliability_fano(epoch_summary, out_dir / "reliability_fano.png")
    plot_decoding(decoding, out_dir / "decoding_summary.png")
    plot_neural_sequences(sequence_phase, sequence_peaks, out_dir / "neural_sequence_heatmaps.png")
    plot_neural_sequence_groups(sequence_phase, sequence_peaks, out_dir / "neural_sequence_group_heatmaps.png")
    plot_quality_filtered_sequences(
        sequence_phase,
        sequence_peaks,
        unit_quality,
        out_dir / "neural_sequence_quality_filtered_heatmaps.png",
    )
    plot_sequence_peak_phase_distributions(sequence_features, out_dir / "sequence_peak_phase_distributions.png")
    plot_sequence_modulation_scatter(sequence_features, out_dir / "sequence_peak_modulation_scatter.png")
    plot_sequence_recruitment_curves(sequence_features, out_dir / "sequence_recruitment_curves.png")
    plot_sequence_group_composition(sequence_features, out_dir / "sequence_group_composition.png")
    plot_sequence_session_fractions(sequence_session_summary, out_dir / "sequence_session_fractions.png")
    plot_sequence_contrast_effects(sequence_condition_stats, out_dir / "sequence_contrast_effects.png")
    plot_population_pca_trajectories(
        population_trajectory,
        population_pca_explained,
        out_dir / "population_phase_pca_trajectories.png",
    )
    plot_population_pc123_pairwise(
        population_trajectory,
        population_pca_explained,
        out_dir / "population_phase_pc123_pairwise.png",
        "PCA global de pseudopoblacion: PC1-PC3",
    )
    plot_population_pc123_3d(
        population_trajectory,
        population_pca_explained,
        out_dir / "population_phase_pc123_3d.png",
        "PCA global de pseudopoblacion 3D",
    )
    plot_population_geometry(
        population_trajectory,
        population_geometry,
        out_dir / "population_phase_geometry.png",
    )
    plot_population_condition_distances(
        population_distances,
        out_dir / "population_phase_condition_distances.png",
    )
    plot_conditionwise_pca_trajectories(
        conditionwise_trajectory,
        conditionwise_explained,
        out_dir / "population_conditionwise_pca_trajectories.png",
    )
    plot_conditionwise_pc123_3d(
        conditionwise_trajectory,
        conditionwise_explained,
        out_dir / "population_conditionwise_pc123_3d.png",
    )
    plot_population_pca_trajectories(
        mixed_shared_trajectory,
        mixed_shared_explained,
        out_dir / "population_mixed_shared_pca_trajectories.png",
    )
    plot_population_pc123_pairwise(
        mixed_shared_trajectory,
        mixed_shared_explained,
        out_dir / "population_mixed_shared_pc123_pairwise.png",
        "PCA compartido mixto: PC1-PC3",
    )
    plot_population_pc123_3d(
        mixed_shared_trajectory,
        mixed_shared_explained,
        out_dir / "population_mixed_shared_pc123_3d.png",
        "PCA compartido mixto 3D",
    )
    plot_population_geometry(
        mixed_shared_trajectory,
        mixed_shared_geometry,
        out_dir / "population_mixed_shared_geometry.png",
    )
    plot_population_pca_audit(population_pca_audit, out_dir / "population_pca_audit.png")
    plot_session_trajectory_metrics(
        session_trajectory_metrics,
        out_dir / "population_session_trajectory_metrics.png",
    )
    plot_session_level_effect_sizes(
        session_level_condition_stats,
        out_dir / "session_level_effect_sizes.png",
    )

    print(f"Wrote neural ML outputs to {out_dir}")
    print(
        "Features: "
        f"{len(features)} rows | Epoch summaries: {len(epoch_summary)} | "
        f"Selectivity: {len(selectivity)} | Latency: {len(latency)} | "
        f"Decoding: {len(decoding)} | Sequence bins: {len(sequence_phase)} | "
        f"Session trajectory metrics: {len(session_trajectory_metrics)} | "
        f"Session stats: {len(session_level_condition_stats)}"
    )


if __name__ == "__main__":
    main()
