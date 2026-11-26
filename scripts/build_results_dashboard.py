#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a static dashboard for processed spike-sorting/LFP outputs.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1]
from rutas_pipeline import ANALYTICS_ROOT, RESULTS_ROOT
from canales import es_canal_neural
PROCESSED_ROOT = ANALYTICS_ROOT
OUTPUT_FOLDER = "Unsupervised_UMAP"


def sanitize_json_value(value):
    if isinstance(value, dict):
        return {key: sanitize_json_value(val) for key, val in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def html_escape(value):
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def dashboard_rel(path, year):
    if not path:
        return ""
    text = str(path)
    prefix = f"{year}/"
    if text.startswith(prefix):
        relative = Path(text[len(prefix):])
        if relative.parts and relative.parts[0].startswith("_"):
            return "../" + relative.as_posix()
        return "../../../02_resultados_primarios/" + prefix + relative.as_posix()
    return text

def as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "si", "sí")
    return bool(value)


def waveform_plot(output_dir):
    labels_path = output_dir / "labels_umap.npy"
    wf_path = output_dir.parent / "Waveforms.csv"
    out_path = output_dir / "WaveformClusters.png"
    if not labels_path.exists() or not wf_path.exists():
        return ""
    if out_path.exists():
        newest_input = max(labels_path.stat().st_mtime, wf_path.stat().st_mtime)
        if out_path.stat().st_mtime >= newest_input:
            return str(out_path)

    try:
        labels = np.load(labels_path)
        waveforms = pd.read_csv(wf_path, header=None).values.astype(float)
    except Exception:
        return ""
    if len(labels) != len(waveforms) or len(labels) == 0:
        return ""

    unique, counts = np.unique(labels[labels != -1], return_counts=True)
    if len(unique) == 0:
        return ""
    order = unique[np.argsort(counts)[::-1]][:10]
    cmap = plt.get_cmap("tab10")
    x = np.linspace(-0.5, 1.1, waveforms.shape[1])

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for idx, label in enumerate(order):
        cluster = waveforms[labels == label]
        if len(cluster) == 0:
            continue
        mean = cluster.mean(axis=0)
        sem = cluster.std(axis=0) / np.sqrt(max(1, len(cluster)))
        color = cmap(idx % 10)
        ax.plot(x, mean, color=color, linewidth=1.8, label=f"Cluster {int(label)} n={len(cluster)}")
        ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.16, linewidth=0)

    ax.axvline(0, color="#555555", linestyle=":", linewidth=0.8)
    ax.set_title(f"{output_dir.parent.name} | forma media de espiga por cluster")
    ax.set_xlabel("Tiempo relativo al valle (ms aprox.)")
    ax.set_ylabel("Amplitud normalizada")
    ax.grid(True, alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize="x-small", frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close("all")
    return str(out_path)


def build_waveform_plots(neurons_df, year_root):
    made = {}
    for _, row in neurons_df.iterrows():
        raster = str(row.get("RasterPSTH", ""))
        if not raster:
            continue
        rel = raster
        if rel.startswith("2026/") or rel.startswith("2024/"):
            rel = rel.split("/", 1)[1]
        output_dir = year_root / Path(rel).parent
        key = str(output_dir)
        if key not in made:
            made[key] = waveform_plot(output_dir)
    return made


def load_tables(year):
    summary_dir = PROCESSED_ROOT / year / "_summary"
    session_df = pd.read_csv(summary_dir / "session_summary.csv")
    condition_df = pd.read_csv(summary_dir / "condition_trial_summary.csv")
    neurons_df = pd.read_csv(summary_dir / "neuron_outputs.csv")
    neurons_df = neurons_df.loc[pd.to_numeric(neurons_df["Electrode"].str.lstrip("e"), errors="coerce").map(es_canal_neural)]
    condition_neural_path = summary_dir / "condition_neural_summary.csv"
    condition_neural_df = pd.read_csv(condition_neural_path) if condition_neural_path.exists() else pd.DataFrame()
    return session_df, condition_df, neurons_df, condition_neural_df


def load_behavior_tables(year):
    behavior_dir = PROCESSED_ROOT / year / "_behavior"
    timing_path = behavior_dir / "condition_timing_summary.csv"
    serial_path = behavior_dir / "serial_correction_summary.csv"
    figures_path = behavior_dir / "session_figures.csv"
    global_summary_path = behavior_dir / "global_condition_summary.csv"
    global_figures_path = behavior_dir / "global_figures.csv"
    ml_features_path = behavior_dir / "ml_feature_table.csv"
    timing_df = pd.read_csv(timing_path) if timing_path.exists() else pd.DataFrame()
    serial_df = pd.read_csv(serial_path) if serial_path.exists() else pd.DataFrame()
    figures_df = pd.read_csv(figures_path) if figures_path.exists() else pd.DataFrame()
    global_summary_df = pd.read_csv(global_summary_path) if global_summary_path.exists() else pd.DataFrame()
    global_figures_df = pd.read_csv(global_figures_path) if global_figures_path.exists() else pd.DataFrame()
    ml_features_df = pd.read_csv(ml_features_path) if ml_features_path.exists() else pd.DataFrame()
    return timing_df, serial_df, figures_df, global_summary_df, global_figures_df, ml_features_df


def load_neural_ml_tables(year):
    ml_dir = PROCESSED_ROOT / year / "_ml"
    summary_path = ml_dir / "ml_global_summary.csv"
    decoding_path = ml_dir / "population_decoding.csv"
    selectivity_path = ml_dir / "selectivity_summary.csv"
    sequence_group_summary_path = ml_dir / "neural_sequence_group_summary.csv"
    sequence_feature_summary_path = ml_dir / "neural_sequence_feature_summary.csv"
    sequence_session_summary_path = ml_dir / "neural_sequence_session_summary.csv"
    sequence_condition_stats_path = ml_dir / "neural_sequence_condition_statistics.csv"
    unit_quality_path = ml_dir / "neural_unit_quality.csv"
    latency_path = ml_dir / "neuron_latency.csv"
    epoch_summary_path = ml_dir / "neuron_epoch_summary.csv"
    features_path = ml_dir / "neuron_trial_features.csv"
    sequence_path = ml_dir / "neural_sequence_unit_phase.csv"
    sequence_peaks_path = ml_dir / "neural_sequence_peak_order.csv"
    sequence_features_path = ml_dir / "neural_sequence_features.csv"
    population_pca_trajectory_path = ml_dir / "population_phase_pca_trajectory.csv"
    population_geometry_path = ml_dir / "population_phase_geometry.csv"
    population_distances_path = ml_dir / "population_phase_condition_distances.csv"
    conditionwise_pca_trajectory_path = ml_dir / "population_conditionwise_pca_trajectory.csv"
    mixed_shared_pca_trajectory_path = ml_dir / "population_mixed_shared_pca_trajectory.csv"
    mixed_shared_geometry_path = ml_dir / "population_mixed_shared_geometry.csv"
    population_pca_audit_path = ml_dir / "population_pca_audit.csv"
    session_trajectory_metrics_path = ml_dir / "population_session_trajectory_metrics.csv"
    session_level_stats_path = ml_dir / "session_level_condition_statistics.csv"

    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    decoding_df = pd.read_csv(decoding_path) if decoding_path.exists() else pd.DataFrame()
    selectivity_df = pd.read_csv(selectivity_path) if selectivity_path.exists() else pd.DataFrame()
    sequence_group_df = pd.read_csv(sequence_group_summary_path) if sequence_group_summary_path.exists() else pd.DataFrame()
    sequence_feature_summary_df = pd.read_csv(sequence_feature_summary_path) if sequence_feature_summary_path.exists() else pd.DataFrame()
    sequence_session_summary_df = pd.read_csv(sequence_session_summary_path) if sequence_session_summary_path.exists() else pd.DataFrame()
    sequence_condition_stats_df = pd.read_csv(sequence_condition_stats_path) if sequence_condition_stats_path.exists() else pd.DataFrame()
    session_trajectory_metrics_df = pd.read_csv(session_trajectory_metrics_path) if session_trajectory_metrics_path.exists() else pd.DataFrame()
    session_level_stats_df = pd.read_csv(session_level_stats_path) if session_level_stats_path.exists() else pd.DataFrame()
    condition_order = {"PSC_550": 0, "PSC_550_solo": 1, "PSC_850": 2, "RIU_550": 3, "RIU_850": 4}
    group_order = {"Secuencia": 0, "Tap/reset": 1, "Baja modulación": 2}
    if len(sequence_feature_summary_df):
        sequence_feature_summary_df = sequence_feature_summary_df.assign(
            _condition_order=sequence_feature_summary_df["Condition"].map(condition_order).fillna(99),
            _quality_order=np.where(sequence_feature_summary_df["BiologicallyPlausible"].astype(bool), 0, 1),
            _group_order=sequence_feature_summary_df["SequenceGroup"].map(group_order).fillna(99),
        ).sort_values(["_condition_order", "_quality_order", "_group_order"])
        sequence_feature_summary_df = sequence_feature_summary_df.drop(
            columns=["_condition_order", "_quality_order", "_group_order"]
        )

    figures = {
        "EpochRates": dashboard_rel(f"{year}/_ml/global_epoch_rates.png", year) if (ml_dir / "global_epoch_rates.png").exists() else "",
        "Selectivity": dashboard_rel(f"{year}/_ml/selectivity_distributions.png", year) if (ml_dir / "selectivity_distributions.png").exists() else "",
        "ReliabilityFano": dashboard_rel(f"{year}/_ml/reliability_fano.png", year) if (ml_dir / "reliability_fano.png").exists() else "",
        "Decoding": dashboard_rel(f"{year}/_ml/decoding_summary.png", year) if (ml_dir / "decoding_summary.png").exists() else "",
        "NeuralSequences": dashboard_rel(f"{year}/_ml/neural_sequence_heatmaps.png", year) if (ml_dir / "neural_sequence_heatmaps.png").exists() else "",
        "NeuralSequenceGroups": dashboard_rel(f"{year}/_ml/neural_sequence_group_heatmaps.png", year) if (ml_dir / "neural_sequence_group_heatmaps.png").exists() else "",
        "NeuralSequenceQuality": dashboard_rel(f"{year}/_ml/neural_sequence_quality_filtered_heatmaps.png", year) if (ml_dir / "neural_sequence_quality_filtered_heatmaps.png").exists() else "",
        "PeakPhase": dashboard_rel(f"{year}/_ml/sequence_peak_phase_distributions.png", year) if (ml_dir / "sequence_peak_phase_distributions.png").exists() else "",
        "PeakModulation": dashboard_rel(f"{year}/_ml/sequence_peak_modulation_scatter.png", year) if (ml_dir / "sequence_peak_modulation_scatter.png").exists() else "",
        "Recruitment": dashboard_rel(f"{year}/_ml/sequence_recruitment_curves.png", year) if (ml_dir / "sequence_recruitment_curves.png").exists() else "",
        "SequenceComposition": dashboard_rel(f"{year}/_ml/sequence_group_composition.png", year) if (ml_dir / "sequence_group_composition.png").exists() else "",
        "SequenceSessionFractions": dashboard_rel(f"{year}/_ml/sequence_session_fractions.png", year) if (ml_dir / "sequence_session_fractions.png").exists() else "",
        "SequenceContrastEffects": dashboard_rel(f"{year}/_ml/sequence_contrast_effects.png", year) if (ml_dir / "sequence_contrast_effects.png").exists() else "",
        "PopulationPCA": dashboard_rel(f"{year}/_ml/population_phase_pca_trajectories.png", year) if (ml_dir / "population_phase_pca_trajectories.png").exists() else "",
        "PopulationPC123": dashboard_rel(f"{year}/_ml/population_phase_pc123_pairwise.png", year) if (ml_dir / "population_phase_pc123_pairwise.png").exists() else "",
        "PopulationPC1233D": dashboard_rel(f"{year}/_ml/population_phase_pc123_3d.png", year) if (ml_dir / "population_phase_pc123_3d.png").exists() else "",
        "PopulationGeometry": dashboard_rel(f"{year}/_ml/population_phase_geometry.png", year) if (ml_dir / "population_phase_geometry.png").exists() else "",
        "PopulationDistances": dashboard_rel(f"{year}/_ml/population_phase_condition_distances.png", year) if (ml_dir / "population_phase_condition_distances.png").exists() else "",
        "ConditionwisePCA": dashboard_rel(f"{year}/_ml/population_conditionwise_pca_trajectories.png", year) if (ml_dir / "population_conditionwise_pca_trajectories.png").exists() else "",
        "ConditionwisePC1233D": dashboard_rel(f"{year}/_ml/population_conditionwise_pc123_3d.png", year) if (ml_dir / "population_conditionwise_pc123_3d.png").exists() else "",
        "MixedSharedPCA": dashboard_rel(f"{year}/_ml/population_mixed_shared_pca_trajectories.png", year) if (ml_dir / "population_mixed_shared_pca_trajectories.png").exists() else "",
        "MixedSharedPC123": dashboard_rel(f"{year}/_ml/population_mixed_shared_pc123_pairwise.png", year) if (ml_dir / "population_mixed_shared_pc123_pairwise.png").exists() else "",
        "MixedSharedPC1233D": dashboard_rel(f"{year}/_ml/population_mixed_shared_pc123_3d.png", year) if (ml_dir / "population_mixed_shared_pc123_3d.png").exists() else "",
        "MixedSharedGeometry": dashboard_rel(f"{year}/_ml/population_mixed_shared_geometry.png", year) if (ml_dir / "population_mixed_shared_geometry.png").exists() else "",
        "MixedSharedDistances": dashboard_rel(f"{year}/_ml/population_mixed_shared_condition_distances.png", year) if (ml_dir / "population_mixed_shared_condition_distances.png").exists() else "",
        "PCAAudit": dashboard_rel(f"{year}/_ml/population_pca_audit.png", year) if (ml_dir / "population_pca_audit.png").exists() else "",
        "SessionTrajectoryMetrics": dashboard_rel(f"{year}/_ml/population_session_trajectory_metrics.png", year) if (ml_dir / "population_session_trajectory_metrics.png").exists() else "",
        "SessionLevelEffects": dashboard_rel(f"{year}/_ml/session_level_effect_sizes.png", year) if (ml_dir / "session_level_effect_sizes.png").exists() else "",
    }
    links = {
        "NeuronTrialFeatures": dashboard_rel(f"{year}/_ml/neuron_trial_features.csv", year) if features_path.exists() else "",
        "NeuronEpochSummary": dashboard_rel(f"{year}/_ml/neuron_epoch_summary.csv", year) if epoch_summary_path.exists() else "",
        "NeuronLatency": dashboard_rel(f"{year}/_ml/neuron_latency.csv", year) if latency_path.exists() else "",
        "PopulationDecoding": dashboard_rel(f"{year}/_ml/population_decoding.csv", year) if decoding_path.exists() else "",
        "NeuralSequencePhase": dashboard_rel(f"{year}/_ml/neural_sequence_unit_phase.csv", year) if sequence_path.exists() else "",
        "NeuralSequencePeaks": dashboard_rel(f"{year}/_ml/neural_sequence_peak_order.csv", year) if sequence_peaks_path.exists() else "",
        "NeuralSequenceFeatures": dashboard_rel(f"{year}/_ml/neural_sequence_features.csv", year) if sequence_features_path.exists() else "",
        "NeuralSequenceGroups": dashboard_rel(f"{year}/_ml/neural_sequence_group_summary.csv", year) if sequence_group_summary_path.exists() else "",
        "NeuralSequenceFeatureSummary": dashboard_rel(f"{year}/_ml/neural_sequence_feature_summary.csv", year) if sequence_feature_summary_path.exists() else "",
        "NeuralSequenceSessionSummary": dashboard_rel(f"{year}/_ml/neural_sequence_session_summary.csv", year) if sequence_session_summary_path.exists() else "",
        "NeuralSequenceConditionStats": dashboard_rel(f"{year}/_ml/neural_sequence_condition_statistics.csv", year) if sequence_condition_stats_path.exists() else "",
        "PopulationPCATrajectory": dashboard_rel(f"{year}/_ml/population_phase_pca_trajectory.csv", year) if population_pca_trajectory_path.exists() else "",
        "PopulationGeometry": dashboard_rel(f"{year}/_ml/population_phase_geometry.csv", year) if population_geometry_path.exists() else "",
        "PopulationDistances": dashboard_rel(f"{year}/_ml/population_phase_condition_distances.csv", year) if population_distances_path.exists() else "",
        "ConditionwisePCATrajectory": dashboard_rel(f"{year}/_ml/population_conditionwise_pca_trajectory.csv", year) if conditionwise_pca_trajectory_path.exists() else "",
        "MixedSharedPCATrajectory": dashboard_rel(f"{year}/_ml/population_mixed_shared_pca_trajectory.csv", year) if mixed_shared_pca_trajectory_path.exists() else "",
        "MixedSharedGeometry": dashboard_rel(f"{year}/_ml/population_mixed_shared_geometry.csv", year) if mixed_shared_geometry_path.exists() else "",
        "PopulationPCAAudit": dashboard_rel(f"{year}/_ml/population_pca_audit.csv", year) if population_pca_audit_path.exists() else "",
        "PopulationSessionTrajectoryMetrics": dashboard_rel(f"{year}/_ml/population_session_trajectory_metrics.csv", year) if session_trajectory_metrics_path.exists() else "",
        "SessionLevelConditionStats": dashboard_rel(f"{year}/_ml/session_level_condition_statistics.csv", year) if session_level_stats_path.exists() else "",
        "NeuralUnitQuality": dashboard_rel(f"{year}/_ml/neural_unit_quality.csv", year) if unit_quality_path.exists() else "",
    }
    summary = summary_df.fillna("").to_dict(orient="records") if len(summary_df) else []
    decoding = decoding_df.fillna("").to_dict(orient="records") if len(decoding_df) else []
    selectivity = selectivity_df.fillna("").to_dict(orient="records") if len(selectivity_df) else []
    sequence_groups = sequence_group_df.fillna("").to_dict(orient="records") if len(sequence_group_df) else []
    sequence_feature_summary = sequence_feature_summary_df.fillna("").to_dict(orient="records") if len(sequence_feature_summary_df) else []
    sequence_session_summary = sequence_session_summary_df.fillna("").to_dict(orient="records") if len(sequence_session_summary_df) else []
    sequence_condition_stats = sequence_condition_stats_df.fillna("").to_dict(orient="records") if len(sequence_condition_stats_df) else []
    session_trajectory_metrics = session_trajectory_metrics_df.fillna("").to_dict(orient="records") if len(session_trajectory_metrics_df) else []
    session_level_stats = session_level_stats_df.fillna("").to_dict(orient="records") if len(session_level_stats_df) else []
    return summary, decoding, selectivity, sequence_groups, sequence_feature_summary, sequence_session_summary, sequence_condition_stats, session_trajectory_metrics, session_level_stats, figures, links


def records_for_dashboard(year, session_df, condition_df, neurons_df):
    sessions = session_df.fillna("").to_dict(orient="records")
    conditions = condition_df.fillna("").to_dict(orient="records")
    neurons = []
    for _, row in neurons_df.fillna("").iterrows():
        raster = str(row.get("RasterPSTH", ""))
        activity = str(row.get("ActivityMetrics", ""))
        density = str(row.get("GaussianDensity", ""))
        density_csv = str(row.get("GaussianDensityCsv", ""))
        epoch = str(row.get("EpochMetrics", ""))
        tap = str(row.get("TapAlignedPSTH", ""))
        if raster.startswith(f"{year}/"):
            parts = Path(raster[len(f"{year}/"):]).parts
        else:
            parts = Path(raster).parts
        output_dir = Path(*parts[:-1]) if parts else Path("")
        umap = output_dir / "UMAP_Space.png"
        waveform = output_dir / "WaveformClusters.png"
        neurons.append({
            "Session": row.get("Session", ""),
            "Electrode": row.get("Electrode", ""),
            "Neuron": row.get("Neuron", ""),
            "TrialSelectionMode": row.get("TrialSelectionMode", ""),
            "LowNConditions": row.get("LowNConditions", ""),
            "AnyLowN": as_bool(row.get("AnyLowN", False)),
            "SelectedTrials": row.get("n_selected_trials", 0),
            "StrictCorrectTrials": row.get("n_strict_correct", 0),
            "CompleteTrials": row.get("n_complete_trials", 0),
            "MeanSpikeDensityHz": row.get("mean_spike_density_hz", 0),
            "PeakGaussianDensityHz": row.get("peak_gaussian_density_hz", 0),
            "ClusterSpikes": row.get("n_cluster_spikes", 0),
            "WaveformPtp": row.get("waveform_ptp_mean", 0),
            "WaveformPtpSd": row.get("waveform_ptp_sd", 0),
            "WaveformTrough": row.get("waveform_trough_mean", 0),
            "RasterPSTH": dashboard_rel(raster, year),
            "ActivityMetrics": dashboard_rel(activity, year),
            "GaussianDensity": dashboard_rel(density, year),
            "GaussianDensityCsv": dashboard_rel(density_csv, year),
            "EpochMetrics": dashboard_rel(epoch, year),
            "TapAlignedPSTH": dashboard_rel(tap, year),
            "UMAP": dashboard_rel(f"{year}/{umap}", year),
            "Waveforms": dashboard_rel(f"{year}/{waveform}", year),
        })
    return sessions, conditions, neurons


def behavior_records_for_dashboard(year, timing_df, serial_df, figures_df, global_summary_df, global_figures_df, ml_features_df):
    timing = timing_df.fillna("").to_dict(orient="records") if len(timing_df) else []
    serial = serial_df.fillna("").to_dict(orient="records") if len(serial_df) else []
    global_summary = global_summary_df.fillna("").to_dict(orient="records") if len(global_summary_df) else []
    ml_features = ml_features_df.fillna("").to_dict(orient="records") if len(ml_features_df) else []
    global_figures = {}
    if len(global_figures_df):
        row = global_figures_df.fillna("").iloc[0]
        global_figures = {
            "Performance": dashboard_rel(row.get("Performance", ""), year),
            "Timing": dashboard_rel(row.get("Timing", ""), year),
            "TapDensityByTask": dashboard_rel(row.get("TapDensityByTask", ""), year),
            "AsynchronyPolar": dashboard_rel(row.get("AsynchronyPolar", ""), year),
        }
    figures = []
    if len(figures_df):
        for _, row in figures_df.fillna("").iterrows():
            figures.append({
                "Session": row.get("Session", ""),
                "Performance": dashboard_rel(row.get("Performance", ""), year),
                "Timing": dashboard_rel(row.get("Timing", ""), year),
                "IntervalOrder": dashboard_rel(row.get("IntervalOrder", ""), year),
                "TapRasterStimulus": dashboard_rel(row.get("TapRasterStimulus", row.get("TapRaster", "")), year),
                "TapRasterFirstTap": dashboard_rel(row.get("TapRasterFirstTap", ""), year),
                "TapDensityByTask": dashboard_rel(row.get("TapDensityByTask", ""), year),
                "SerialCorrection": dashboard_rel(row.get("SerialCorrection", ""), year),
                "AsynchronyPolar": dashboard_rel(row.get("AsynchronyPolar", ""), year),
            })
    return timing, serial, figures, global_summary, global_figures, ml_features


def integration_records(ml_features_df, condition_neural_df):
    if ml_features_df.empty or condition_neural_df.empty:
        return [], []
    merged = ml_features_df.merge(condition_neural_df, on=["Session", "Condition"], how="inner")
    merged = merged.replace({np.nan: ""})
    integration = merged.to_dict(orient="records")

    summary_rows = []
    for condition, sub in merged.groupby("Condition", dropna=False):
        summary_rows.append({
            "Condition": condition,
            "n_sessions": int(sub["Session"].nunique()),
            "pct_correct_mean": float(pd.to_numeric(sub["pct_correct"], errors="coerce").mean()),
            "pct_neurons_ok_mean": float(pd.to_numeric(sub["pct_neurons_ok"], errors="coerce").mean()),
            "mean_abs_error_ms_complete_mean": float(pd.to_numeric(sub["mean_abs_error_ms_complete"], errors="coerce").mean()),
            "cv_produced_interval_complete_mean": float(pd.to_numeric(sub["cv_produced_interval_complete"], errors="coerce").mean()),
            "mean_peak_density_hz_mean": float(pd.to_numeric(sub["mean_peak_density_hz"], errors="coerce").mean()),
            "lag1_error_r_mean": float(pd.to_numeric(sub["lag1_error_r"], errors="coerce").mean()),
        })
    return integration, summary_rows


def write_dashboard(year, sessions, conditions, neurons, timing, serial, behavior_figures, global_summary, global_figures, ml_features, integration, integration_summary, neural_ml):
    out_dir = ANALYTICS_ROOT / year / "_dashboard"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "sessions": sessions,
        "conditions": conditions,
        "neurons": neurons,
        "timing": timing,
        "serialCorrection": serial,
        "behaviorFigures": behavior_figures,
        "globalConditionSummary": global_summary,
        "globalBehaviorFigures": global_figures,
        "mlFeatures": ml_features,
        "integration": integration,
        "integrationSummary": integration_summary,
        "neuralML": neural_ml,
    }
    payload = sanitize_json_value(payload)
    html = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dashboard neuronal {html_escape(year)}</title>
  <style>
    :root {{
      --psc550: #0072b2;
      --psc550solo: #56b4e9;
      --psc850: #8f3f97;
      --riu550: #009e73;
      --riu850: #d55e00;
      --ink: #1f2328;
      --muted: #626b73;
      --line: #d8dee4;
      --bg: #f6f8fa;
      --panel: #ffffff;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--ink); }}
    header {{ position: sticky; top: 0; z-index: 10; background: rgba(255,255,255,.95); border-bottom: 1px solid var(--line); padding: 14px 22px; backdrop-filter: blur(10px); }}
    .topline {{ display: flex; align-items: center; gap: 18px; justify-content: space-between; }}
    h1 {{ margin: 0; font-size: 20px; font-weight: 760; letter-spacing: 0; }}
    .controls {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
    select, input {{ border: 1px solid var(--line); background: white; border-radius: 6px; padding: 8px 10px; font-size: 13px; }}
    input[type="number"] {{ width: 88px; }}
    .check {{ display: inline-flex; align-items: center; gap: 5px; border: 1px solid var(--line); background: white; border-radius: 6px; padding: 7px 9px; font-size: 13px; color: var(--ink); }}
    .check input {{ padding: 0; }}
    .tabs {{ display: flex; gap: 6px; margin-top: 12px; flex-wrap: wrap; }}
    .tab {{ border: 1px solid var(--line); background: #fff; padding: 7px 11px; border-radius: 6px; cursor: pointer; font-size: 13px; }}
    .tab.active {{ background: #1f2328; color: #fff; border-color: #1f2328; }}
    main {{ padding: 18px 22px 34px; }}
    .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-bottom: 16px; }}
    .stat {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 13px; }}
    .stat b {{ display: block; font-size: 24px; margin-top: 5px; }}
    .muted {{ color: var(--muted); font-size: 12px; }}
    .legend {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 10px 0 16px; font-size: 13px; }}
    .dashboard-note {{ background: #eef6ff; border: 1px solid #b6d4fe; border-radius: 8px; padding: 9px 12px; margin: 0 0 14px; color: #24415c; font-size: 12px; line-height: 1.45; }}
    .swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 14px; }}
    .card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }}
    .card h3 {{ margin: 0; padding: 10px 12px; font-size: 14px; border-bottom: 1px solid var(--line); display: flex; justify-content: space-between; gap: 8px; }}
    .card img {{ width: 100%; display: block; background: #fff; }}
    .card .body {{ padding: 11px 12px; }}
    table {{ width: 100%; border-collapse: collapse; background: white; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: left; font-size: 13px; }}
    th {{ background: #f1f3f5; font-weight: 700; }}
    tr:last-child td {{ border-bottom: 0; }}
    .barcell {{ min-width: 160px; }}
    .bar {{ height: 10px; border-radius: 2px; background: #d0d7de; overflow: hidden; }}
    .bar span {{ display: block; height: 100%; }}
    .pill {{ border: 1px solid var(--line); border-radius: 999px; padding: 2px 7px; font-size: 12px; color: var(--muted); }}
    .meta-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }}
    .badge {{ display: inline-flex; align-items: center; border: 1px solid var(--line); border-radius: 999px; padding: 2px 7px; font-size: 12px; color: var(--muted); background: #fff; }}
    .badge.warn {{ border-color: #d29922; color: #7d4e00; background: #fff8c5; }}
    .link-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 16px; }}
    .link-row a {{ border: 1px solid var(--line); border-radius: 999px; padding: 5px 9px; background: #fff; font-size: 12px; }}
    .explain {{ background: #ffffff; border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; margin-bottom: 14px; }}
    .explain h2 {{ margin: 0 0 6px; font-size: 15px; }}
    .explain p {{ margin: 6px 0; color: var(--muted); font-size: 13px; line-height: 1.45; }}
    .explain-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; margin: 12px 0 16px; }}
    .explain-item {{ background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 11px 12px; }}
    .explain-item b {{ display: block; font-size: 13px; margin-bottom: 4px; }}
    .explain-item span {{ color: var(--muted); font-size: 12px; line-height: 1.4; }}
    .ml-nav {{ display: flex; flex-wrap: wrap; gap: 7px; margin: 0 0 14px; padding: 9px 10px; background: #fff; border: 1px solid var(--line); border-radius: 8px; position: sticky; top: 86px; z-index: 4; }}
    .ml-nav a {{ border: 1px solid var(--line); border-radius: 6px; padding: 5px 8px; color: var(--ink); background: #f6f8fa; font-size: 12px; }}
    .ml-nav a:hover {{ background: #eaeef2; }}
    .ml-section {{ scroll-margin-top: 140px; }}
    .table-wrap {{ overflow-x: auto; margin-bottom: 14px; }}
    .table-wrap table {{ min-width: 760px; }}
    .hidden {{ display: none; }}
    a {{ color: #0969da; text-decoration: none; }}
    @media (max-width: 760px) {{ .grid {{ grid-template-columns: 1fr; }} .topline {{ align-items: flex-start; flex-direction: column; }} }}
  </style>
</head>
<body>
  <header>
    <div class="topline">
      <h1>Dashboard neuronal {html_escape(year)}</h1>
      <div class="controls">
        <select id="sessionFilter"></select>
        <select id="modeFilter"></select>
        <select id="sortFilter">
          <option value="density_desc">Orden: densidad media</option>
          <option value="peak_desc">Orden: pico gaussiano</option>
          <option value="session_electrode">Orden: sesión/electrodo</option>
        </select>
        <select id="behaviorMetric">
          <option value="n_correct">Conducta: correctos</option>
          <option value="n_complete">Conducta: completos</option>
          <option value="n_first_tap">Conducta: primer tap</option>
          <option value="n_total">Conducta: total</option>
        </select>
        <input id="minHz" type="number" min="0" step="0.5" value="0" title="Densidad media mínima (Hz)">
        <label class="check"><input id="hideLowN" type="checkbox"> sin low-n</label>
        <label class="check"><input id="onlyAllCorrect" type="checkbox"> todos correctos</label>
        <label class="check"><input id="onlyAllComplete" type="checkbox"> todos completos</label>
        <input id="searchBox" placeholder="Buscar electrodo/neurona">
      </div>
    </div>
    <div class="tabs">
      <button class="tab active" data-tab="overview">Resumen</button>
      <button class="tab" data-tab="behavior">Conducta</button>
      <button class="tab" data-tab="timing">Temporalidad</button>
      <button class="tab" data-tab="integration">Integración</button>
      <button class="tab" data-tab="ml">Modelos/ML</button>
      <button class="tab" data-tab="distributions">Distribuciones</button>
      <button class="tab" data-tab="asynchrony">Asincronía</button>
      <button class="tab" data-tab="taps">Taps</button>
      <button class="tab" data-tab="rasters">Rasters</button>
      <button class="tab" data-tab="density">Densidades</button>
      <button class="tab" data-tab="umap">UMAP</button>
      <button class="tab" data-tab="waveforms">Formas de onda</button>
    </div>
  </header>
  <main>
    <div class="legend">
      <span><i class="swatch" style="background:var(--psc550)"></i>PSC 550</span>
      <span><i class="swatch" style="background:var(--psc550solo)"></i>PSC 550 solo</span>
      <span><i class="swatch" style="background:var(--psc850)"></i>PSC 850</span>
      <span><i class="swatch" style="background:var(--riu550)"></i>RIU 550</span>
      <span><i class="swatch" style="background:var(--riu850)"></i>RIU 850</span>
    </div>
    <div class="dashboard-note"><b>Cómo leer el dashboard:</b> los resúmenes globales ponderan ensayos o agregan sesiones según se indica; las tablas por sesión-condición son la unidad inferencial principal; las tarjetas de neurona muestran unidades-condición y pueden incluir marcas <b>low-n</b>. Los análisis de RIU describen repetición de intervalo y no se interpretan como asincronía PSC.</div>
    <section id="overview" class="view"></section>
    <section id="behavior" class="view hidden"></section>
    <section id="timing" class="view hidden"></section>
    <section id="integration" class="view hidden"></section>
    <section id="ml" class="view hidden"></section>
    <section id="distributions" class="view hidden"></section>
    <section id="asynchrony" class="view hidden"><div class="grid" id="asynchronyGrid"></div></section>
    <section id="taps" class="view hidden"><div class="grid" id="tapGrid"></div></section>
    <section id="rasters" class="view hidden"><div class="grid" id="rasterGrid"></div></section>
    <section id="density" class="view hidden"><div class="grid" id="densityGrid"></div></section>
    <section id="umap" class="view hidden"><div class="grid" id="umapGrid"></div></section>
    <section id="waveforms" class="view hidden"><div class="grid" id="waveformGrid"></div></section>
  </main>
  <script id="payload" type="application/json">{json.dumps(payload, ensure_ascii=False)}</script>
  <script>
    const data = JSON.parse(document.getElementById('payload').textContent);
    const colorMap = {{PSC_550:'var(--psc550)', PSC_550_solo:'var(--psc550solo)', PSC_850:'var(--psc850)', RIU_550:'var(--riu550)', RIU_850:'var(--riu850)'}};
    const sessionFilter = document.getElementById('sessionFilter');
    const modeFilter = document.getElementById('modeFilter');
    const sortFilter = document.getElementById('sortFilter');
    const behaviorMetric = document.getElementById('behaviorMetric');
    const minHz = document.getElementById('minHz');
    const hideLowN = document.getElementById('hideLowN');
    const onlyAllCorrect = document.getElementById('onlyAllCorrect');
    const onlyAllComplete = document.getElementById('onlyAllComplete');
    const searchBox = document.getElementById('searchBox');
    const sessions = ['Todas', ...data.sessions.map(s => s.Session)];
    sessionFilter.innerHTML = sessions.map(s => `<option value="${{s}}">${{s}}</option>`).join('');
    const modes = ['Todos', ...Array.from(new Set(data.neurons.map(n => n.TrialSelectionMode).filter(Boolean))).sort()];
    const modeLabels = {{correct:'correctos', complete:'completos', tap_response:'con primer tap', correct_or_complete:'correctos o completos'}};
    modeFilter.innerHTML = modes.map(s => `<option value="${{s}}">${{modeLabels[s] || s}}</option>`).join('');

    function selectedSession() {{ return sessionFilter.value; }}
    function fnum(v, digits=1) {{ const n = Number(v); return Number.isFinite(n) ? n.toFixed(digits) : ''; }}
    function pct(num, den) {{ const n = Number(num || 0), d = Number(den || 0); return d > 0 ? (100 * n / d).toFixed(1) : ''; }}
    function displayMode(mode) {{ return modeLabels[mode] || mode || ''; }}
    function metricLabel(key) {{
      return {{n_correct:'Correctos', n_complete:'Completos', n_first_tap:'Primer tap', n_total:'Total'}}[key] || key;
    }}
    function bySort(a, b) {{
      if (sortFilter.value === 'density_desc') return Number(b.MeanSpikeDensityHz || 0) - Number(a.MeanSpikeDensityHz || 0);
      if (sortFilter.value === 'peak_desc') return Number(b.PeakGaussianDensityHz || 0) - Number(a.PeakGaussianDensityHz || 0);
      return `${{a.Session}} ${{a.Electrode}} ${{a.Neuron}}`.localeCompare(`${{b.Session}} ${{b.Electrode}} ${{b.Neuron}}`, undefined, {{numeric:true}});
    }}
    function filteredNeurons() {{
      const sess = selectedSession();
      const q = searchBox.value.trim().toLowerCase();
      const mode = modeFilter.value;
      const min = Number(minHz.value || 0);
      return data.neurons.filter(n => (sess === 'Todas' || n.Session === sess) &&
        (mode === 'Todos' || n.TrialSelectionMode === mode) &&
        (!hideLowN.checked || !n.AnyLowN) &&
        (!onlyAllCorrect.checked || Number(n.SelectedTrials || 0) === Number(n.StrictCorrectTrials || 0)) &&
        (!onlyAllComplete.checked || Number(n.SelectedTrials || 0) === Number(n.CompleteTrials || 0)) &&
        Number(n.MeanSpikeDensityHz || 0) >= min &&
        (!q || `${{n.Session}} ${{n.Electrode}} ${{n.Neuron}}`.toLowerCase().includes(q)))
        .sort(bySort);
    }}
    function imgCard(n, src, title, extra='') {{
      const low = n.AnyLowN ? `<span class="badge warn">low-n</span>` : '';
      return `<article class="card"><h3><span>${{title}}</span><span class="pill">${{displayMode(n.TrialSelectionMode)}}</span></h3><img src="${{src}}" loading="lazy"><div class="body muted">${{n.Session}} | ${{n.Electrode}} | Neurona ${{n.Neuron}} ${{extra}}<div class="meta-row"><span class="badge">media ${{Number(n.MeanSpikeDensityHz || 0).toFixed(2)}} Hz</span><span class="badge">pico ${{Number(n.PeakGaussianDensityHz || 0).toFixed(2)}} Hz</span><span class="badge">espigas ${{n.ClusterSpikes || 0}}</span><span class="badge">p-p ${{Number(n.WaveformPtp || 0).toFixed(1)}} u.a.</span><span class="badge">ensayos ${{n.SelectedTrials || 0}}</span><span class="badge">correctos ${{n.StrictCorrectTrials || 0}}</span><span class="badge">completos ${{n.CompleteTrials || 0}}</span>${{low}}</div></div></article>`;
    }}
    function figCard(src, title, meta='') {{
      if (!src) return '';
      return `<article class="card"><h3><span>${{title}}</span></h3><img src="${{src}}" loading="lazy"><div class="body muted">${{meta}}</div></article>`;
    }}
    function showGlobal() {{ return selectedSession() === 'Todas'; }}
    function globalCard(key, title, meta='') {{
      return showGlobal() ? figCard(data.globalBehaviorFigures[key], title, meta) : '';
    }}
    function renderGlobalBehaviorTable() {{
      if (!showGlobal() || !data.globalConditionSummary.length) return '';
      return `<table style="margin-bottom:14px"><thead><tr><th>Condición</th><th>Sesiones</th><th>Total</th><th>Correctos globales</th><th>Completos globales</th><th>Primer tap global</th><th>|EC| compl. ms</th><th>CV intervalo</th></tr></thead><tbody>${{data.globalConditionSummary.map(r => {{
        const c = colorMap[r.Condition] || '#8c959f';
        return `<tr><td><i class="swatch" style="background:${{c}}"></i>${{r.Condition}}</td><td>${{r.n_sessions}}</td><td>${{r.n_total}}</td><td>${{fnum(r.pct_correct_pooled, 1)}}%</td><td>${{fnum(r.pct_complete_pooled, 1)}}%</td><td>${{fnum(r.pct_first_tap_pooled, 1)}}%</td><td>${{fnum(r.mean_abs_error_ms_complete_session_mean, 1)}} ± ${{fnum(r.mean_abs_error_ms_complete_session_sem, 1)}}</td><td>${{fnum(r.cv_produced_interval_complete_session_mean, 3)}} ± ${{fnum(r.cv_produced_interval_complete_session_sem, 3)}}</td></tr>`;
      }}).join('')}}</tbody></table>`;
    }}
    function integrationRows() {{
      const sess = selectedSession();
      return data.integration.filter(r => sess === 'Todas' || r.Session === sess);
    }}
    function histSvg(rows, key, title, xLabel, color='#386fa4', bins=24) {{
      const vals = rows.map(r => Number(r[key])).filter(Number.isFinite).filter(v => v >= 0);
      if (!vals.length) return '';
      const width = 520, height = 300, padL = 52, padR = 18, padT = 28, padB = 48;
      let min = Math.min(...vals), max = Math.max(...vals);
      if (min === max) {{ min = 0; max = max + 1; }}
      const edges = Array.from({{length: bins + 1}}, (_, i) => min + i * (max - min) / bins);
      const counts = Array(bins).fill(0);
      vals.forEach(v => {{
        let idx = Math.floor((v - min) / (max - min) * bins);
        if (idx >= bins) idx = bins - 1;
        if (idx >= 0) counts[idx] += 1;
      }});
      const yMax = Math.max(1, ...counts);
      const sx = i => padL + i * (width - padL - padR) / bins;
      const sy = v => height - padB - (v / yMax) * (height - padT - padB);
      const bars = counts.map((c, i) => {{
        const x = sx(i) + 1;
        const y = sy(c);
        const w = Math.max(1, (width - padL - padR) / bins - 2);
        const h = height - padB - y;
        return `<rect x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{w.toFixed(1)}}" height="${{h.toFixed(1)}}" fill="${{color}}" fill-opacity="0.72"><title>${{c}} neuronas | ${{edges[i].toFixed(2)}}-${{edges[i+1].toFixed(2)}}</title></rect>`;
      }}).join('');
      const mean = vals.reduce((a,v) => a + v, 0) / vals.length;
      const sxVal = v => padL + ((v - min) / (max - min)) * (width - padL - padR);
      return `<article class="card"><h3><span>${{title}}</span><span class="pill">n=${{vals.length}}</span></h3><div class="body"><svg viewBox="0 0 ${{width}} ${{height}}" width="100%" role="img" aria-label="${{title}}">
        <rect x="${{padL}}" y="${{padT}}" width="${{width-padL-padR}}" height="${{height-padT-padB}}" fill="#fff"/>
        <line x1="${{padL}}" x2="${{width-padR}}" y1="${{height-padB}}" y2="${{height-padB}}" stroke="#111827"/>
        <line x1="${{padL}}" x2="${{padL}}" y1="${{padT}}" y2="${{height-padB}}" stroke="#111827"/>
        ${{bars}}
        <line x1="${{sxVal(mean).toFixed(1)}}" x2="${{sxVal(mean).toFixed(1)}}" y1="${{padT}}" y2="${{height-padB}}" stroke="#111111" stroke-width="1.3" stroke-dasharray="4 3"><title>media=${{mean.toFixed(2)}}</title></line>
        <text x="${{padL}}" y="${{height-26}}" font-size="11" fill="#626b73">${{min.toFixed(1)}}</text>
        <text x="${{width-padR}}" y="${{height-26}}" font-size="11" text-anchor="end" fill="#626b73">${{max.toFixed(1)}}</text>
        <text x="${{width/2}}" y="${{height-8}}" font-size="12" text-anchor="middle" fill="#111827">${{xLabel}}</text>
        <text x="18" y="${{height/2}}" font-size="12" text-anchor="middle" fill="#111827" transform="rotate(-90 18 ${{height/2}})">Neuronas</text>
      </svg><div class="muted">media=${{mean.toFixed(2)}}; rango=${{min.toFixed(2)}}-${{max.toFixed(2)}}</div></div></article>`;
    }}
    function sessionBarSvg(rows, title) {{
      const bySession = new Map();
      rows.forEach(n => bySession.set(n.Session, (bySession.get(n.Session) || 0) + 1));
      const entries = Array.from(bySession.entries()).sort((a,b) => b[1] - a[1]);
      if (!entries.length) return '';
      const width = 720, rowH = 24, padL = 230, padR = 24, padT = 24, padB = 24;
      const height = padT + padB + entries.length * rowH;
      const max = Math.max(...entries.map(e => e[1]));
      const bars = entries.map(([session, count], i) => {{
        const y = padT + i * rowH;
        const w = (count / max) * (width - padL - padR);
        return `<g><text x="${{padL-8}}" y="${{y+15}}" font-size="11" text-anchor="end" fill="#1f2328">${{session.split('/').pop()}}</text><rect x="${{padL}}" y="${{y+4}}" width="${{w.toFixed(1)}}" height="14" fill="#4b5563" fill-opacity="0.78"><title>${{session}} | ${{count}} neuronas</title></rect><text x="${{padL+w+6}}" y="${{y+15}}" font-size="11" fill="#626b73">${{count}}</text></g>`;
      }}).join('');
      return `<article class="card"><h3><span>${{title}}</span></h3><div class="body"><svg viewBox="0 0 ${{width}} ${{height}}" width="100%" role="img" aria-label="${{title}}">${{bars}}</svg></div></article>`;
    }}
    function scatterSvg(rows, xKey, yKey, title, xLabel, yLabel) {{
      const width = 520, height = 300, padL = 56, padR = 20, padT = 28, padB = 52;
      const xs = rows.map(r => Number(r[xKey])).filter(Number.isFinite);
      const ys = rows.map(r => Number(r[yKey])).filter(Number.isFinite);
      if (!xs.length || !ys.length) return '';
      let xMin = Math.min(...xs), xMax = Math.max(...xs), yMin = Math.min(...ys), yMax = Math.max(...ys);
      if (xMin === xMax) {{ xMin -= 1; xMax += 1; }}
      if (yMin === yMax) {{ yMin -= 1; yMax += 1; }}
      const xr = xMax - xMin, yr = yMax - yMin;
      xMin -= xr * 0.08; xMax += xr * 0.08; yMin -= yr * 0.08; yMax += yr * 0.08;
      const sx = v => padL + ((v - xMin) / (xMax - xMin)) * (width - padL - padR);
      const sy = v => height - padB - ((v - yMin) / (yMax - yMin)) * (height - padT - padB);
      const pts = rows.map(r => {{
        const x = Number(r[xKey]), y = Number(r[yKey]);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return '';
        const c = colorMap[r.Condition] || '#8c959f';
        const label = `${{r.Session}} | ${{r.Condition}}`;
        return `<circle cx="${{sx(x).toFixed(1)}}" cy="${{sy(y).toFixed(1)}}" r="4.5" fill="${{c}}" fill-opacity="0.78"><title>${{label}} | ${{xLabel}}=${{x.toFixed(2)}} | ${{yLabel}}=${{y.toFixed(2)}}</title></circle>`;
      }}).join('');
      const xTicks = Array.from({{length: 5}}, (_, i) => xMin + (i * (xMax - xMin) / 4));
      const yTicks = Array.from({{length: 5}}, (_, i) => yMin + (i * (yMax - yMin) / 4));
      return `<article class="card"><h3><span>${{title}}</span></h3><div class="body"><svg viewBox="0 0 ${{width}} ${{height}}" width="100%" role="img" aria-label="${{title}}">
        <rect x="${{padL}}" y="${{padT}}" width="${{width - padL - padR}}" height="${{height - padT - padB}}" fill="#fff"/>
        ${{yTicks.map(t => `<g><line x1="${{padL}}" x2="${{width-padR}}" y1="${{sy(t).toFixed(1)}}" y2="${{sy(t).toFixed(1)}}" stroke="#e5e7eb"/><text x="${{padL-8}}" y="${{(sy(t)+4).toFixed(1)}}" font-size="11" text-anchor="end" fill="#626b73">${{t.toFixed(1)}}</text></g>`).join('')}}
        ${{xTicks.map(t => `<g><line x1="${{sx(t).toFixed(1)}}" x2="${{sx(t).toFixed(1)}}" y1="${{padT}}" y2="${{height-padB}}" stroke="#eef2f7"/><text x="${{sx(t).toFixed(1)}}" y="${{height-28}}" font-size="11" text-anchor="middle" fill="#626b73">${{t.toFixed(1)}}</text></g>`).join('')}}
        <line x1="${{padL}}" x2="${{padL}}" y1="${{padT}}" y2="${{height-padB}}" stroke="#111827"/>
        <line x1="${{padL}}" x2="${{width-padR}}" y1="${{height-padB}}" y2="${{height-padB}}" stroke="#111827"/>
        ${{pts}}
        <text x="${{width/2}}" y="${{height-8}}" font-size="12" text-anchor="middle" fill="#111827">${{xLabel}}</text>
        <text x="16" y="${{height/2}}" font-size="12" text-anchor="middle" fill="#111827" transform="rotate(-90 16 ${{height/2}})">${{yLabel}}</text>
      </svg></div></article>`;
    }}
    function renderOverview() {{
      const sess = selectedSession();
      const sessionRows = data.sessions.filter(s => sess === 'Todas' || s.Session === sess);
      const neurons = filteredNeurons();
      const figureSessions = new Set(data.behaviorFigures.map(f => f.Session));
      const conditionRowsForSession = s => data.conditions.filter(r => r.Session === s.Session);
      const statusForSession = s => {{
        const rasters = Number(s.n_rasters || 0);
        const conditionRows = conditionRowsForSession(s);
        const correct = conditionRows.reduce((a,r) => a + Number(r.n_correct || 0), 0);
        const complete = conditionRows.reduce((a,r) => a + Number(r.n_complete || 0), 0);
        const firstTap = conditionRows.reduce((a,r) => a + Number(r.n_first_tap || 0), 0);
        if (!figureSessions.has(s.Session)) return '<span class="badge warn">sin conducta</span>';
        if (rasters === 0 && correct === 0 && (complete > 0 || firstTap > 0)) return '<span class="badge warn">sin correctos</span>';
        if (rasters === 0) return '<span class="badge warn">sin rasters</span>';
        if (rasters < 5) return '<span class="badge warn">pocos rasters</span>';
        return '<span class="badge">completa</span>';
      }};
      const trials = sessionRows.reduce((a,s) => a + Number(s.n_trials || 0), 0);
      const rasters = sessionRows.reduce((a,s) => a + Number(s.n_rasters || 0), 0);
      const metrics = sessionRows.reduce((a,s) => a + Number(s.n_activity_metrics || 0), 0);
      const meanHz = neurons.length ? neurons.reduce((a,n) => a + Number(n.MeanSpikeDensityHz || 0), 0) / neurons.length : 0;
      const lowN = neurons.filter(n => n.AnyLowN).length;
      document.getElementById('overview').innerHTML = `
        <div class="summary-grid">
          <div class="stat"><span class="muted">Sesiones procesadas</span><b>${{sessionRows.length}}</b></div>
          <div class="stat"><span class="muted">Ensayos conductuales</span><b>${{trials}}</b></div>
          <div class="stat"><span class="muted">Rasters activos</span><b>${{rasters}}</b></div>
          <div class="stat"><span class="muted">Métricas activas</span><b>${{metrics}}</b></div>
          <div class="stat"><span class="muted">Neuronas filtradas</span><b>${{neurons.length}}</b></div>
          <div class="stat"><span class="muted">Densidad media filtrada</span><b>${{meanHz.toFixed(2)}} Hz</b></div>
          <div class="stat"><span class="muted">Neuronas con low-n</span><b>${{lowN}}</b></div>
        </div>
        <table><thead><tr><th>Sesión</th><th>Diseño</th><th>Estado</th><th>Ensayos</th><th>Rasters</th><th>Métricas</th><th>PSTH tap</th></tr></thead>
        <tbody>${{sessionRows.map(s => `<tr><td>${{s.Session}}</td><td><span class="badge">${{s.SessionDesign || 'sin manifest'}}</span></td><td>${{statusForSession(s)}}</td><td>${{s.n_trials}}</td><td>${{s.n_rasters}}</td><td>${{s.n_activity_metrics}}</td><td>${{s.n_tap_psth}}</td></tr>`).join('')}}</tbody></table>`;
    }}
    function renderBehavior() {{
      const sess = selectedSession();
      const rows = data.conditions.filter(r => sess === 'Todas' || r.Session === sess);
      const metric = behaviorMetric.value;
      const figs = data.behaviorFigures.filter(f => sess === 'Todas' || f.Session === sess);
      const global = renderGlobalBehaviorTable() + `<div class="grid" style="margin-bottom:14px">${{globalCard('Performance', 'Rendimiento global | todas las sesiones', 'porcentajes ponderados por ensayo; tabla global sobre medias por sesión')}}</div>`;
      document.getElementById('behavior').innerHTML = `${{global}}<table><thead><tr><th>Sesión</th><th>Condición</th><th>Total</th><th>Correctos</th><th>% corr.</th><th>Completos</th><th>% compl.</th><th>Primer tap</th><th>% tap</th><th>${{metricLabel(metric)}}</th></tr></thead><tbody>${{rows.map(r => {{
        const c = colorMap[r.Condition] || '#8c959f';
        return `<tr><td>${{r.Session}}</td><td><i class="swatch" style="background:${{c}}"></i>${{r.Condition}}</td><td>${{r.n_total}}</td><td>${{r.n_correct}}</td><td>${{pct(r.n_correct, r.n_total)}}</td><td>${{r.n_complete}}</td><td>${{pct(r.n_complete, r.n_total)}}</td><td>${{r.n_first_tap}}</td><td>${{pct(r.n_first_tap, r.n_total)}}</td><td>${{r[metric] || 0}}</td></tr>`;
      }}).join('')}}</tbody></table><div class="grid" style="margin-top:14px">${{figs.map(f => figCard(f.Performance, `Rendimiento | ${{f.Session}}`, 'tasas por condición y tamaño muestral')).join('')}}</div>`;
    }}
    function renderTiming() {{
      const sess = selectedSession();
      const rows = data.timing.filter(r => sess === 'Todas' || r.Session === sess);
      const figs = data.behaviorFigures.filter(f => sess === 'Todas' || f.Session === sess);
      const global = `<div class="grid" style="margin-bottom:14px">${{globalCard('Timing', 'Precisión temporal global | todas las sesiones', 'distribuciones de intervalos y latencias en ensayos completos')}}</div>`;
      document.getElementById('timing').innerHTML = `${{global}}<table><thead><tr><th>Sesión</th><th>Condición</th><th>n compl.</th><th>n corr.</th><th>EC compl. ms</th><th>|EC| compl. ms</th><th>SD intervalo ms</th><th>CV intervalo</th><th>Primer tap-último estímulo ms</th></tr></thead><tbody>${{rows.map(r => {{
        const c = colorMap[r.Condition] || '#8c959f';
        return `<tr><td>${{r.Session}}</td><td><i class="swatch" style="background:${{c}}"></i>${{r.Condition}}</td><td>${{r.n_complete}}</td><td>${{r.n_correct}}</td><td>${{fnum(r.mean_constant_error_ms_complete, 1)}} ± ${{fnum(r.sem_constant_error_ms_complete, 1)}}</td><td>${{fnum(r.mean_abs_error_ms_complete, 1)}} ± ${{fnum(r.sem_abs_error_ms_complete, 1)}}</td><td>${{fnum(r.sd_produced_interval_ms_complete, 1)}}</td><td>${{fnum(r.cv_produced_interval_complete, 3)}}</td><td>${{fnum(r.mean_first_tap_from_last_stim_ms, 1)}} ± ${{fnum(r.sem_first_tap_from_last_stim_ms, 1)}}</td></tr>`;
      }}).join('')}}</tbody></table><div class="grid" style="margin-top:14px">${{figs.map(f => figCard(f.Timing, `Precisión y variabilidad | ${{f.Session}}`, 'distribuciones en ensayos completos') + figCard(f.IntervalOrder, `Intervalos por orden | ${{f.Session}}`, 'media ± SEM por orden serial') + figCard(f.SerialCorrection, `Corrección serial | ${{f.Session}}`, 'error k vs error k+1')).join('')}}</div>`;
    }}
    function renderAsynchrony() {{
      const sess = selectedSession();
      const figs = data.behaviorFigures.filter(f => sess === 'Todas' || f.Session === sess);
      document.getElementById('asynchronyGrid').innerHTML = globalCard('AsynchronyPolar', 'Asincronía PSC global | todas las sesiones', 'sólo PSC; fase relativa al intervalo objetivo, R indica concentración circular') + figs.map(f => figCard(f.AsynchronyPolar, `Asincronía PSC polar | ${{f.Session}}`, 'sólo PSC; fase relativa al intervalo objetivo')).join('');
    }}
    function renderTaps() {{
      const sess = selectedSession();
      const figs = data.behaviorFigures.filter(f => sess === 'Todas' || f.Session === sess);
      document.getElementById('tapGrid').innerHTML = globalCard('TapDensityByTask', 'Densidad de taps global por tarea | todas las sesiones', 'PSC y RIU separados; alineación a primer estímulo y primer tap') + figs.map(f =>
        figCard(f.TapDensityByTask, `Densidad de taps por tarea | ${{f.Session}}`, 'PSC y RIU separados; no se colapsan tareas') +
        figCard(f.TapRasterStimulus, `Raster de taps alineado al estímulo | ${{f.Session}}`, 'tiempo cero = primer estímulo') +
        figCard(f.TapRasterFirstTap, `Raster de taps alineado al primer tap | ${{f.Session}}`, 'tiempo cero = primera respuesta del ensayo')
      ).join('');
    }}
    function renderIntegration() {{
      const rows = integrationRows();
      const globalTable = showGlobal() && data.integrationSummary.length
        ? `<table style="margin-bottom:14px"><thead><tr><th>Condición</th><th>Sesiones</th><th>% correctos</th><th>% neuronas OK</th><th>|EC| compl. ms</th><th>CV intervalo</th><th>Pico medio densidad (Hz)</th><th>Lag-1 r</th></tr></thead><tbody>${{data.integrationSummary.map(r => {{
            const c = colorMap[r.Condition] || '#8c959f';
            return `<tr><td><i class="swatch" style="background:${{c}}"></i>${{r.Condition}}</td><td>${{r.n_sessions}}</td><td>${{fnum(r.pct_correct_mean,1)}}%</td><td>${{fnum(r.pct_neurons_ok_mean,1)}}%</td><td>${{fnum(r.mean_abs_error_ms_complete_mean,1)}}</td><td>${{fnum(r.cv_produced_interval_complete_mean,3)}}</td><td>${{fnum(r.mean_peak_density_hz_mean,2)}}</td><td>${{fnum(r.lag1_error_r_mean,2)}}</td></tr>`;
          }}).join('')}}</tbody></table>`
        : '';
      const detailTable = `<table><thead><tr><th>Sesión</th><th>Condición</th><th>Neuronas</th><th>% neuronas OK</th><th>Trials/neurona</th><th>Densidad media (Hz)</th><th>Pico medio (Hz)</th><th>% correctos</th><th>|EC| compl. ms</th><th>CV intervalo</th><th>Lag-1 r</th></tr></thead><tbody>${{rows.map(r => {{
        const c = colorMap[r.Condition] || '#8c959f';
        return `<tr><td>${{r.Session}}</td><td><i class="swatch" style="background:${{c}}"></i>${{r.Condition}}</td><td>${{r.n_neurons}}</td><td>${{fnum(r.pct_neurons_ok,1)}}%</td><td>${{fnum(r.mean_selected_trials_per_neuron,1)}}</td><td>${{fnum(r.mean_spike_density_hz,2)}}</td><td>${{fnum(r.mean_peak_density_hz,2)}}</td><td>${{fnum(r.pct_correct,1)}}%</td><td>${{fnum(r.mean_abs_error_ms_complete,1)}}</td><td>${{fnum(r.cv_produced_interval_complete,3)}}</td><td>${{fnum(r.lag1_error_r,2)}}</td></tr>`;
      }}).join('')}}</tbody></table>`;
      const scatters = `<div class="grid" style="margin-top:14px">${{scatterSvg(rows, 'pct_neurons_ok', 'pct_correct', 'Calidad neuronal vs rendimiento', '% neuronas con condición OK', '% ensayos correctos')}}${{scatterSvg(rows, 'mean_peak_density_hz', 'mean_abs_error_ms_complete', 'Pico de densidad vs error absoluto', 'Pico medio de densidad (Hz)', '|EC| en ensayos completos (ms)')}}${{scatterSvg(rows, 'mean_selected_trials_per_neuron', 'cv_produced_interval_complete', 'Cobertura neuronal vs variabilidad conductual', 'Ensayos medios por neurona', 'CV del intervalo producido')}}${{scatterSvg(rows, 'lag1_error_r', 'pct_neurons_low_n', 'Corrección serial vs low-n', 'Autocorrelación/serial r', '% neuronas low-n')}}</div>`;
      document.getElementById('integration').innerHTML = `${{globalTable}}${{detailTable}}${{scatters}}`;
    }}
    function renderML() {{
      const ml = data.neuralML || {{}};
      const summary = (ml.summary || [{{}}])[0] || {{}};
      const decoding = (ml.decoding || []).slice().sort((a,b) => `${{a.DecodeTarget}} ${{a.Session}}`.localeCompare(`${{b.DecodeTarget}} ${{b.Session}}`));
      const selectivity = ml.selectivitySummary || [];
      const sequenceGroups = ml.sequenceGroupSummary || [];
      const sequenceFeatureSummary = ml.sequenceFeatureSummary || [];
      const sequenceConditionStats = ml.sequenceConditionStats || [];
      const sessionLevelStats = ml.sessionLevelStats || [];
      const links = ml.links || {{}};
      const figures = ml.figures || {{}};
      const linkHtml = `<div class="link-row">
        ${{links.NeuronTrialFeatures ? `<a href="${{links.NeuronTrialFeatures}}">neuron_trial_features.csv</a>` : ''}}
        ${{links.NeuronEpochSummary ? `<a href="${{links.NeuronEpochSummary}}">neuron_epoch_summary.csv</a>` : ''}}
        ${{links.NeuronLatency ? `<a href="${{links.NeuronLatency}}">neuron_latency.csv</a>` : ''}}
        ${{links.PopulationDecoding ? `<a href="${{links.PopulationDecoding}}">population_decoding.csv</a>` : ''}}
        ${{links.NeuralSequencePhase ? `<a href="${{links.NeuralSequencePhase}}">neural_sequence_unit_phase.csv</a>` : ''}}
        ${{links.NeuralSequencePeaks ? `<a href="${{links.NeuralSequencePeaks}}">neural_sequence_peak_order.csv</a>` : ''}}
        ${{links.NeuralSequenceFeatures ? `<a href="${{links.NeuralSequenceFeatures}}">neural_sequence_features.csv</a>` : ''}}
        ${{links.NeuralSequenceGroups ? `<a href="${{links.NeuralSequenceGroups}}">neural_sequence_group_summary.csv</a>` : ''}}
        ${{links.NeuralSequenceFeatureSummary ? `<a href="${{links.NeuralSequenceFeatureSummary}}">neural_sequence_feature_summary.csv</a>` : ''}}
        ${{links.NeuralSequenceSessionSummary ? `<a href="${{links.NeuralSequenceSessionSummary}}">neural_sequence_session_summary.csv</a>` : ''}}
        ${{links.NeuralSequenceConditionStats ? `<a href="${{links.NeuralSequenceConditionStats}}">neural_sequence_condition_statistics.csv</a>` : ''}}
        ${{links.PopulationPCATrajectory ? `<a href="${{links.PopulationPCATrajectory}}">population_phase_pca_trajectory.csv</a>` : ''}}
        ${{links.PopulationGeometry ? `<a href="${{links.PopulationGeometry}}">population_phase_geometry.csv</a>` : ''}}
        ${{links.PopulationDistances ? `<a href="${{links.PopulationDistances}}">population_phase_condition_distances.csv</a>` : ''}}
        ${{links.ConditionwisePCATrajectory ? `<a href="${{links.ConditionwisePCATrajectory}}">population_conditionwise_pca_trajectory.csv</a>` : ''}}
        ${{links.MixedSharedPCATrajectory ? `<a href="${{links.MixedSharedPCATrajectory}}">population_mixed_shared_pca_trajectory.csv</a>` : ''}}
        ${{links.MixedSharedGeometry ? `<a href="${{links.MixedSharedGeometry}}">population_mixed_shared_geometry.csv</a>` : ''}}
        ${{links.PopulationPCAAudit ? `<a href="${{links.PopulationPCAAudit}}">population_pca_audit.csv</a>` : ''}}
        ${{links.PopulationSessionTrajectoryMetrics ? `<a href="${{links.PopulationSessionTrajectoryMetrics}}">population_session_trajectory_metrics.csv</a>` : ''}}
        ${{links.SessionLevelConditionStats ? `<a href="${{links.SessionLevelConditionStats}}">session_level_condition_statistics.csv</a>` : ''}}
        ${{links.NeuralUnitQuality ? `<a href="${{links.NeuralUnitQuality}}">neural_unit_quality.csv</a>` : ''}}
      </div>`;
      const introHtml = `<div class="ml-nav"><a href="#ml-audit">1. Auditoría</a><a href="#ml-session">2. Sesión</a><a href="#ml-trajectories">3. Trayectorias principales</a><a href="#ml-controls">4. Controles</a><a href="#ml-phenotypes">5. Fenotipos</a><a href="#ml-rates">6. Tasas y modelos</a></div><div class="explain">
        <h2>Qué se está modelando aquí</h2>
        <p>Esta página resume tres niveles de análisis: tasas por épocas discretas, selectividad/reliability por neurona y modelos poblacionales con validación cruzada. Las tablas enlazadas son las entradas limpias para GLM, mixed-effects, decodificación y modelos de secuencias.</p>
        <p>La nueva capa de secuencias normaliza cada intervalo entre dos taps consecutivos a fase 0-1. Así podemos comparar 550 y 850 ms preguntando si la población conserva el orden relativo de activación, si la secuencia se reinicia en cada tap y si cambia por tarea o condición.</p>
      </div>
      <div class="explain-grid">
        <div class="explain-item"><b>Tasas por época</b><span>Promedia la actividad de cada unidad en ventanas funcionales: basal, estímulo-primer tap, respuesta inmediata al tap, secuencia motora y post-tap. Sirve para separar preparación, ejecución y actividad residual.</span></div>
        <div class="explain-item"><b>Selectividad</b><span>Índice normalizado entre pares de condiciones. Valores positivos indican mayor tasa en la primera condición del contraste; valores cercanos a cero sugieren actividad compartida o no selectiva.</span></div>
        <div class="explain-item"><b>Fano y confiabilidad</b><span>Fano mide variabilidad de conteos entre ensayos. El índice de confiabilidad resume estabilidad de tasa respecto a su variabilidad trial-to-trial; no reemplaza análisis de estabilidad longitudinal.</span></div>
        <div class="explain-item"><b>Decodificación</b><span>Regresión logística balanceada por sesión. La señal relevante es el balanced accuracy por encima del azar, idealmente validado luego con permutaciones y splits por día/condición.</span></div>
        <div class="explain-item"><b>Secuencias normalizadas</b><span>Actividad z-score por neurona, reescalada a fase dentro de cada intervalo tap-a-tap y ordenada por el pico de activación. Busca moving bumps y reinicio de la secuencia en cada tap.</span></div>
        <div class="explain-item"><b>Tap/reset vs secuencia</b><span>Las unidades con pico cerca del límite del intervalo se separan como tap/reset; las que tienen pico dentro del intervalo se tratan como secuencia. Baja modulación queda aparte para no forzar estructura.</span></div>
        <div class="explain-item"><b>Curación biológica</b><span>Filtro conservador para áreas premotoras mediales: excluye unidades casi silenciosas, tasas extremas, Fano extremo, pocos spikes/ensayos y formas de onda atípicas. Las razones quedan auditables por unidad.</span></div>
        <div class="explain-item"><b>Fenotipos temporales</b><span>La tabla compacta por unidad-condición resume fase de pico, rango dinámico, grupo temporal, calidad, tasa, Fano y confiabilidad. Es la entrada natural para clasificación, GLM y decodificación por subpoblación.</span></div>
        <div class="explain-item"><b>Contrastes estadísticos</b><span>Los contrastes comparan proporciones de secuencia/tap-reset con Fisher exacto y diferencias de fase/modulación con tests no paramétricos. La unidad primaria aquí es unidad-condición; la tabla por sesión permite análisis jerárquicos posteriores.</span></div>
        <div class="explain-item"><b>Trayectorias poblacionales</b><span>Se construyen estados de pseudopoblación por condición y fase tap-a-tap. El PCA por condición evalúa si existe dinámica circular; el PCA compartido usa sólo unidades presentes en PSC/RIU 550/850 para comparar geometría en un subespacio común.</span></div>
        <div class="explain-item"><b>Radio y velocidad</b><span>El radio PC1-PC2 aproxima amplitud de la trayectoria y la velocidad PC1-PC3 aproxima tasa de cambio del estado neural. Esto conecta directamente con hipótesis de tempo codificado por amplitud, escalamiento temporal y reinicio cerca del tap.</span></div>
        <div class="explain-item"><b>Estadística por sesión</b><span>Los contrastes nuevos usan una fila por sesión-condición para evitar pseudorreplicación. Si una sesión contiene ambas condiciones se usa Wilcoxon pareado; si no, Mann-Whitney entre sesiones y tamaño de efecto.</span></div>
      </div>`;
      const statsHtml = `<div class="summary-grid">
        <div class="stat"><span class="muted">Filas neurona-ensayo-época</span><b>${{summary.n_feature_rows || 0}}</b></div>
        <div class="stat"><span class="muted">Sesiones con features</span><b>${{summary.n_sessions || 0}}</b></div>
        <div class="stat"><span class="muted">Unidades</span><b>${{summary.n_units || 0}}</b></div>
        <div class="stat"><span class="muted">Ensayos únicos</span><b>${{summary.n_trials || 0}}</b></div>
        <div class="stat"><span class="muted">Latencias condición-neurona</span><b>${{summary.n_latency_rows || 0}}</b></div>
        <div class="stat"><span class="muted">Modelos CV</span><b>${{summary.n_decoding_rows || 0}}</b></div>
        <div class="stat"><span class="muted">Bins de secuencia normalizada</span><b>${{summary.n_sequence_phase_rows || 0}}</b></div>
        <div class="stat"><span class="muted">Unidades plausibles</span><b>${{summary.n_plausible_units || 0}} / ${{summary.n_quality_units || 0}}</b></div>
      </div>`;
      const section = (id, title, note, body) => `<div id="${{id}}" class="ml-section"><div class="explain" style="margin-top:18px"><h2>${{title}}</h2><p>${{note}}</p></div><div class="grid">${{body}}</div></div>`;
      const figureHtml = `
        ${{section('ml-audit', '1. Auditoría y señal de entrada', 'Control de calidad del PCA: señal suavizada, orientación matriz tiempo/fase x unidades, número de puntos, unidades y ensayos. Esta sección responde directamente sobre qué se calculó cada trayectoria.',
          figCard(figures.PCAAudit, 'Auditoría de matrices PCA', 'señal = z_rate suavizado gaussiano; filas = estados condición/fase; columnas = unidades')
        )}}
        ${{section('ml-session', '2. Estadística a nivel sesión', 'Primero se resumen proporciones de fenotipos y geometría PCA por sesión-condición. Esta capa es la base inferencial más conservadora antes de interpretar miles de unidades-condición como evidencia independiente.',
          figCard(figures.SessionTrajectoryMetrics, 'Métricas de trayectoria por sesión', 'cada punto = sesión-condición; PCA calculado dentro de sesión; mediana e IQR por condición') +
          figCard(figures.SessionLevelEffects, 'Tamaños de efecto por contraste', 'contrastes PSC/RIU, 550/850 y predictibilidad PSC_550_solo vs PSC_550; prueba pareada cuando es posible')
        )}}
        ${{section('ml-trajectories', '3. Trayectorias principales tipo paper', 'Estas son las figuras que conviene mirar primero para replicar la lógica de trayectorias poblacionales: PCA compartido de condiciones mixtas, tres proyecciones de PC1-PC3, geometría y distancias.',
          figCard(figures.MixedSharedPC1233D, 'Trayectoria 3D PC1-PC2-PC3 | compartido', 'figura principal: subespacio común con los tres PCs dominantes; inicio=círculo, fin=cuadrado') +
          figCard(figures.MixedSharedPCA, 'PCA compartido | condiciones mixtas', 'subespacio común usando unidades presentes en PSC/RIU 550/850; comparación rigurosa entre tareas e intervalos') +
          figCard(figures.MixedSharedPC123, 'Tres proyecciones PC1-PC3 | compartido', 'PC1-PC2, PC1-PC3 y PC2-PC3; cada trazo sigue la fase temporal tap-a-tap') +
          figCard(figures.MixedSharedGeometry, 'Geometría compartida | radio y velocidad', 'radio PC1-PC2 y velocidad local PC1-PC3 en unidades compartidas') +
          figCard(figures.MixedSharedDistances, 'Distancia entre trayectorias compartidas', 'separación promedio entre condiciones en PC1-PC3 sobre fases homologables')
        )}}
        ${{section('ml-controls', '4. Condiciones no compartidas y control exploratorio', 'El PCA por condición conserva estructura interna cuando no todas las unidades aparecen en todos los diseños, especialmente PSC_550_solo. El PCA global queda como control exploratorio.',
          figCard(figures.ConditionwisePC1233D, 'Trayectorias 3D PC1-PC2-PC3 | por condición', 'cada panel usa PCs propios; útil para inspeccionar PSC_550_solo sin forzar subespacio compartido') +
          figCard(figures.ConditionwisePCA, 'PCA por condición | bucles poblacionales', 'subespacio propio por condición; útil para PSC_550_solo y condiciones no compartidas') +
          figCard(figures.PopulationPC1233D, 'Trayectoria 3D PC1-PC2-PC3 | global', 'control exploratorio de pseudopoblación completa') +
          figCard(figures.PopulationPCA, 'PCA global de pseudopoblación', 'exploratorio; incluye diseños no compartidos y puede separar bloques de unidades') +
          figCard(figures.PopulationPC123, 'Tres proyecciones PC1-PC3 | global', 'control exploratorio de la pseudopoblación completa') +
          figCard(figures.PopulationGeometry, 'Geometría global exploratoria', 'radio y velocidad sobre pseudopoblación completa; interpretar junto al PCA compartido')
        )}}
        ${{section('ml-phenotypes', '5. Secuencias y fenotipos temporales', 'Clasificación complementaria de unidades según fase de pico, modulación y plausibilidad biológica. Esto separa secuencia continua de actividad tap/reset.',
          figCard(figures.NeuralSequences, 'Secuencias neuronales normalizadas', 'cada intervalo tap-a-tap se reescala a fase 0-1; neuronas ordenadas por pico de actividad') +
          figCard(figures.NeuralSequenceGroups, 'Subpoblaciones de secuencia y tap/reset', 'separación inicial por fase de pico y rango dinámico; no elimina neuronas, las clasifica') +
          figCard(figures.NeuralSequenceQuality, 'Secuencias curadas por plausibilidad biológica', 'incluye todas las unidades que pasan filtros de tasa, Fano, cobertura y forma de onda; sin límite visual de 420') +
          figCard(figures.PeakPhase, 'Fenotipos temporales | fase de pico', 'distribución de picos dentro del intervalo normalizado; zonas sombreadas indican tap/reset') +
          figCard(figures.PeakModulation, 'Fenotipos temporales | fase vs modulación', 'cada punto es una unidad-condición plausible; y = rango dinámico z') +
          figCard(figures.Recruitment, 'Reclutamiento acumulado de secuencias', 'porcentaje acumulado de unidades tipo secuencia que alcanzan su pico a lo largo de la fase') +
          figCard(figures.SequenceComposition, 'Composición de fenotipos temporales', 'porcentaje de secuencia, tap/reset, baja modulación y unidades excluidas por calidad') +
          figCard(figures.SequenceSessionFractions, 'Fenotipos por sesión', 'cada punto resume una sesión-condición; mediana e IQR para proporciones de secuencia y tap/reset') +
          figCard(figures.SequenceContrastEffects, 'Contrastes de fenotipos temporales', 'diferencia de proporciones A-B; p de Fisher exacto por contraste')
        )}}
        ${{section('ml-rates', '6. Tasas, selectividad y decodificación', 'Resumen más clásico por época y modelos de decodificación. Útil para conectar las trayectorias con tasas medias, selectividad y confiabilidad.',
          figCard(figures.EpochRates, 'Tasas por época | población', 'basal, estímulo-primer tap, tap 0-500 ms, secuencia y post-tap') +
          figCard(figures.Selectivity, 'Selectividad por época', 'índices normalizados; PSC_550_solo vs PSC_550 sólo aparece si existe comparación intra-unidad') +
          figCard(figures.ReliabilityFano, 'Confiabilidad y Fano factor', 'variabilidad de conteos y estabilidad de tasa por condición/época') +
          figCard(figures.Decoding, 'Decodificación poblacional', 'regresión logística balanceada, validación cruzada estratificada por sesión')
        )}}
      `;
      const decodingTable = decoding.length
        ? `<table style="margin-top:14px"><thead><tr><th>Sesión</th><th>Objetivo</th><th>Trials</th><th>Features</th><th>Clases</th><th>Azar</th><th>Accuracy</th><th>Balanced acc.</th></tr></thead><tbody>${{decoding.map(r => `<tr><td>${{r.Session}}</td><td>${{r.DecodeTarget}}</td><td>${{r.n_trials}}</td><td>${{r.n_features}}</td><td>${{r.n_classes}}</td><td>${{fnum(r.chance,2)}}</td><td>${{fnum(r.accuracy_mean,2)}} ± ${{fnum(r.accuracy_sd,2)}}</td><td>${{fnum(r.balanced_accuracy_mean,2)}} ± ${{fnum(r.balanced_accuracy_sd,2)}}</td></tr>`).join('')}}</tbody></table>`
        : '<div class="muted">Aún no hay resultados de decodificación.</div>';
      const selTable = selectivity.length
        ? `<table style="margin-top:14px"><thead><tr><th>Época</th><th>PSC/RIU | abs media</th><th>% p&lt;.05 PSC/RIU</th><th>550/850 | abs media</th><th>% p&lt;.05 550/850</th><th>PSC550 solo/PSC550 | n</th></tr></thead><tbody>${{selectivity.map(r => `<tr><td>${{r.Epoch}}</td><td>${{fnum(r.selectivity_psc_riu_mean_abs,3)}} (n=${{r.selectivity_psc_riu_n || 0}})</td><td>${{fnum(100 * Number(r.selectivity_psc_riu_p_lt_0_05 || 0),1)}}%</td><td>${{fnum(r.selectivity_550_850_mean_abs,3)}} (n=${{r.selectivity_550_850_n || 0}})</td><td>${{fnum(100 * Number(r.selectivity_550_850_p_lt_0_05 || 0),1)}}%</td><td>${{r.selectivity_psc550solo_psc550_n || 0}}</td></tr>`).join('')}}</tbody></table>`
        : '';
      const sequenceGroupTable = sequenceGroups.length
        ? `<table style="margin-top:14px"><thead><tr><th>Condición</th><th>Grupo</th><th>Unidades-condición</th><th>Unidades</th><th>Fase pico mediana</th><th>Rango dinámico z</th><th>Trials mediana</th></tr></thead><tbody>${{sequenceGroups.map(r => `<tr><td>${{r.Condition}}</td><td>${{r.SequenceGroup}}</td><td>${{r.n_unit_condition}}</td><td>${{r.n_units}}</td><td>${{fnum(r.median_peak_phase,3)}}</td><td>${{fnum(r.median_dynamic_range_z,2)}}</td><td>${{fnum(r.median_trials,1)}}</td></tr>`).join('')}}</tbody></table>`
        : '';
      const sequenceFeatureTable = sequenceFeatureSummary.length
        ? `<table style="margin-top:14px"><thead><tr><th>Condición</th><th>Grupo</th><th>Calidad</th><th>n</th><th>Fase pico</th><th>IQR fase</th><th>Rango z</th><th>Pico z</th><th>Tasa mediana</th><th>Fano mediano</th><th>Confiabilidad</th></tr></thead><tbody>${{sequenceFeatureSummary.map(r => `<tr><td>${{r.Condition}}</td><td>${{r.SequenceGroup}}</td><td>${{String(r.BiologicallyPlausible) === 'true' || r.BiologicallyPlausible === true ? 'plausible' : 'excluida'}}</td><td>${{r.n_unit_condition}}</td><td>${{fnum(r.median_peak_phase,3)}}</td><td>${{fnum(r.iqr_peak_phase,3)}}</td><td>${{fnum(r.median_dynamic_range_z,2)}}</td><td>${{fnum(r.median_peak_z,2)}}</td><td>${{fnum(r.median_rate_hz,2)}}</td><td>${{fnum(r.median_fano,2)}}</td><td>${{fnum(r.median_reliability,2)}}</td></tr>`).join('')}}</tbody></table>`
        : '';
      const sequenceStatsTable = sequenceConditionStats.length
        ? `<table style="margin-top:14px"><thead><tr><th>Contraste</th><th>A</th><th>B</th><th>n A/B</th><th>Δ secuencia</th><th>p sec.</th><th>Δ tap/reset</th><th>p tap</th><th>Fase sec. A/B</th><th>p fase</th><th>Sesiones A/B</th></tr></thead><tbody>${{sequenceConditionStats.map(r => `<tr><td>${{r.Contrast}}</td><td>${{r.ConditionA}}</td><td>${{r.ConditionB}}</td><td>${{r.n_A}} / ${{r.n_B}}</td><td>${{fnum(100 * Number(r.delta_sequence_fraction_A_minus_B || 0),1)}} pp</td><td>${{fnum(r.sequence_fisher_p,3)}}</td><td>${{fnum(100 * Number(r.delta_tap_reset_fraction_A_minus_B || 0),1)}} pp</td><td>${{fnum(r.tap_reset_fisher_p,3)}}</td><td>${{fnum(r.sequence_peak_phase_median_A,3)}} / ${{fnum(r.sequence_peak_phase_median_B,3)}}</td><td>${{fnum(r.sequence_peak_phase_ks_p,3)}}</td><td>${{r.session_n_A}} / ${{r.session_n_B}}</td></tr>`).join('')}}</tbody></table>`
        : '';
      const sessionStatsFocus = sessionLevelStats
        .filter(r => ['fraction_sequence','fraction_tap_reset','mean_radius_pc12','mean_speed_pc123_per_bin','loop_closure_pc123','cumulative_pc3'].includes(r.Metric))
        .sort((a,b) => `${{a.MetricFamily}} ${{a.Metric}} ${{a.Contrast}}`.localeCompare(`${{b.MetricFamily}} ${{b.Metric}} ${{b.Contrast}}`));
      const sessionStatsTable = sessionStatsFocus.length
        ? `<table style="margin-top:14px"><thead><tr><th>Familia</th><th>Métrica</th><th>Contraste</th><th>Prueba</th><th>n A/B</th><th>n pareado</th><th>Mediana A/B</th><th>Δ A-B</th><th>Efecto</th><th>p</th></tr></thead><tbody>${{sessionStatsFocus.map(r => `<tr><td>${{r.MetricFamily}}</td><td>${{r.MetricLabel}}</td><td>${{r.Contrast}}</td><td>${{r.Test}}</td><td>${{r.n_A}} / ${{r.n_B}}</td><td>${{r.paired_n || 0}}</td><td>${{fnum(r.median_A,3)}} / ${{fnum(r.median_B,3)}}</td><td>${{fnum(r.delta_median_A_minus_B,3)}}</td><td>${{fnum(r.effect_size,3)}}</td><td>${{fnum(r.p_value,4)}}</td></tr>`).join('')}}</tbody></table>`
        : '';
      document.getElementById('ml').innerHTML = `${{introHtml}}${{statsHtml}}${{linkHtml}}${{figureHtml}}${{sessionStatsTable}}${{decodingTable}}${{sequenceStatsTable}}${{sequenceFeatureTable}}${{sequenceGroupTable}}${{selTable}}`;
    }}
    function renderDistributions() {{
      const neurons = filteredNeurons();
      const sessions = selectedSession() === 'Todas'
        ? data.sessions
        : data.sessions.filter(s => s.Session === selectedSession());
      const designRows = sessions.map(s => {{
        const n = data.neurons.filter(neu => neu.Session === s.Session).length;
        const conditionRows = data.conditions.filter(r => r.Session === s.Session);
        const correct = conditionRows.reduce((a,r) => a + Number(r.n_correct || 0), 0);
        return `<tr><td>${{s.Session}}</td><td>${{s.SessionDesign || ''}}</td><td>${{s.ManifestPSC550Solo || 0}}</td><td>${{s.ManifestPSC550 || 0}}</td><td>${{s.ManifestPSC850 || 0}}</td><td>${{s.ManifestRIU550 || 0}}</td><td>${{s.ManifestRIU850 || 0}}</td><td>${{correct}}</td><td>${{n}}</td></tr>`;
      }}).join('');
      const designTable = `<table style="margin-bottom:14px"><thead><tr><th>Sesión</th><th>Diseño</th><th>PSC 550 solo</th><th>PSC 550</th><th>PSC 850</th><th>RIU 550</th><th>RIU 850</th><th>Correctos</th><th>Neuronas</th></tr></thead><tbody>${{designRows}}</tbody></table>`;
      document.getElementById('distributions').innerHTML = `${{designTable}}<div class="grid">
        ${{histSvg(neurons, 'MeanSpikeDensityHz', 'Distribución de densidad media', 'Densidad media de espigas (Hz)', '#0072b2')}}
        ${{histSvg(neurons, 'PeakGaussianDensityHz', 'Distribución de picos de densidad', 'Pico de densidad gaussiana (Hz)', '#8f3f97')}}
        ${{histSvg(neurons, 'SelectedTrials', 'Cobertura por neurona', 'Ensayos seleccionados por neurona', '#009e73', 18)}}
        ${{histSvg(neurons, 'ClusterSpikes', 'Tamaño de clusters', 'Espigas por cluster neuronal', '#4b5563', 22)}}
        ${{histSvg(neurons, 'WaveformPtp', 'Amplitud pico-a-pico', 'Amplitud p-p media (u.a.)', '#d55e00', 22)}}
        ${{sessionBarSvg(neurons, 'Neuronas activas por sesión')}}
      </div>`;
    }}
    function renderCards() {{
      const neurons = filteredNeurons();
      document.getElementById('rasterGrid').innerHTML = neurons.map(n => imgCard(n, n.RasterPSTH, `Raster | ${{n.Electrode}} N${{n.Neuron}}`, n.LowNConditions ? `| low n: ${{n.LowNConditions}}` : '')).join('');
      document.getElementById('densityGrid').innerHTML = neurons.map(n => imgCard(n, n.GaussianDensity || n.ActivityMetrics, `Densidad gaussiana | ${{n.Electrode}} N${{n.Neuron}}`, '| sigma=30 ms')).join('');
      const seenUmap = new Set();
      document.getElementById('umapGrid').innerHTML = neurons.filter(n => {{ const k = n.UMAP; if (seenUmap.has(k)) return false; seenUmap.add(k); return true; }}).map(n => imgCard(n, n.UMAP, `UMAP | ${{n.Electrode}}`)).join('');
      const seenWf = new Set();
      document.getElementById('waveformGrid').innerHTML = neurons.filter(n => {{ const k = n.Waveforms; if (seenWf.has(k)) return false; seenWf.add(k); return true; }}).map(n => imgCard(n, n.Waveforms, `Forma de onda | ${{n.Electrode}}`)).join('');
    }}
    function renderAll() {{ renderOverview(); renderBehavior(); renderTiming(); renderIntegration(); renderML(); renderDistributions(); renderAsynchrony(); renderTaps(); renderCards(); }}
    document.querySelectorAll('.tab').forEach(btn => btn.addEventListener('click', () => {{
      document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.view').forEach(v => v.classList.add('hidden'));
      btn.classList.add('active');
      document.getElementById(btn.dataset.tab).classList.remove('hidden');
    }}));
    sessionFilter.addEventListener('change', renderAll);
    modeFilter.addEventListener('change', renderAll);
    sortFilter.addEventListener('change', renderAll);
    behaviorMetric.addEventListener('change', renderAll);
    minHz.addEventListener('input', renderAll);
    hideLowN.addEventListener('change', renderAll);
    onlyAllCorrect.addEventListener('change', renderAll);
    onlyAllComplete.addEventListener('change', renderAll);
    searchBox.addEventListener('input', renderAll);
    renderAll();
  </script>
</body>
</html>
"""
    out_path = out_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main():
    year = os.environ.get("PIPELINE_SUMMARY_YEAR", "2026").strip()
    year_root = RESULTS_ROOT / year
    session_df, condition_df, neurons_df, condition_neural_df = load_tables(year)
    timing_df, serial_df, figures_df, global_summary_df, global_figures_df, ml_features_df = load_behavior_tables(year)
    (
        ml_summary,
        ml_decoding,
        ml_selectivity,
        ml_sequence_groups,
        ml_sequence_feature_summary,
        ml_sequence_session_summary,
        ml_sequence_condition_stats,
        ml_session_trajectory_metrics,
        ml_session_level_stats,
        ml_figures,
        ml_links,
    ) = load_neural_ml_tables(year)
    build_waveform_plots(neurons_df, year_root)
    sessions, conditions, neurons = records_for_dashboard(year, session_df, condition_df, neurons_df)
    timing, serial, behavior_figures, global_summary, global_figures, ml_features = behavior_records_for_dashboard(
        year, timing_df, serial_df, figures_df, global_summary_df, global_figures_df, ml_features_df
    )
    integration, integration_summary = integration_records(ml_features_df, condition_neural_df)
    neural_ml = {
        "summary": ml_summary,
        "decoding": ml_decoding,
        "selectivitySummary": ml_selectivity,
        "sequenceGroupSummary": ml_sequence_groups,
        "sequenceFeatureSummary": ml_sequence_feature_summary,
        "sequenceSessionSummary": ml_sequence_session_summary,
        "sequenceConditionStats": ml_sequence_condition_stats,
        "sessionTrajectoryMetrics": ml_session_trajectory_metrics,
        "sessionLevelStats": ml_session_level_stats,
        "figures": ml_figures,
        "links": ml_links,
    }
    out_path = write_dashboard(
        year, sessions, conditions, neurons, timing, serial, behavior_figures,
        global_summary, global_figures, ml_features, integration, integration_summary, neural_ml
    )
    print(f"Wrote dashboard to {out_path}")
    print(f"Sessions: {len(sessions)} | Neurons: {len(neurons)} | Behavior figures: {len(behavior_figures)} | Integrations: {len(integration)}")


if __name__ == "__main__":
    main()
