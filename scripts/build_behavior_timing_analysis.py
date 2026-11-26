#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build behavior and tapping timing analyses for processed sessions.

The outputs are intended to complement neural rasters with system-neuroscience
style behavioral controls: trial outcome rates, timing accuracy, temporal
variability, tap rasters, and serial error correction.
"""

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
PROCESSED_ROOT = RESULTS_ROOT
DATA_ROOT = ANALYTICS_ROOT

CONDITION_ORDER = ["PSC_550", "PSC_550_solo", "PSC_850", "RIU_550", "RIU_850"]
CONDITION_COLORS = {
    "PSC_550": "#0072b2",
    "PSC_550_solo": "#56b4e9",
    "PSC_850": "#8f3f97",
    "RIU_550": "#009e73",
    "RIU_850": "#d55e00",
}
TASK_ORDER = ["PSC", "RIU"]


def processed_sessions(root):
    for psy_path in sorted(root.glob("*/psychometrics.csv")):
        yield psy_path.parent


def rel(path):
    path = Path(path)
    try:
        return str(path.relative_to(RESULTS_ROOT))
    except ValueError:
        return str(path.relative_to(ANALYTICS_ROOT))


def safe_name(value):
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))


def load_manifest_designs(year):
    manifest_path = DATA_ROOT / year / "_audit" / f"manifest_categorias_{year}.csv"
    if not manifest_path.exists():
        return {}
    df = pd.read_csv(manifest_path)
    designs = {}
    for _, row in df.iterrows():
        batch = str(row.get("batch_name", "")).strip()
        if not batch:
            continue
        psc_solo = pd.to_numeric(row.get("PSC_550_solo", 0), errors="coerce")
        designs[batch] = "PSC_550_solo" if pd.notna(psc_solo) and int(psc_solo) > 0 else ""
    return designs


def normalize_condition_for_design(condition, design):
    if design == "PSC_550_solo" and str(condition) == "PSC_550":
        return "PSC_550_solo"
    return condition


def parse_float_list(value):
    if value is None or pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    out = []
    for item in text.split(";"):
        try:
            val = float(item)
        except ValueError:
            continue
        if np.isfinite(val):
            out.append(val)
    return out


def sem(values):
    arr = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size <= 1:
        return np.nan
    return float(np.nanstd(arr, ddof=1) / np.sqrt(arr.size))


def ordered_conditions(values):
    present = [cond for cond in CONDITION_ORDER if cond in set(values)]
    extras = sorted([cond for cond in set(values) if cond not in CONDITION_ORDER])
    return present + extras


def infer_task(row, condition):
    task = row.get("Task", row.get("task", ""))
    if isinstance(task, str) and task.strip():
        return task.strip().upper()
    text = str(condition).upper()
    if text.startswith("PSC"):
        return "PSC"
    if text.startswith("RIU"):
        return "RIU"
    return ""


def build_long_tables(session_dir, manifest_designs=None):
    manifest_designs = manifest_designs or {}
    psy = pd.read_csv(session_dir / "psychometrics.csv")
    session = rel(session_dir)
    design = manifest_designs.get(session_dir.name, "")
    trial_rows = []
    interval_rows = []
    tap_rows = []
    asynchrony_rows = []

    for _, row in psy.iterrows():
        condition = normalize_condition_for_design(row.get("Condition", ""), design)
        task = infer_task(row, condition)
        trial = int(row.get("Trial", len(trial_rows) + 1))
        target_s = pd.to_numeric(row.get("TargetInterval", np.nan), errors="coerce")
        nominal_ms = pd.to_numeric(row.get("NominalTargetMs", np.nan), errors="coerce")
        if not np.isfinite(target_s) and np.isfinite(nominal_ms):
            target_s = nominal_ms / 1000.0

        produced = parse_float_list(row.get("ProducedIntervals", ""))
        asynchrony = parse_float_list(row.get("Asynchrony", ""))
        constant_error = parse_float_list(row.get("ConstantError", ""))
        correct = int(pd.to_numeric(row.get("correct", 0), errors="coerce") == 1)
        complete = int(pd.to_numeric(row.get("complete", 0), errors="coerce") == 1)
        tap_count = int(pd.to_numeric(row.get("TapCount", 0), errors="coerce") or 0)
        stim_count = int(pd.to_numeric(row.get("StimulusCount", 0), errors="coerce") or 0)
        first_stim = pd.to_numeric(row.get("First Stimulus", np.nan), errors="coerce")
        last_stim = pd.to_numeric(row.get("Last Stimulus", np.nan), errors="coerce")
        first_tap = pd.to_numeric(row.get("First Tap", np.nan), errors="coerce")
        last_tap = pd.to_numeric(row.get("Last Tap", np.nan), errors="coerce")

        produced_arr = np.asarray(produced, dtype=float)
        ce_arr = np.asarray(constant_error, dtype=float)
        if ce_arr.size == 0 and produced_arr.size > 0 and np.isfinite(target_s):
            ce_arr = produced_arr - float(target_s)

        trial_rows.append({
            "Session": session,
            "Trial": trial,
            "Task": task,
            "Condition": condition,
            "TargetIntervalMs": float(target_s * 1000.0) if np.isfinite(target_s) else np.nan,
            "NominalTargetMs": float(nominal_ms) if np.isfinite(nominal_ms) else np.nan,
            "Correct": correct,
            "Complete": complete,
            "TapCount": tap_count,
            "StimulusCount": stim_count,
            "HasFirstTap": int(np.isfinite(first_tap)),
            "FirstTapLatencyFromFirstStimMs": float((first_tap - first_stim) * 1000.0) if np.isfinite(first_tap) and np.isfinite(first_stim) else np.nan,
            "FirstTapLatencyFromLastStimMs": float((first_tap - last_stim) * 1000.0) if np.isfinite(first_tap) and np.isfinite(last_stim) else np.nan,
            "LastTapLatencyFromLastStimMs": float((last_tap - last_stim) * 1000.0) if np.isfinite(last_tap) and np.isfinite(last_stim) else np.nan,
            "NProducedIntervals": int(produced_arr.size),
            "MeanProducedIntervalMs": float(np.nanmean(produced_arr) * 1000.0) if produced_arr.size else np.nan,
            "SDProducedIntervalMs": float(np.nanstd(produced_arr, ddof=1) * 1000.0) if produced_arr.size > 1 else np.nan,
            "CVProducedInterval": float(np.nanstd(produced_arr, ddof=1) / np.nanmean(produced_arr)) if produced_arr.size > 1 and np.nanmean(produced_arr) != 0 else np.nan,
            "MeanConstantErrorMs": float(np.nanmean(ce_arr) * 1000.0) if ce_arr.size else np.nan,
            "MeanAbsConstantErrorMs": float(np.nanmean(np.abs(ce_arr)) * 1000.0) if ce_arr.size else np.nan,
            "MeanAsynchronyMs": float(np.nanmean(asynchrony) * 1000.0) if asynchrony else np.nan,
        })

        for idx, async_s in enumerate(asynchrony, start=1):
            if task != "PSC":
                continue
            if np.isfinite(target_s) and target_s != 0:
                phase_cycle = ((async_s / float(target_s) + 0.5) % 1.0) - 0.5
                phase_rad = phase_cycle * 2.0 * np.pi
            else:
                phase_cycle = np.nan
                phase_rad = np.nan
            asynchrony_rows.append({
                "Session": session,
                "Trial": trial,
                "Task": task,
                "Condition": condition,
                "AsynchronyOrder": idx,
                "TargetIntervalMs": float(target_s * 1000.0) if np.isfinite(target_s) else np.nan,
                "AsynchronyMs": async_s * 1000.0,
                "AsynchronyPhaseCycle": phase_cycle,
                "AsynchronyPhaseRad": phase_rad,
                "Correct": correct,
                "Complete": complete,
            })

        for idx, interval_s in enumerate(produced, start=1):
            if idx - 1 < len(constant_error):
                err_s = constant_error[idx - 1]
            elif np.isfinite(target_s):
                err_s = interval_s - float(target_s)
            else:
                err_s = np.nan
            interval_rows.append({
                "Session": session,
                "Trial": trial,
                "Task": task,
                "Condition": condition,
                "IntervalOrder": idx,
                "TargetIntervalMs": float(target_s * 1000.0) if np.isfinite(target_s) else np.nan,
                "ProducedIntervalMs": interval_s * 1000.0,
                "ConstantErrorMs": err_s * 1000.0 if np.isfinite(err_s) else np.nan,
                "AbsConstantErrorMs": abs(err_s) * 1000.0 if np.isfinite(err_s) else np.nan,
                "Correct": correct,
                "Complete": complete,
            })

        idx = 1
        while f"Tap_{idx}" in psy.columns:
            tap_time = pd.to_numeric(row.get(f"Tap_{idx}", np.nan), errors="coerce")
            if np.isfinite(tap_time):
                tap_rows.append({
                    "Session": session,
                    "Trial": trial,
                    "Task": task,
                    "Condition": condition,
                    "TapOrder": idx,
                    "TapTime": float(tap_time),
                    "TapFromFirstStimMs": float((tap_time - first_stim) * 1000.0) if np.isfinite(first_stim) else np.nan,
                    "TapFromFirstTapMs": float((tap_time - first_tap) * 1000.0) if np.isfinite(first_tap) else np.nan,
                    "TapFromLastStimMs": float((tap_time - last_stim) * 1000.0) if np.isfinite(last_stim) else np.nan,
                    "Correct": correct,
                    "Complete": complete,
                })
            idx += 1

    return (
        pd.DataFrame(trial_rows),
        pd.DataFrame(interval_rows),
        pd.DataFrame(tap_rows),
        pd.DataFrame(asynchrony_rows),
    )


def condition_summary(trials, intervals):
    rows = []
    for (session, condition), sub in trials.groupby(["Session", "Condition"], dropna=False):
        int_sub = intervals[(intervals["Session"] == session) & (intervals["Condition"] == condition)]
        complete_trials = sub[sub["Complete"] == 1]
        correct_trials = sub[sub["Correct"] == 1]
        complete_int = int_sub[int_sub["Complete"] == 1]
        correct_int = int_sub[int_sub["Correct"] == 1]
        rows.append({
            "Session": session,
            "Condition": condition,
            "n_total": int(len(sub)),
            "n_complete": int(sub["Complete"].sum()),
            "n_correct": int(sub["Correct"].sum()),
            "n_first_tap": int(sub["HasFirstTap"].sum()),
            "pct_complete": float(100.0 * sub["Complete"].mean()) if len(sub) else np.nan,
            "pct_correct": float(100.0 * sub["Correct"].mean()) if len(sub) else np.nan,
            "pct_first_tap": float(100.0 * sub["HasFirstTap"].mean()) if len(sub) else np.nan,
            "mean_first_tap_from_last_stim_ms": complete_trials["FirstTapLatencyFromLastStimMs"].mean(),
            "sem_first_tap_from_last_stim_ms": sem(complete_trials["FirstTapLatencyFromLastStimMs"]),
            "mean_constant_error_ms_complete": complete_int["ConstantErrorMs"].mean(),
            "sem_constant_error_ms_complete": sem(complete_int["ConstantErrorMs"]),
            "mean_abs_error_ms_complete": complete_int["AbsConstantErrorMs"].mean(),
            "sem_abs_error_ms_complete": sem(complete_int["AbsConstantErrorMs"]),
            "sd_produced_interval_ms_complete": complete_int["ProducedIntervalMs"].std(ddof=1),
            "cv_produced_interval_complete": complete_int["ProducedIntervalMs"].std(ddof=1) / complete_int["ProducedIntervalMs"].mean() if len(complete_int) > 1 else np.nan,
            "mean_constant_error_ms_correct": correct_int["ConstantErrorMs"].mean(),
            "sem_constant_error_ms_correct": sem(correct_int["ConstantErrorMs"]),
            "mean_abs_error_ms_correct": correct_int["AbsConstantErrorMs"].mean(),
            "sem_abs_error_ms_correct": sem(correct_int["AbsConstantErrorMs"]),
            "sd_produced_interval_ms_correct": correct_int["ProducedIntervalMs"].std(ddof=1),
            "mean_trial_cv_complete": complete_trials["CVProducedInterval"].mean(),
            "mean_trial_cv_correct": correct_trials["CVProducedInterval"].mean(),
        })
    return pd.DataFrame(rows)


def serial_correction_summary(intervals):
    rows = []
    for (session, condition), sub in intervals.groupby(["Session", "Condition"], dropna=False):
        pairs = []
        for _, tdf in sub.sort_values("IntervalOrder").groupby("Trial"):
            errors = tdf["ConstantErrorMs"].to_numpy(dtype=float)
            errors = errors[np.isfinite(errors)]
            if errors.size >= 2:
                pairs.extend(zip(errors[:-1], errors[1:]))
        if pairs:
            x = np.asarray([p[0] for p in pairs], dtype=float)
            y = np.asarray([p[1] for p in pairs], dtype=float)
            r = float(np.corrcoef(x, y)[0, 1]) if x.size >= 3 and np.nanstd(x) > 0 and np.nanstd(y) > 0 else np.nan
            slope = float(np.polyfit(x, y, 1)[0]) if x.size >= 3 and np.nanstd(x) > 0 else np.nan
        else:
            r = np.nan
            slope = np.nan
        rows.append({
            "Session": session,
            "Condition": condition,
            "n_pairs": len(pairs),
            "lag1_error_r": r,
            "lag1_error_slope": slope,
        })
    return pd.DataFrame(rows)


def global_condition_summary(summary):
    rows = []
    if summary.empty:
        return pd.DataFrame(rows)

    metric_cols = [
        "pct_complete",
        "pct_correct",
        "pct_first_tap",
        "mean_first_tap_from_last_stim_ms",
        "mean_constant_error_ms_complete",
        "mean_abs_error_ms_complete",
        "sd_produced_interval_ms_complete",
        "cv_produced_interval_complete",
        "mean_trial_cv_complete",
    ]
    for condition, sub in summary.groupby("Condition", dropna=False):
        row = {
            "Condition": condition,
            "Task": str(condition).split("_", 1)[0] if "_" in str(condition) else "",
            "n_sessions": int(sub["Session"].nunique()),
            "n_total": int(pd.to_numeric(sub["n_total"], errors="coerce").sum()),
            "n_complete": int(pd.to_numeric(sub["n_complete"], errors="coerce").sum()),
            "n_correct": int(pd.to_numeric(sub["n_correct"], errors="coerce").sum()),
            "n_first_tap": int(pd.to_numeric(sub["n_first_tap"], errors="coerce").sum()),
        }
        total = row["n_total"]
        row["pct_complete_pooled"] = 100.0 * row["n_complete"] / total if total else np.nan
        row["pct_correct_pooled"] = 100.0 * row["n_correct"] / total if total else np.nan
        row["pct_first_tap_pooled"] = 100.0 * row["n_first_tap"] / total if total else np.nan
        for col in metric_cols:
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            row[f"{col}_session_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{col}_session_sem"] = sem(vals) if len(vals) else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    if len(out):
        order = {cond: idx for idx, cond in enumerate(CONDITION_ORDER)}
        out["_order"] = out["Condition"].map(order).fillna(999)
        out = out.sort_values(["_order", "Condition"]).drop(columns=["_order"])
    return out


def ml_feature_table(summary, serial):
    if summary.empty:
        return pd.DataFrame()
    features = summary.copy()
    if len(serial):
        features = features.merge(serial, on=["Session", "Condition"], how="left")
    features["Task"] = features["Condition"].astype(str).str.split("_", n=1).str[0]
    return features


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.18, linewidth=0.8)


def add_legend_if_labeled(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    labeled = [(handle, label) for handle, label in zip(handles, labels) if label and not label.startswith("_")]
    if labeled:
        ax.legend(*zip(*labeled), **kwargs)


def scatter_box_by_condition(ax, df, value_col, conditions, ylabel, title, zero_line=False):
    rng = np.random.default_rng(42)
    positions = np.arange(len(conditions))
    data = [
        pd.to_numeric(df.loc[df["Condition"] == cond, value_col], errors="coerce").dropna().to_numpy(dtype=float)
        for cond in conditions
    ]
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.2},
        whiskerprops={"color": "#6b7280", "linewidth": 0.9},
        capprops={"color": "#6b7280", "linewidth": 0.9},
    )
    for patch, cond in zip(bp["boxes"], conditions):
        patch.set(facecolor=CONDITION_COLORS.get(cond, "#8c959f"), alpha=0.14,
                  edgecolor=CONDITION_COLORS.get(cond, "#8c959f"), linewidth=1.1)
    for pos, cond, values in zip(positions, conditions, data):
        if values.size == 0:
            continue
        jitter = rng.normal(0.0, 0.045, size=values.size)
        ax.scatter(np.full(values.size, pos) + jitter, values, s=14,
                   color=CONDITION_COLORS.get(cond, "#8c959f"), alpha=0.52, linewidths=0, zorder=3)
        mean = float(np.nanmean(values))
        err = sem(values)
        ax.errorbar(pos + 0.22, mean, yerr=err if np.isfinite(err) else None,
                    marker="o", markersize=5.2, color="#111111", ecolor="#111111",
                    elinewidth=1.0, capsize=3, zorder=4)
    if zero_line:
        ax.axhline(0, color="#111111", linewidth=0.9, linestyle="--", alpha=0.75)
    ax.set_xticks(positions)
    ax.set_xticklabels(conditions, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    style_axes(ax)


def plot_performance(session, trials, out_dir):
    conditions = ordered_conditions(trials["Condition"].dropna())
    x = np.arange(len(conditions))
    metrics = [
        ("HasFirstTap", "primer tap", "#386fa4", "o"),
        ("Complete", "completo", "#6a994e", "s"),
        ("Correct", "correcto", "#bc4749", "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    for metric, label, color, marker in metrics:
        vals = [100.0 * trials.loc[trials["Condition"] == cond, metric].mean() for cond in conditions]
        axes[0].plot(x, vals, color=color, marker=marker, linewidth=1.8, markersize=6.2, label=label)
        for xpos, val in zip(x, vals):
            axes[0].text(xpos, val + 2.2, f"{val:.0f}%", color=color, ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conditions, rotation=25, ha="right")
    axes[0].set_ylabel("Ensayos (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Resultado conductual por condición")
    add_legend_if_labeled(axes[0], frameon=False, fontsize="small")
    style_axes(axes[0])

    totals = [len(trials[trials["Condition"] == cond]) for cond in conditions]
    axes[1].plot(x, totals, color="#111111", marker="o", linewidth=1.5)
    axes[1].scatter(x, totals, s=75, color=[CONDITION_COLORS.get(c, "#8c959f") for c in conditions], zorder=3)
    for xpos, val in zip(x, totals):
        axes[1].text(xpos, val + max(1, max(totals) * 0.03), str(val), ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conditions, rotation=25, ha="right")
    axes[1].set_ylabel("Ensayos")
    axes[1].set_title("Tamaño muestral")
    style_axes(axes[1])

    fig.suptitle(session)
    plt.tight_layout()
    path = out_dir / "behavior_performance.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_timing(session, trials, intervals, out_dir):
    conditions = ordered_conditions(trials["Condition"].dropna())
    complete_intervals = intervals[intervals["Complete"] == 1].copy()
    complete_trials = trials[trials["Complete"] == 1].copy()

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6))
    axes = axes.ravel()
    scatter_box_by_condition(
        axes[0], complete_intervals, "ConstantErrorMs", conditions,
        "Error constante (ms)", "Precisión con signo", zero_line=True
    )
    scatter_box_by_condition(
        axes[1], complete_intervals, "AbsConstantErrorMs", conditions,
        "Error absoluto (ms)", "Precisión absoluta"
    )
    scatter_box_by_condition(
        axes[2], complete_trials, "CVProducedInterval", conditions,
        "CV intra-ensayo", "Variabilidad normalizada"
    )
    scatter_box_by_condition(
        axes[3], complete_trials, "FirstTapLatencyFromLastStimMs", conditions,
        "Primer tap - último estímulo (ms)", "Relación tap-metrónomo", zero_line=True
    )
    fig.suptitle(f"{session} | distribuciones en ensayos completos")
    plt.tight_layout()
    path = out_dir / "timing_accuracy_variability.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_interval_order(session, intervals, out_dir):
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for condition in ordered_conditions(intervals["Condition"].dropna()):
        sub = intervals[(intervals["Condition"] == condition) & (intervals["Complete"] == 1)]
        if sub.empty:
            continue
        grouped = sub.groupby("IntervalOrder")
        means = grouped["ProducedIntervalMs"].mean()
        errs = grouped["ProducedIntervalMs"].apply(sem)
        ax.errorbar(means.index, means.values, yerr=errs.values, marker="o", linewidth=1.8,
                    capsize=3, color=CONDITION_COLORS.get(condition, "#8c959f"), label=condition)
        target = sub["TargetIntervalMs"].dropna()
        if len(target):
            ax.axhline(target.median(), color=CONDITION_COLORS.get(condition, "#8c959f"),
                       linestyle=":", linewidth=0.9, alpha=0.55)
    ax.set_xlabel("Orden serial del intervalo producido")
    ax.set_ylabel("Intervalo producido (ms)")
    ax.set_title(f"{session} | trayectoria temporal dentro de la secuencia")
    add_legend_if_labeled(ax, frameon=False, fontsize="small", ncol=2)
    style_axes(ax)
    plt.tight_layout()
    path = out_dir / "produced_intervals_by_order.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_tap_raster(session, trials, taps, out_dir, align_col, align_label, filename):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax_raster, ax_density = axes
    y = 0
    yticks = []
    ylabels = []
    for condition in ordered_conditions(trials["Condition"].dropna()):
        cond_trials = trials[trials["Condition"] == condition].sort_values(["Correct", "Complete", "Trial"], ascending=[False, False, True])
        if cond_trials.empty:
            continue
        yticks.append(y + len(cond_trials) / 2)
        ylabels.append(condition)
        for _, trow in cond_trials.iterrows():
            trial_taps = taps[(taps["Trial"] == trow["Trial"]) & (taps["Condition"] == condition)]
            xs = trial_taps[align_col].dropna().to_numpy(dtype=float)
            if xs.size:
                ax_raster.scatter(xs, np.full(xs.size, y), s=9, color=CONDITION_COLORS.get(condition, "#8c959f"), alpha=0.8)
            y += 1
        ax_raster.axhline(y - 0.5, color="#d0d7de", linewidth=0.8)

        xs = taps.loc[taps["Condition"] == condition, align_col].dropna().to_numpy(dtype=float)
        if xs.size:
            bins = np.linspace(max(-200, xs.min() - 100), xs.max() + 100, 60)
            counts, edges = np.histogram(xs, bins=bins)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax_density.plot(centers, counts / max(1, len(cond_trials)), color=CONDITION_COLORS.get(condition, "#8c959f"),
                            linewidth=1.8, label=condition)
    ax_raster.axvline(0, color="#111111", linestyle="--", linewidth=0.9)
    ax_raster.set_yticks(yticks)
    ax_raster.set_yticklabels(ylabels)
    ax_raster.set_xlabel(f"Tiempo desde {align_label} (ms)")
    ax_raster.set_ylabel("Ensayos ordenados por condición")
    ax_raster.set_title("Raster conductual de taps")
    style_axes(ax_raster)

    ax_density.axvline(0, color="#111111", linestyle="--", linewidth=0.9)
    ax_density.set_xlabel(f"Tiempo desde {align_label} (ms)")
    ax_density.set_ylabel("Taps por ensayo por bin")
    ax_density.set_title("Densidad temporal de taps")
    add_legend_if_labeled(ax_density, frameon=False, fontsize="small")
    style_axes(ax_density)
    fig.suptitle(f"{session} | alineado a {align_label}")
    plt.tight_layout()
    path = out_dir / filename
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_tap_density_by_task(session, trials, taps, out_dir, filename="tap_density_by_task.png"):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8), sharey=True)
    alignments = [
        ("TapFromFirstStimMs", "primer estímulo", (-250, 4500)),
        ("TapFromFirstTapMs", "primer tap", (-250, 3500)),
    ]
    for row_idx, task in enumerate(TASK_ORDER):
        for col_idx, (align_col, align_label, xlim) in enumerate(alignments):
            ax = axes[row_idx, col_idx]
            task_trials = trials[trials["Task"] == task]
            for condition in ordered_conditions(task_trials["Condition"].dropna()):
                cond_trials = task_trials[task_trials["Condition"] == condition]
                xs = taps.loc[(taps["Task"] == task) & (taps["Condition"] == condition), align_col].dropna().to_numpy(dtype=float)
                if xs.size == 0 or cond_trials.empty:
                    continue
                bins = np.linspace(xlim[0], xlim[1], 82)
                counts, edges = np.histogram(xs, bins=bins)
                centers = 0.5 * (edges[:-1] + edges[1:])
                ax.plot(centers, counts / max(1, len(cond_trials)), linewidth=1.9,
                        color=CONDITION_COLORS.get(condition, "#8c959f"), label=condition)
            ax.axvline(0, color="#111111", linestyle="--", linewidth=0.9)
            ax.set_xlim(*xlim)
            ax.set_title(f"{task} | alineado a {align_label}")
            ax.set_xlabel(f"Tiempo desde {align_label} (ms)")
            if col_idx == 0:
                ax.set_ylabel("Taps por ensayo por bin")
            if row_idx == 0 and col_idx == 1:
                add_legend_if_labeled(ax, frameon=False, fontsize="small")
            style_axes(ax)
    fig.suptitle(f"{session} | densidad temporal de taps separada por tarea")
    plt.tight_layout()
    path = out_dir / filename
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_serial_correction(session, intervals, serial_summary, out_dir):
    conditions = ordered_conditions(intervals["Condition"].dropna())
    n = max(1, len(conditions))
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.9 * ncols, 3.7 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, condition in zip(axes, conditions):
        sub = intervals[(intervals["Condition"] == condition) & (intervals["Complete"] == 1)]
        pairs = []
        for _, tdf in sub.sort_values("IntervalOrder").groupby("Trial"):
            errors = tdf["ConstantErrorMs"].to_numpy(dtype=float)
            errors = errors[np.isfinite(errors)]
            if errors.size >= 2:
                pairs.extend(zip(errors[:-1], errors[1:]))
        if pairs:
            x = np.asarray([p[0] for p in pairs], dtype=float)
            y = np.asarray([p[1] for p in pairs], dtype=float)
            ax.scatter(x, y, s=16, color=CONDITION_COLORS.get(condition, "#8c959f"), alpha=0.65)
            if x.size >= 3 and np.nanstd(x) > 0:
                xx = np.linspace(np.nanmin(x), np.nanmax(x), 100)
                slope, intercept = np.polyfit(x, y, 1)
                ax.plot(xx, slope * xx + intercept, color="#111111", linewidth=1.0)
        row = serial_summary[(serial_summary["Session"] == session) & (serial_summary["Condition"] == condition)]
        r = row["lag1_error_r"].iloc[0] if len(row) else np.nan
        n = int(row["n_pairs"].iloc[0]) if len(row) else 0
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.axvline(0, color="#555555", linewidth=0.8)
        ax.set_title(f"{condition} | r={r:.2f} n={n}" if np.isfinite(r) else f"{condition} | n={n}")
        ax.set_xlabel("Error intervalo k (ms)")
        ax.set_ylabel("Error intervalo k+1 (ms)")
        style_axes(ax)
    for ax in axes[len(conditions):]:
        ax.axis("off")
    fig.suptitle(f"{session} | corrección serial lag-1")
    plt.tight_layout()
    path = out_dir / "serial_error_correction.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_asynchrony_polar(session, asynchrony, out_dir):
    if "Condition" in asynchrony.columns and len(asynchrony):
        psc_conditions = [cond for cond in ordered_conditions(asynchrony["Condition"].dropna()) if cond.startswith("PSC")]
    else:
        psc_conditions = []
    if not psc_conditions:
        psc_conditions = ["PSC_550", "PSC_850"]
    n = len(psc_conditions)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.4), subplot_kw={"projection": "polar"})
    axes = np.atleast_1d(axes).ravel()
    bins = np.linspace(-np.pi, np.pi, 25)
    for ax, condition in zip(axes, psc_conditions):
        sub = asynchrony[(asynchrony["Condition"] == condition) & (asynchrony["Complete"] == 1)]
        phases = pd.to_numeric(sub["AsynchronyPhaseRad"], errors="coerce").dropna().to_numpy(dtype=float)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_thetagrids([0, 90, 180, 270], labels=["0", "+1/4", "+/-1/2", "-1/4"])
        ax.grid(True, alpha=0.22)
        if phases.size:
            counts, edges = np.histogram(phases, bins=bins)
            width = np.diff(edges)
            centers = edges[:-1] + width / 2.0
            max_count = max(1, int(counts.max()))
            ax.bar(centers, counts, width=width * 0.92, bottom=0,
                   color=CONDITION_COLORS.get(condition, "#8c959f"), alpha=0.42,
                   edgecolor=CONDITION_COLORS.get(condition, "#8c959f"), linewidth=0.8)
            mean_vec = np.nanmean(np.exp(1j * phases))
            mean_angle = float(np.angle(mean_vec))
            resultant = float(np.abs(mean_vec))
            ax.plot([mean_angle, mean_angle], [0, max_count * resultant],
                    color="#111111", linewidth=2.2)
            title = f"{condition} | R={resultant:.2f} n={phases.size}"
        else:
            title = f"{condition} | sin datos"
        ax.set_title(title, va="bottom", fontsize=10)
        ax.set_yticklabels([])
    fig.suptitle(f"{session} | asincronía PSC como fase del ciclo (0 = tap sincronizado)")
    plt.tight_layout()
    path = out_dir / "asynchrony_polar.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_global_performance(global_summary, out_dir):
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    conditions = ordered_conditions(global_summary["Condition"].dropna())
    x = np.arange(len(conditions))
    metrics = [
        ("pct_first_tap_pooled", "primer tap", "#386fa4", "o"),
        ("pct_complete_pooled", "completo", "#6a994e", "s"),
        ("pct_correct_pooled", "correcto", "#bc4749", "D"),
    ]
    for col, label, color, marker in metrics:
        vals = [
            pd.to_numeric(global_summary.loc[global_summary["Condition"] == cond, col], errors="coerce").mean()
            for cond in conditions
        ]
        ax.plot(x, vals, color=color, marker=marker, linewidth=1.9, markersize=6.2, label=label)
        for xpos, val in zip(x, vals):
            if np.isfinite(val):
                ax.text(xpos, val + 2.0, f"{val:.0f}%", color=color, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=25, ha="right")
    ax.set_ylabel("Ensayos (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Rendimiento global ponderado por ensayo")
    add_legend_if_labeled(ax, frameon=False, fontsize="small")
    style_axes(ax)
    plt.tight_layout()
    path = out_dir / "global_behavior_performance.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_global_timing(trials, intervals, out_dir):
    conditions = ordered_conditions(trials["Condition"].dropna())
    complete_intervals = intervals[intervals["Complete"] == 1].copy()
    complete_trials = trials[trials["Complete"] == 1].copy()
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6))
    axes = axes.ravel()
    scatter_box_by_condition(axes[0], complete_intervals, "ConstantErrorMs", conditions,
                             "Error constante (ms)", "Precisión global con signo", zero_line=True)
    scatter_box_by_condition(axes[1], complete_intervals, "AbsConstantErrorMs", conditions,
                             "Error absoluto (ms)", "Precisión global absoluta")
    scatter_box_by_condition(axes[2], complete_trials, "CVProducedInterval", conditions,
                             "CV intra-ensayo", "Variabilidad global normalizada")
    scatter_box_by_condition(axes[3], complete_trials, "FirstTapLatencyFromLastStimMs", conditions,
                             "Primer tap - último estímulo (ms)", "Latencia global al metrónomo", zero_line=True)
    fig.suptitle("Todas las sesiones | distribuciones en ensayos completos")
    plt.tight_layout()
    path = out_dir / "global_timing_accuracy_variability.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_global_asynchrony_polar(asynchrony, out_dir):
    return plot_asynchrony_polar("Todas las sesiones", asynchrony, out_dir)


def write_outputs(year):
    year_root = RESULTS_ROOT / year
    out_dir = ANALYTICS_ROOT / year / "_behavior"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_trials = []
    all_intervals = []
    all_taps = []
    all_asynchronies = []
    manifest_designs = load_manifest_designs(year)
    for session_dir in processed_sessions(year_root):
        trials, intervals, taps, asynchronies = build_long_tables(session_dir, manifest_designs=manifest_designs)
        all_trials.append(trials)
        all_intervals.append(intervals)
        all_taps.append(taps)
        all_asynchronies.append(asynchronies)

    trials = pd.concat(all_trials, ignore_index=True) if all_trials else pd.DataFrame()
    intervals = pd.concat(all_intervals, ignore_index=True) if all_intervals else pd.DataFrame()
    taps = pd.concat(all_taps, ignore_index=True) if all_taps else pd.DataFrame()
    asynchronies = pd.concat(all_asynchronies, ignore_index=True) if all_asynchronies else pd.DataFrame()
    summary = condition_summary(trials, intervals) if len(trials) else pd.DataFrame()
    serial = serial_correction_summary(intervals) if len(intervals) else pd.DataFrame()
    global_summary = global_condition_summary(summary)
    ml_features = ml_feature_table(summary, serial)

    trials.to_csv(out_dir / "trial_timing_metrics.csv", index=False)
    intervals.to_csv(out_dir / "interval_timing_long.csv", index=False)
    taps.to_csv(out_dir / "tap_timing_long.csv", index=False)
    asynchronies.to_csv(out_dir / "asynchrony_long.csv", index=False)
    summary.to_csv(out_dir / "condition_timing_summary.csv", index=False)
    serial.to_csv(out_dir / "serial_correction_summary.csv", index=False)
    global_summary.to_csv(out_dir / "global_condition_summary.csv", index=False)
    ml_features.to_csv(out_dir / "ml_feature_table.csv", index=False)

    global_figures = {}
    if len(trials):
        global_dir = out_dir / "_global"
        global_dir.mkdir(parents=True, exist_ok=True)
        global_figures = {
            "Performance": plot_global_performance(global_summary, global_dir) if len(global_summary) else "",
            "Timing": plot_global_timing(trials, intervals, global_dir) if len(intervals) else "",
            "TapDensityByTask": plot_tap_density_by_task("Todas las sesiones", trials, taps, global_dir, "global_tap_density_by_task.png") if len(taps) else "",
            "AsynchronyPolar": plot_global_asynchrony_polar(asynchronies, global_dir) if len(asynchronies) else "",
        }
    pd.DataFrame([{key: rel(path) if path else "" for key, path in global_figures.items()}]).to_csv(
        out_dir / "global_figures.csv", index=False
    )

    figure_rows = []
    for session in sorted(trials["Session"].unique()) if len(trials) else []:
        session_name = session.split("/", 1)[-1]
        fig_dir = out_dir / safe_name(session_name)
        fig_dir.mkdir(parents=True, exist_ok=True)
        st = trials[trials["Session"] == session]
        si = intervals[intervals["Session"] == session]
        staps = taps[taps["Session"] == session]
        sa = asynchronies[asynchronies["Session"] == session]
        paths = {
            "Performance": plot_performance(session, st, fig_dir),
            "Timing": plot_timing(session, st, si, fig_dir),
            "IntervalOrder": plot_interval_order(session, si, fig_dir),
            "TapRasterStimulus": plot_tap_raster(
                session, st, staps, fig_dir, "TapFromFirstStimMs", "el primer estímulo", "tap_raster_first_stimulus.png"
            ),
            "TapRasterFirstTap": plot_tap_raster(
                session, st, staps, fig_dir, "TapFromFirstTapMs", "el primer tap", "tap_raster_first_tap.png"
            ),
            "TapDensityByTask": plot_tap_density_by_task(session, st, staps, fig_dir),
            "SerialCorrection": plot_serial_correction(session, si, serial, fig_dir),
            "AsynchronyPolar": plot_asynchrony_polar(session, sa, fig_dir),
        }
        figure_rows.append({"Session": session, **{key: rel(path) for key, path in paths.items()}})

    figures = pd.DataFrame(figure_rows)
    figures.to_csv(out_dir / "session_figures.csv", index=False)
    return out_dir, len(trials), len(intervals), len(taps), len(asynchronies), len(figures)


def main():
    year = os.environ.get("PIPELINE_SUMMARY_YEAR", "2026").strip()
    out_dir, n_trials, n_intervals, n_taps, n_async, n_sessions = write_outputs(year)
    print(f"Wrote behavior/timing outputs to {out_dir}")
    print(f"Sessions: {n_sessions} | Trials: {n_trials} | Intervals: {n_intervals} | Taps: {n_taps} | Asynchronies: {n_async}")


if __name__ == "__main__":
    main()
