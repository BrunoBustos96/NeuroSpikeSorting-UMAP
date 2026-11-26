#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regenerate raster/PSTH figures from existing Neuron_*_Data.csv files.

This is intentionally graphics-only: it does not touch NS6 extraction,
UMAP/HDBSCAN labels, or spike sorting outputs.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


BASE_DIR = Path(__file__).resolve().parents[1]
from rutas_pipeline import RESULTS_ROOT
PROCESSED_ROOT = RESULTS_ROOT
OUTPUT_FOLDER = "Unsupervised_UMAP"

ALIGN_EVENT = "First Tap"
CLASS_COL = "Class"
WINDOW_PRE_SECONDS = 4.0
POST_LAST_STIMULUS_SECONDS = 0.5
POST_LAST_TAP_SECONDS = 0.5
PSTH_WIN = 0.20
PSTH_STEP = 0.05
GAUSSIAN_DENSITY_SIGMA = 0.030
GAUSSIAN_DENSITY_STEP = 0.010
MIN_TRIALS_PER_CONDITION = 10
MIN_RASTER_DISPLAY_TRIALS = 24

STIM_EVENT_COLOR = "#111111"
TAP_EVENT_COLOR = "#ffffff"
TAP_EVENT_EDGE_COLOR = "#111111"

CONDITION_COLORS = {
    "PSC_550": "#0072b2",
    "PSC_850": "#8f3f97",
    "RIU_550": "#009e73",
    "RIU_850": "#d55e00",
}

TRIAL_SELECTION_LABELS = {
    "correct": "ensayos correctos",
    "tap_response": "ensayos con primer tap",
    "complete": "ensayos completos",
    "correct_or_complete": "ensayos correctos o completos",
}


def get_condition_color(condition):
    condition = str(condition).upper()
    for key, color in CONDITION_COLORS.items():
        if key in condition:
            return color
    return "#4d4d4d"


def trial_selection_label(mode):
    return TRIAL_SELECTION_LABELS.get(str(mode), str(mode))


def session_plot_window(df):
    if ALIGN_EVENT not in df.columns:
        return [-4.0, 4.0]
    rel_candidates = []
    for event_col in ("Last Tap", "Last Stimulus"):
        if event_col not in df.columns:
            continue
        rel = pd.to_numeric(df[event_col], errors="coerce") - pd.to_numeric(df[ALIGN_EVENT], errors="coerce")
        rel = rel.replace([np.inf, -np.inf], np.nan).dropna()
        if len(rel):
            rel_candidates.append(float(rel.max()))
    if rel_candidates:
        return [-WINDOW_PRE_SECONDS, max(4.0, max(rel_candidates) + POST_LAST_TAP_SECONDS)]
    return [-4.0, 4.0]


def event_times(row, prefix, plot_window):
    times = []
    align = row.get(ALIGN_EVENT, np.nan)
    if pd.isna(align):
        return times
    idx = 1
    while f"{prefix}_{idx}" in row.index:
        value = row.get(f"{prefix}_{idx}", np.nan)
        if pd.notna(value):
            rel = float(value) - float(align)
            if plot_window[0] <= rel <= plot_window[1]:
                times.append(rel)
        idx += 1
    return times

def overlap_segments_by_trial(df, plot_window):
    windows = []
    for idx, row in df.iterrows():
        align = pd.to_numeric(row.get(ALIGN_EVENT, np.nan), errors="coerce")
        if np.isfinite(align):
            windows.append((idx, float(align), float(align) + plot_window[0], float(align) + plot_window[1]))
    segments = {idx: [] for idx, _, _, _ in windows}
    for idx, align, start, end in windows:
        for other_idx, _, other_start, other_end in windows:
            if other_idx == idx:
                continue
            overlap_start = max(start, other_start)
            overlap_end = min(end, other_end)
            if overlap_end > overlap_start:
                segments[idx].append((overlap_start - align, overlap_end - align))
    return segments


def calculate_causal_psth(spike_times, n_trials, t_start, t_end, win, step):
    if n_trials == 0:
        return np.array([]), np.array([])
    starts = np.arange(t_start, t_end - win + 1e-9, step)
    spikes = np.asarray(spike_times, dtype=float)
    rates = []
    plot_times = []
    for start in starts:
        end = start + win
        rates.append(np.sum((spikes >= start) & (spikes < end)) / (n_trials * win))
        plot_times.append(start + win - step)
    return np.asarray(plot_times), np.asarray(rates)

def calculate_gaussian_density(spike_times, n_trials, t_start, t_end,
                               sigma=GAUSSIAN_DENSITY_SIGMA, step=GAUSSIAN_DENSITY_STEP):
    if n_trials == 0:
        return np.array([]), np.array([])
    times = np.arange(t_start, t_end + 1e-9, step)
    spikes = np.asarray(spike_times, dtype=float)
    spikes = spikes[np.isfinite(spikes)]
    if spikes.size == 0:
        return times, np.zeros_like(times)
    density = np.zeros_like(times, dtype=float)
    norm = sigma * np.sqrt(2.0 * np.pi) * n_trials
    chunk_size = 4000
    for start in range(0, spikes.size, chunk_size):
        chunk = spikes[start:start + chunk_size]
        density += np.exp(-0.5 * ((times[:, None] - chunk[None, :]) / sigma) ** 2).sum(axis=1) / norm
    return times, density


def spike_columns(df):
    return [col for col in df.columns if col.startswith("Spike_")]


def class_maps(df):
    if "Condition" in df.columns:
        labels = df.groupby(CLASS_COL)["Condition"].first().to_dict()
    else:
        labels = {cls: f"C{int(cls)}" for cls in sorted(df[CLASS_COL].dropna().unique())}
    colors = {cls: get_condition_color(label) for cls, label in labels.items()}
    return labels, colors


def condition_summary(data_path, df, labels):
    path = data_path.with_name(data_path.name.replace("_Data.csv", "_ConditionSummary.csv"))
    if path.exists():
        return pd.read_csv(path)

    group_cols = [CLASS_COL, "Condition"] if "Condition" in df.columns else [CLASS_COL]
    summary = df.groupby(group_cols, dropna=False).size().reset_index(name="n_selected_trials")
    if "Condition" not in summary.columns:
        summary["Condition"] = summary[CLASS_COL].map(labels)
    summary["n_strict_correct"] = pd.to_numeric(df.get("StrictCorrect", 0), errors="coerce").fillna(0).sum()
    summary["status"] = np.where(summary["n_selected_trials"] >= MIN_TRIALS_PER_CONDITION, "OK", f"LOW_N_LT_{MIN_TRIALS_PER_CONDITION}")
    return summary


def regenerate_one(data_path):
    df = pd.read_csv(data_path)
    if len(df) == 0:
        return False

    plot_window = session_plot_window(df)
    labels, colors = class_maps(df)
    summary = condition_summary(data_path, df, labels)
    mode = str(df["TrialSelectionMode"].dropna().iloc[0]) if "TrialSelectionMode" in df.columns and df["TrialSelectionMode"].notna().any() else "correct"

    meta_cols = [CLASS_COL]
    for col in ("Task", "NominalTargetMs", "Condition"):
        if col in df.columns:
            meta_cols.append(col)
    df_meta = df[meta_cols].copy()
    df_meta["Orig_Idx"] = df.index
    sort_cols = [col for col in ("Task", "NominalTargetMs", CLASS_COL, "Orig_Idx") if col in df_meta.columns]
    df_sorted = df_meta.sort_values(by=sort_cols, ascending=[True] * len(sort_cols)).reset_index(drop=True)
    display_rows = max(len(df_sorted), MIN_RASTER_DISPLAY_TRIALS)
    y_offset = max(0.0, (display_rows - len(df_sorted)) / 2.0)
    df_sorted["Plot_Y"] = np.arange(len(df_sorted), dtype=float) + y_offset
    y_map = {row["Orig_Idx"]: row["Plot_Y"] for _, row in df_sorted.iterrows()}

    raster_rows = []
    event_rows = []
    spikes_by_class = {}
    trials_per_class = {}
    event_times_by_name = {"Stimulus": {}, "Tap": {}}
    spk_cols = spike_columns(df)

    for idx, row in df.iterrows():
        class_val = row.get(CLASS_COL, 0)
        trials_per_class[class_val] = trials_per_class.get(class_val, 0) + 1
        spikes_by_class.setdefault(class_val, [])
        spikes = pd.to_numeric(row[spk_cols], errors="coerce").dropna().to_numpy(dtype=float) if spk_cols else np.array([])
        spikes = spikes[(spikes >= plot_window[0]) & (spikes <= plot_window[1])]
        spikes_by_class[class_val].extend(spikes.tolist())
        for spike in spikes:
            raster_rows.append({"Time": spike, "Trial_Original_Idx": idx, "Class": class_val})

        for event_name, prefix in (("Stimulus", "Stimulus"), ("Tap", "Tap")):
            rel_events = event_times(row, prefix, plot_window)
            for event_idx, event_t in enumerate(rel_events, start=1):
                event_times_by_name[event_name].setdefault(event_idx, []).append(event_t)
                event_rows.append({"Time": event_t, "Trial_Original_Idx": idx, "Class": class_val, "Event": event_name})

    if not raster_rows:
        return False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 11), sharex=True, gridspec_kw={"height_ratios": [2.05, 1.15]})
    ax1.hlines(df_sorted["Plot_Y"], plot_window[0], plot_window[1], color="#e9ecef", linewidth=0.35, alpha=0.75, zorder=0)
    overlap_segments = overlap_segments_by_trial(df, plot_window)
    for orig_idx, segments in overlap_segments.items():
        if orig_idx not in y_map:
            continue
        y_val = y_map[orig_idx]
        for seg_start, seg_end in segments:
            ax1.fill_betweenx(
                [y_val - 0.42, y_val + 0.42],
                max(plot_window[0], seg_start),
                min(plot_window[1], seg_end),
                color="#111111",
                alpha=0.035,
                linewidth=0,
                zorder=1,
            )

    if "Condition" in df_sorted.columns:
        for _, block in df_sorted.reset_index().groupby("Condition", sort=False):
            y0 = block["Plot_Y"].min() - 0.5
            y1 = block["Plot_Y"].max() + 0.5
            cls = block[CLASS_COL].iloc[0]
            ax1.axhspan(y0, y1, color=colors.get(cls, "#4d4d4d"), alpha=0.045, zorder=-1)

    raster_df = pd.DataFrame(raster_rows)
    raster_df["Plot_Y"] = raster_df["Trial_Original_Idx"].map(y_map)
    raster_df["Color"] = raster_df["Class"].map(colors).fillna("#4d4d4d")
    ax1.vlines(raster_df["Time"], raster_df["Plot_Y"] - 0.25, raster_df["Plot_Y"] + 0.25,
               colors=raster_df["Color"], linewidth=0.58, alpha=0.93, zorder=3)

    if event_rows:
        events = pd.DataFrame(event_rows)
        events["Plot_Y"] = events["Trial_Original_Idx"].map(y_map)
        stim = events[events["Event"] == "Stimulus"]
        taps = events[events["Event"] == "Tap"]
        if len(stim):
            ax1.scatter(stim["Time"], stim["Plot_Y"] + 0.33, marker="s", s=10,
                        facecolors=STIM_EVENT_COLOR, edgecolors="none", linewidths=0,
                        alpha=0.98, zorder=5)
        if len(taps):
            ax1.scatter(taps["Time"], taps["Plot_Y"] - 0.32, marker="D", s=22,
                        facecolors=TAP_EVENT_COLOR, edgecolors=TAP_EVENT_EDGE_COLOR,
                        linewidths=0.75, alpha=0.98, zorder=5)

    if "Condition" in df_sorted.columns:
        changes = df_sorted["Condition"].ne(df_sorted["Condition"].shift()).fillna(False)
        for y_line in changes[changes].index:
            if y_line > 0:
                ax1.axhline(df_sorted.loc[y_line, "Plot_Y"] - 0.5, color="#8a8a8a", linestyle=":", linewidth=0.8, alpha=0.55)
        if "Task" in df_sorted.columns:
            task_changes = df_sorted["Task"].ne(df_sorted["Task"].shift()).fillna(False)
            for y_line in task_changes[task_changes].index:
                if y_line > 0:
                    ax1.axhline(df_sorted.loc[y_line, "Plot_Y"] - 0.5, color="#333333", linestyle="-", linewidth=1.0, alpha=0.65)

        summary_by_condition = summary.set_index("Condition")
        for condition, block in df_sorted.reset_index().groupby("Condition", sort=False):
            cls = block[CLASS_COL].iloc[0]
            row_summary = summary_by_condition.loc[condition]
            if isinstance(row_summary, pd.DataFrame):
                row_summary = row_summary.iloc[0]
            n_trials = int(row_summary.get("n_selected_trials", len(block)))
            n_correct = int(row_summary.get("n_strict_correct", row_summary.get("n_correct_trials", n_trials)))
            status = str(row_summary.get("status", "OK"))
            label = f"{condition}  n={n_trials}"
            if n_correct != n_trials:
                label += f"  c={n_correct}"
            if status != "OK":
                label += "  (<10)"
            y_mid = (block["Plot_Y"].min() + block["Plot_Y"].max()) / 2
            ax1.text(plot_window[0] + 0.015 * (plot_window[1] - plot_window[0]), y_mid, label,
                     color=colors.get(cls, "#4d4d4d"), va="center", ha="left", fontsize=8.0,
                     fontweight="bold", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
                     clip_on=True, zorder=6)

    neuron = data_path.name.replace("Neuron_", "").replace("_Data.csv", "")
    electrode = data_path.parent.parent.name
    session = data_path.parents[2].name
    ax1.set_title(f"Neurona {neuron} | {session}|{electrode} | {trial_selection_label(mode)} n={len(df_sorted)}")
    ax1.set_ylabel("Ensayos ordenados por condicion")
    ax1.axvline(0, color="#b2182b", linestyle="--", linewidth=1.0)
    ax1.set_xlim(plot_window)
    ax1.set_ylim(-0.8, display_rows - 0.2)
    ax1.legend(handles=[
        Line2D([0], [0], marker="s", color=STIM_EVENT_COLOR, markerfacecolor=STIM_EVENT_COLOR,
               markeredgecolor=STIM_EVENT_COLOR, linestyle="None", label="Estímulo", markersize=5),
        Line2D([0], [0], marker="D", color=TAP_EVENT_EDGE_COLOR, markerfacecolor=TAP_EVENT_COLOR,
               linestyle="None", label="Tap", markersize=5),
    ], loc="upper right", fontsize="x-small", frameon=False)

    max_hz = 0.0
    density_rows = []
    classes = [cls for cls in sorted(trials_per_class) if trials_per_class.get(cls, 0) > 0]
    for cls in classes:
        psth_t, psth_hz = calculate_gaussian_density(
            spikes_by_class.get(cls, []), trials_per_class[cls],
            plot_window[0], plot_window[1],
            sigma=GAUSSIAN_DENSITY_SIGMA, step=GAUSSIAN_DENSITY_STEP,
        )
        color = colors.get(cls, "#4d4d4d")
        condition = labels.get(cls, f"C{int(cls)}")
        ax2.plot(psth_t, psth_hz, color=color, linewidth=1.7, alpha=0.88, label=condition)
        for t, hz in zip(psth_t, psth_hz):
            density_rows.append({
                "Class": cls,
                "Condition": condition,
                "TimeS": t,
                "DensityHz": hz,
                "n_trials": trials_per_class[cls],
                "KernelSigmaS": GAUSSIAN_DENSITY_SIGMA,
            })
        if len(psth_hz):
            max_hz = max(max_hz, float(np.max(psth_hz)))

    ax2.set_ylabel("Tasa de disparo (Hz)")
    ax2.set_xlabel("Tiempo alineado al primer tap (s)")
    ax2.set_xlim(plot_window)
    ax2.set_ylim(bottom=0, top=max_hz * 1.16 if max_hz > 0 else 1)
    ax2.axvline(0, color="#b2182b", linestyle="--", linewidth=1.0)
    ax2.grid(True, alpha=0.2)
    ax2.legend(loc="upper right", fontsize="x-small", frameon=False)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    low_n = summary.loc[summary["status"] != "OK", "Condition"].astype(str).tolist() if "status" in summary.columns else []
    if low_n:
        fig.text(0.015, 0.012, f"Nota: grupos con <{MIN_TRIALS_PER_CONDITION} {trial_selection_label(mode)}: {', '.join(low_n)}",
                 fontsize=8, color="#555555", ha="left")

    plt.tight_layout(rect=[0.04, 0.04, 0.995, 0.99])
    out_path = data_path.with_name(data_path.name.replace("_Data.csv", "_RasterPSTH.png"))
    plt.savefig(out_path, dpi=220)
    plt.close("all")

    if density_rows:
        density_df = pd.DataFrame(density_rows)
        density_csv = data_path.with_name(data_path.name.replace("_Data.csv", "_GaussianDensity.csv"))
        density_png = data_path.with_name(data_path.name.replace("_Data.csv", "_GaussianDensity.png"))
        density_df.to_csv(density_csv, index=False)
        fig_d, ax_d = plt.subplots(figsize=(8.6, 4.2))
        for cls in classes:
            condition = labels.get(cls, f"C{int(cls)}")
            sub = density_df[density_df["Class"] == cls]
            ax_d.plot(sub["TimeS"], sub["DensityHz"], color=colors.get(cls, "#4d4d4d"),
                      linewidth=2.1, label=f"{condition} n={trials_per_class[cls]}")
        ax_d.axvline(0, color="#b2182b", linestyle="--", linewidth=1.0)
        ax_d.set_title(f"Densidad gaussiana sigma=30 ms | {session}|{electrode} N{neuron}")
        ax_d.set_xlabel("Tiempo alineado al primer tap (s)")
        ax_d.set_ylabel("Densidad de espigas (Hz)")
        ax_d.set_xlim(plot_window)
        ax_d.set_ylim(bottom=0)
        ax_d.grid(True, alpha=0.22)
        ax_d.spines["top"].set_visible(False)
        ax_d.spines["right"].set_visible(False)
        ax_d.legend(fontsize="x-small", frameon=False)
        plt.tight_layout()
        plt.savefig(density_png, dpi=190)
        plt.close("all")
    return True


def main():
    year = os.environ.get("PIPELINE_SUMMARY_YEAR", "2026").strip()
    session_filter = os.environ.get("PIPELINE_SESSION_FILTER", "").strip()
    root = PROCESSED_ROOT / year
    data_files = sorted(root.glob(f"**/{OUTPUT_FOLDER}/Neuron_*_Data.csv"))
    if session_filter:
        data_files = [path for path in data_files if session_filter in str(path)]

    done = 0
    for path in data_files:
        if regenerate_one(path):
            done += 1
    print(f"Regenerated {done} raster/PSTH figures from existing CSVs.")


if __name__ == "__main__":
    main()
