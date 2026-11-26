#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline Híbrido: NEV/NS6 Spike Sorting & LFP Wavelet Analysis

"""

import os
import sys
from os.path import join, exists, isdir, basename, dirname
import shutil
import gc
import warnings

import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import savgol_filter, butter, sosfiltfilt, decimate
from scipy.interpolate import PchipInterpolator
from scipy.signal.windows import tukey
os.environ.setdefault("MPLCONFIGDIR", join("/tmp", "matplotlib"))
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import pywt
from umap import UMAP
import hdbscan

# --- rutas a datos librerias blackrock--- ES IMPORTANTE QUE ESTAS LIBRERIAS ESTEN EN LA MISMA CARPETA
lib_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'scripts'))
if lib_path not in sys.path:
    sys.path.append(lib_path)

try:
    from brpylib import NevFile, NsxFile
except ImportError:
    print("\n[ERROR CRÍTICO] Falta 'brpylib.py' en el directorio de librerías.\n")
    sys.exit()

# Configuración General
warnings.filterwarnings('ignore')
plt.switch_backend('Agg') 

# =============================================================================
# --- CONFIGURACIÓN PRINCIPAL ---
# =============================================================================

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW_ROOT = os.path.join(BASE_DIR, 'data')
PROCESSED_ROOT = os.path.join(BASE_DIR, 'data_processed')
OUTPUT_FOLDER = "Unsupervised_UMAP"
SESSION_FILTER = os.environ.get("PIPELINE_SESSION_FILTER", "").strip()
RUN_EXTRACT = os.environ.get("PIPELINE_RUN_EXTRACT", "1").strip() != "0"
RUN_LFP = os.environ.get("PIPELINE_RUN_LFP", "1").strip() != "0"
RUN_SORTING = os.environ.get("PIPELINE_RUN_SORTING", "1").strip() != "0"
TRIAL_SELECTION_MODE = os.environ.get("PIPELINE_TRIAL_SELECTION", "correct").strip().lower()
FORCE_EXTRACT = os.environ.get("PIPELINE_FORCE_EXTRACT", "0").strip() == "1"
ARCHIVE_STALE_OUTPUTS = os.environ.get("PIPELINE_ARCHIVE_STALE", "0").strip() == "1"
EXTRACTION_VERSION = "fixed_first_tap_window_v2"

# --- MODO DE PROCESAMIENTO ---
DATA_SOURCE = "NS6"  # Opciones: "NEV" o "NS6"
PROCESS_LFP = True   # Solo aplica si DATA_SOURCE es "NS6"

# Parámetros Generales
SAMPLING_RATE = 30000.0
ALIGN_EVENT = "First Tap"
CLASS_COL = "Class"
WINDOW_PRE_SECONDS = 4.0
POST_LAST_STIMULUS_SECONDS = 0.5
POST_LAST_TAP_SECONDS = 0.5
WINDOW_PLOT = [-WINDOW_PRE_SECONDS, 4.0]

# Parámetros NS6 Spike Detection
NS6_THRESHOLD_MULTIPLIER = 4.5
SPIKE_WINDOW_MS = (-0.5, 1.1)

# Parámetros LFP (Wavelets)
LFP_TARGET_FS = 1000
LFP_FREQ_RANGE = (5, 150)
LFP_N_FREQS = 80
LFP_WAVELET = 'cmor1.5-1.0'
LFP_TIME_WINDOW = (-4, 4) 

# Criterio Smart Filter (Spikes)
MIN_HZ_THRESHOLD = 2.0     
FILTER_WINDOW = [-4, 4] 
BIN_CHECK_SIZE = 0.5       
PSTH_WIN = 0.20   
PSTH_STEP = 0.05  
GAUSSIAN_DENSITY_SIGMA = 0.030
GAUSSIAN_DENSITY_STEP = 0.010
MIN_TRIALS_PER_CONDITION = 10
MIN_RASTER_DISPLAY_TRIALS = 24
TAP_EVENT_COLOR = "#ffffff"
TAP_EVENT_EDGE_COLOR = "#111111"
STIM_EVENT_COLOR = "#111111"
METRIC_TAP_WINDOW = (-0.75, 0.75)
METRIC_TAP_BIN = 0.05
EPOCH_LABELS = [
    "Basal pre-estimulo",
    "Estimulo a primer tap",
    "Respuesta tap 0-500ms",
    "Secuencia motora",
    "Post ultimo tap",
]
TRIAL_SELECTION_LABELS = {
    "correct": "ensayos correctos",
    "strict_correct": "ensayos correctos",
    "complete": "ensayos completos",
    "correct_or_complete": "ensayos correctos o completos",
    "tap_response": "ensayos con primer tap",
    "response": "ensayos con primer tap",
}

# Parámetros UMAP & HDBSCAN
# ⚠️ NOTA: Para Apple Silicon (M1/M2/M3/M4), n_jobs DEBE ser 1 para evitar conflictos LLVM
# Ver: apple_silicon_config.py para configuración automática por plataforma
UMAP_PARAMS = {
    'n_neighbors': 25, 'min_dist': 0.0, 'n_components': 2,
    'metric': 'manhattan', 'random_state': 42, 'low_memory': True,
    'n_jobs': 1  # Cambiar a -1 solo en Linux/Intel; 1 es OBLIGATORIO en Apple Silicon
}
HDBSCAN_PARAMS = {
    'min_cluster_size': 35, 'min_samples': 55,
    'cluster_selection_epsilon': 0.15, 'allow_single_cluster': False,
    'core_dist_n_jobs': 1  # Agregado para compatibilidad con Apple Silicon
}

# =============================================================================
# --- FUNCIONES DE PROCESAMIENTO DE SEÑALES ---
# =============================================================================

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = max(0.001, lowcut / nyq)
    high = min(0.999, highcut / nyq)
    try:
        sos = butter(order, [low, high], btype='band', output='sos')
        return sosfiltfilt(sos, data)
    except ValueError:
        return data

def detect_and_extract_spikes(filtered_signal, fs, threshold_multiplier=4.5, refractory_ms=1.5, window_ms=(-0.5, 1.1)):
    noise_estimate = np.median(np.abs(filtered_signal) / 0.6745)
    if noise_estimate == 0: return np.array([]), np.array([])
    threshold = -threshold_multiplier * noise_estimate

    crossings = np.where((filtered_signal[:-1] > threshold) & (filtered_signal[1:] <= threshold))[0]
    
    spike_times, waveforms = [], []
    refractory_samples = int(refractory_ms * fs / 1000)
    pre_samples = int(abs(window_ms[0]) * fs / 1000)
    post_samples = int(window_ms[1] * fs / 1000)
    last_spike_time = -refractory_samples

    for t in crossings:
        if t - last_spike_time < refractory_samples: continue
        search_window = slice(max(0, t - refractory_samples//2), min(len(filtered_signal), t + refractory_samples//2))
        
        if filtered_signal[search_window].size > 0:
            peak_time = search_window.start + np.argmin(filtered_signal[search_window])
            
            if peak_time - last_spike_time >= refractory_samples and filtered_signal[peak_time] <= threshold:
                start, end = peak_time - pre_samples, peak_time + post_samples
                if start >= 0 and end <= len(filtered_signal):
                    waveforms.append(filtered_signal[start:end])
                    spike_times.append(peak_time)
                    last_spike_time = peak_time

    return np.array(spike_times), np.array(waveforms, dtype=np.float32)

def spike_denoiser(spikes):
    return savgol_filter(spikes, 5, 3)

def spike_aligner(spikes, upsample_rate=8, alpha=0.35):
    n_sample_points = np.shape(spikes)[1]
    sample_points = np.arange(n_sample_points)
    dense_sample_points = np.arange(0, n_sample_points, 1 / upsample_rate)

    interpolator = PchipInterpolator(sample_points, spikes, axis=1)
    spikes_dense = interpolator(dense_sample_points)

    min_index = np.argmin(spikes_dense, axis=1)
    window = tukey(n_sample_points * upsample_rate, alpha=alpha)
    spikes_tukeyed = spikes_dense * window
    center = 12 * upsample_rate 

    spikes_aligned_dense = np.zeros_like(spikes_tukeyed)
    for count, row in enumerate(spikes_tukeyed):
        spikes_aligned_dense[count] = np.roll(row, -min_index[count] + center)
        
    downsample_points = np.arange(0, n_sample_points * upsample_rate, upsample_rate)
    return spikes_aligned_dense[:, downsample_points]

def calculate_cwt_tfr(lfp_data, fs, center_freqs, wavelet_name='cmor1.5-1.0'):
    scales = (pywt.central_frequency(wavelet_name) * fs) / center_freqs
    coefficients, frequencies = pywt.cwt(lfp_data, scales, wavelet_name, sampling_period=1.0/fs)
    power_matrix = np.abs(coefficients)**2
    return np.array(power_matrix, dtype=np.float32), frequencies

def calculate_causal_psth(spike_times, n_trials, t_start, t_end, win, step):
    if n_trials == 0: return np.array([]), np.array([])
    window_starts = np.arange(t_start, t_end - win + 1e-9, step)
    rates, plot_times = [], []
    total_seconds_norm = n_trials * win 
    spks = np.array(spike_times)
    for start in window_starts:
        end = start + win
        count = np.sum((spks >= start) & (spks < end))
        rates.append(count / total_seconds_norm)
        plot_times.append(start + win - step)
    return np.array(plot_times), np.array(rates)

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

def get_session_plot_window(psycho_df):
    if ALIGN_EVENT not in psycho_df.columns:
        return list(WINDOW_PLOT)
    rel_candidates = []
    for event_col in ("Last Tap", "Last Stimulus"):
        if event_col not in psycho_df.columns:
            continue
        rel = pd.to_numeric(psycho_df[event_col], errors="coerce") - pd.to_numeric(psycho_df[ALIGN_EVENT], errors="coerce")
        rel = rel.replace([np.inf, -np.inf], np.nan).dropna()
        if len(rel) > 0:
            rel_candidates.append(float(rel.max()))
    if rel_candidates:
        return [-WINDOW_PRE_SECONDS, max(WINDOW_PLOT[1], max(rel_candidates) + POST_LAST_TAP_SECONDS)]
    return list(WINDOW_PLOT)

def get_interest_filter_window(psycho_df, plot_window):
    if ALIGN_EVENT in psycho_df.columns and "First Stimulus" in psycho_df.columns:
        rel_first_stim = psycho_df["First Stimulus"] - psycho_df[ALIGN_EVENT]
        rel_first_stim = rel_first_stim.replace([np.inf, -np.inf], np.nan).dropna()
        rel_end_candidates = []
        for event_col in ("Last Tap", "Last Stimulus"):
            if event_col not in psycho_df.columns:
                continue
            rel = pd.to_numeric(psycho_df[event_col], errors="coerce") - pd.to_numeric(psycho_df[ALIGN_EVENT], errors="coerce")
            rel = rel.replace([np.inf, -np.inf], np.nan).dropna()
            if len(rel) > 0:
                rel_end_candidates.append(float(rel.max()))
        if len(rel_first_stim) > 0 and rel_end_candidates:
            start = max(plot_window[0], float(rel_first_stim.min()))
            end = min(plot_window[1], max(rel_end_candidates) + POST_LAST_TAP_SECONDS)
            if end > start:
                return [start, end]
    return list(plot_window)

def get_condition_color(condition):
    condition = str(condition)
    condition_upper = condition.upper()
    condition_colors = {
        "PSC_550": "#0072b2",
        "PSC_850": "#8f3f97",
        "RIU_550": "#009e73",
        "RIU_850": "#d55e00",
    }
    for key, color in condition_colors.items():
        if key in condition_upper:
            return color
    return "#4d4d4d"

def safe_label(value):
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))

def build_class_style_maps(df_export):
    if "Condition" in df_export.columns:
        class_label_map = df_export.groupby(CLASS_COL)["Condition"].first().to_dict()
    else:
        class_label_map = {cls: f"C{int(cls)}" for cls in sorted(df_export[CLASS_COL].dropna().unique())}
    class_color_map = {cls: get_condition_color(label) for cls, label in class_label_map.items()}
    return class_label_map, class_color_map

def numeric_flag(df, col):
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float) == 1

def normalize_trial_selection_mode(mode=None):
    mode = (mode or TRIAL_SELECTION_MODE or "correct").strip().lower()
    aliases = {
        "strict": "correct",
        "strict_correct": "correct",
        "tap": "tap_response",
        "response": "tap_response",
        "complete_or_correct": "correct_or_complete",
    }
    return aliases.get(mode, mode)

def trial_selection_label(mode=None):
    mode = normalize_trial_selection_mode(mode)
    return TRIAL_SELECTION_LABELS.get(mode, mode)

def annotate_trial_selection(psycho_df, mode=None):
    mode = normalize_trial_selection_mode(mode)
    df = psycho_df.copy()
    correct_col = "Hits" if "Hits" in df.columns else "correct" if "correct" in df.columns else None
    df["StrictCorrect"] = numeric_flag(df, correct_col) if correct_col else False
    df["CompleteTrial"] = numeric_flag(df, "complete")
    df["HasAlignEvent"] = df[ALIGN_EVENT].notna() if ALIGN_EVENT in df.columns else False

    if mode == "correct":
        selected = df["StrictCorrect"] & df["HasAlignEvent"]
    elif mode == "complete":
        selected = df["CompleteTrial"] & df["HasAlignEvent"]
    elif mode == "correct_or_complete":
        selected = (df["StrictCorrect"] | df["CompleteTrial"]) & df["HasAlignEvent"]
    elif mode == "tap_response":
        selected = df["HasAlignEvent"]
    else:
        print(f"    [!] PIPELINE_TRIAL_SELECTION={mode} no reconocido; usando correct")
        mode = "correct"
        selected = df["StrictCorrect"] & df["HasAlignEvent"]

    df["AnalysisTrial"] = selected
    df["TrialSelectionMode"] = mode
    df["TrialOutcome"] = "not_selected"
    df.loc[df["HasAlignEvent"], "TrialOutcome"] = "tap_response"
    df.loc[df["CompleteTrial"] & df["HasAlignEvent"], "TrialOutcome"] = "complete"
    df.loc[df["StrictCorrect"] & df["HasAlignEvent"], "TrialOutcome"] = "correct"
    return df

def select_trials_for_rasters(psycho_df, mode=None):
    df = annotate_trial_selection(psycho_df, mode=mode)
    return df[df["AnalysisTrial"]].copy()

def filter_correct_trials(psycho_df):
    return select_trials_for_rasters(psycho_df, mode="correct")

def session_matches_filter(session):
    if not SESSION_FILTER:
        return True
    filters = [item.strip() for item in SESSION_FILTER.split(",") if item.strip()]
    session_parts = session.split(os.sep)
    return any(item == session or item in session_parts or item == basename(session) for item in filters)

def iter_raw_sessions(raw_root):
    for root, _, files in os.walk(raw_root):
        lower_files = [f.lower() for f in files]
        has_mat = any(f.endswith('.mat') for f in lower_files)
        has_blackrock = any(f.endswith('.ns6') or f.endswith('.nev') for f in lower_files)
        if has_mat and has_blackrock:
            rel_session = os.path.relpath(root, raw_root)
            if session_matches_filter(rel_session):
                yield rel_session, root

def iter_processed_sessions(processed_root):
    for root, _, files in os.walk(processed_root):
        if "psychometrics.csv" in files:
            rel_session = os.path.relpath(root, processed_root)
            if session_matches_filter(rel_session):
                yield rel_session, root

def unwrap_mat_value(value):
    while isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
        value = value.item()
    return value

def mat_field(main_psy, field, trial_idx):
    if field not in main_psy.dtype.names:
        return np.array([])
    return unwrap_mat_value(main_psy[field][trial_idx])

def mat_float_array(main_psy, field, trial_idx):
    value = unwrap_mat_value(mat_field(main_psy, field, trial_idx))
    arr = np.asarray(value)
    if arr.size == 0:
        return np.array([], dtype=float)
    try:
        return arr.astype(float).ravel()
    except (TypeError, ValueError):
        return np.array([], dtype=float)

def mat_scalar_float(main_psy, field, trial_idx):
    arr = mat_float_array(main_psy, field, trial_idx)
    return float(arr[0]) if arr.size else np.nan

def mat_text(main_psy, field, trial_idx):
    value = unwrap_mat_value(mat_field(main_psy, field, trial_idx))
    arr = np.asarray(value)
    if arr.size == 0:
        return ""
    item = arr.ravel()[0]
    if isinstance(item, bytes):
        return item.decode("utf-8", errors="ignore")
    return str(item)

def format_time_list(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return ";".join(f"{v:.6f}" for v in values)

def add_event_columns(rows, source_key, prefix):
    max_len = max((len(row[source_key]) for row in rows), default=0)
    for row in rows:
        values = row.pop(source_key)
        row[f"{prefix}Times"] = format_time_list(values)
        row[f"{prefix}Count"] = len(values)
        for idx in range(max_len):
            row[f"{prefix}_{idx + 1}"] = float(values[idx]) if idx < len(values) else np.nan

def build_psychometrics(main_psy, session_label, mat_file, ns6_file, nev_file, ns6_path):
    rows = []
    ns6_size = os.path.getsize(ns6_path) if ns6_path and exists(ns6_path) else np.nan
    for trial_idx in range(len(main_psy)):
        task = mat_text(main_psy, "task", trial_idx)
        target_interval = mat_scalar_float(main_psy, "target_interval", trial_idx)
        stimulus_times = mat_float_array(main_psy, "stimulus_times", trial_idx)
        tap_times = mat_float_array(main_psy, "tap_times", trial_idx)
        produced_intervals = mat_float_array(main_psy, "produced_intervals", trial_idx)
        asynchrony = mat_float_array(main_psy, "asynchrony", trial_idx)
        constant_error = mat_float_array(main_psy, "constant_error", trial_idx)

        if np.isfinite(target_interval):
            exact_condition = f"{task}_{int(round(target_interval * 1000))}"
            nominal_target = min((0.55, 0.85), key=lambda x: abs(target_interval - x))
            nominal_target_ms = int(round(nominal_target * 1000))
            condition = f"{task}_{nominal_target_ms}"
        else:
            exact_condition = task
            nominal_target_ms = np.nan
            condition = task

        rows.append({
            "Session": session_label,
            "Mat_File": mat_file,
            "NS6_File": ns6_file,
            "NEV_File": nev_file,
            "NS6_Size_Bytes": ns6_size,
            "Trial": trial_idx + 1,
            "task": task,
            "Task": task,
            "target_interval": target_interval,
            "TargetInterval": target_interval,
            "NominalTargetMs": nominal_target_ms,
            "Condition": condition,
            "ExactCondition": exact_condition,
            "Hits": mat_scalar_float(main_psy, "correct", trial_idx),
            "correct": mat_scalar_float(main_psy, "correct", trial_idx),
            "yellowsquare_onset": mat_scalar_float(main_psy, "yellowsquare_onset", trial_idx),
            "First Stimulus": float(stimulus_times[0]) if stimulus_times.size else np.nan,
            "Last Stimulus": float(stimulus_times[-1]) if stimulus_times.size else np.nan,
            "First Tap": float(tap_times[0]) if tap_times.size else np.nan,
            "Last Tap": float(tap_times[-1]) if tap_times.size else np.nan,
            "trial_end": mat_scalar_float(main_psy, "trial_end", trial_idx),
            "complete": mat_scalar_float(main_psy, "complete", trial_idx),
            "_stimulus_times": stimulus_times,
            "_tap_times": tap_times,
            "ProducedIntervals": format_time_list(produced_intervals),
            "Asynchrony": format_time_list(asynchrony),
            "ConstantError": format_time_list(constant_error),
        })

    add_event_columns(rows, "_stimulus_times", "Stimulus")
    add_event_columns(rows, "_tap_times", "Tap")
    df_psy = pd.DataFrame(rows)
    conditions = sorted([c for c in df_psy["Condition"].dropna().unique() if c != ""])
    class_map = {condition: idx + 1 for idx, condition in enumerate(conditions)}
    df_psy["Class"] = df_psy["Condition"].map(class_map).fillna(0).astype(int)
    return df_psy

def build_trial_assignment_bounds(df_psy, legacy_intervals_samples):
    starts = []
    ends = []
    n_trials = len(df_psy)
    for trial_idx, (_, row) in enumerate(df_psy.iterrows()):
        legacy_start = legacy_intervals_samples[trial_idx] / SAMPLING_RATE if trial_idx < len(legacy_intervals_samples) else 0.0
        legacy_end = legacy_intervals_samples[trial_idx + 1] / SAMPLING_RATE if trial_idx + 1 < len(legacy_intervals_samples) else legacy_start
        first_tap = pd.to_numeric(row.get("First Tap", np.nan), errors="coerce")
        last_tap = pd.to_numeric(row.get("Last Tap", np.nan), errors="coerce")
        last_stim = pd.to_numeric(row.get("Last Stimulus", np.nan), errors="coerce")

        if np.isfinite(first_tap):
            start_s = max(0.0, float(first_tap) - WINDOW_PRE_SECONDS)
            end_candidates = [legacy_end]
            if np.isfinite(last_tap):
                end_candidates.append(float(last_tap) + POST_LAST_TAP_SECONDS)
            if np.isfinite(last_stim):
                end_candidates.append(float(last_stim) + POST_LAST_STIMULUS_SECONDS)
            end_s = max(end_candidates)
        else:
            start_s = max(0.0, legacy_start)
            end_s = legacy_end

        starts.append(start_s)
        ends.append(max(end_s, start_s))

    # Keep each spike assigned to a single trial. Rare overlaps are resolved by
    # preserving the previous trial's post-response window and trimming the next baseline.
    for idx in range(1, n_trials):
        if starts[idx] < ends[idx - 1]:
            starts[idx] = ends[idx - 1]
            if ends[idx] < starts[idx]:
                ends[idx] = starts[idx]

    return np.asarray(starts) * SAMPLING_RATE, np.asarray(ends) * SAMPLING_RATE

def build_trial_extraction_windows(df_psy, legacy_intervals_samples, plot_window=None):
    plot_window = list(WINDOW_PLOT if plot_window is None else plot_window)
    starts = []
    ends = []
    trial_ids = []
    for trial_idx, (_, row) in enumerate(df_psy.iterrows()):
        legacy_start = legacy_intervals_samples[trial_idx] / SAMPLING_RATE if trial_idx < len(legacy_intervals_samples) else 0.0
        legacy_end = legacy_intervals_samples[trial_idx + 1] / SAMPLING_RATE if trial_idx + 1 < len(legacy_intervals_samples) else legacy_start
        first_tap = pd.to_numeric(row.get("First Tap", np.nan), errors="coerce")
        if np.isfinite(first_tap):
            start_s = max(0.0, float(first_tap) + plot_window[0])
            end_s = max(start_s, float(first_tap) + plot_window[1])
        else:
            start_s = max(0.0, legacy_start)
            end_s = legacy_end
        starts.append(start_s)
        ends.append(end_s)
        trial_ids.append(int(row.get("Trial", trial_idx + 1)))
    return (
        np.asarray(starts) * SAMPLING_RATE,
        np.asarray(ends) * SAMPLING_RATE,
        np.asarray(trial_ids, dtype=int),
    )

def mask_spikes_in_windows(spike_times, starts, ends):
    valid = np.zeros(len(spike_times), dtype=bool)
    for start, end in zip(starts, ends):
        valid |= (spike_times >= start) & (spike_times < end)
    return valid

def assign_spikes_to_first_window(spike_times, starts, ends, trial_ids):
    strial = np.zeros(len(spike_times), dtype=int)
    for start, end, trial_id in zip(starts, ends, trial_ids):
        mask = (strial == 0) & (spike_times >= start) & (spike_times < end)
        strial[mask] = int(trial_id)
    return strial

def event_times_from_row(row, prefix, align_time, plot_window):
    times = []
    idx = 1
    while f"{prefix}_{idx}" in row.index:
        val = row.get(f"{prefix}_{idx}", np.nan)
        if pd.notna(val) and pd.notna(align_time):
            rel = float(val) - float(align_time)
            if plot_window[0] <= rel <= plot_window[1]:
                times.append(rel)
        idx += 1
    return times

def relative_spikes_by_trial(spk_times, psycho_df, plot_window):
    trial_spikes = {}
    all_rel = []
    for i, row in psycho_df.iterrows():
        t_zero = pd.to_numeric(row.get(ALIGN_EVENT, np.nan), errors="coerce")
        if not np.isfinite(t_zero):
            trial_spikes[i] = []
            continue
        start = float(t_zero) + plot_window[0]
        end = float(t_zero) + plot_window[1]
        mask = (spk_times >= start) & (spk_times <= end)
        rel = spk_times[mask] - float(t_zero)
        rel_list = rel.tolist()
        trial_spikes[i] = rel_list
        if rel.size:
            all_rel.extend(rel_list)
    return trial_spikes, np.asarray(all_rel, dtype=float)

def overlap_segments_by_trial(psycho_df, plot_window):
    windows = []
    for i, row in psycho_df.iterrows():
        t_zero = pd.to_numeric(row.get(ALIGN_EVENT, np.nan), errors="coerce")
        if np.isfinite(t_zero):
            windows.append((i, float(t_zero), float(t_zero) + plot_window[0], float(t_zero) + plot_window[1]))
    segments = {i: [] for i, _, _, _ in windows}
    for idx, t_zero, start, end in windows:
        for other_idx, _, other_start, other_end in windows:
            if other_idx == idx:
                continue
            overlap_start = max(start, other_start)
            overlap_end = min(end, other_end)
            if overlap_end > overlap_start:
                segments[idx].append((overlap_start - t_zero, overlap_end - t_zero))
    return segments

def relative_event_time(row, event_col):
    if event_col not in row.index or ALIGN_EVENT not in row.index:
        return np.nan
    event_time = row.get(event_col, np.nan)
    align_time = row.get(ALIGN_EVENT, np.nan)
    if pd.isna(event_time) or pd.isna(align_time):
        return np.nan
    return float(event_time) - float(align_time)

def finite_number(value):
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False

def trial_epoch_windows(row, plot_window):
    first_stim = relative_event_time(row, "First Stimulus")
    last_stim = relative_event_time(row, "Last Stimulus")
    last_tap = relative_event_time(row, "Last Tap")
    windows = []

    if finite_number(first_stim):
        windows.append(("Basal pre-estimulo", plot_window[0], min(float(first_stim), -0.001)))
        windows.append(("Estimulo a primer tap", max(float(first_stim), plot_window[0]), min(0.0, plot_window[1])))
    else:
        windows.append(("Basal pre-estimulo", plot_window[0], min(0.0, plot_window[1])))

    windows.append(("Respuesta tap 0-500ms", max(0.0, plot_window[0]), min(0.5, plot_window[1])))

    motor_end = 0.5
    if finite_number(last_tap):
        motor_end = max(float(last_tap), 0.25)
    windows.append(("Secuencia motora", max(0.0, plot_window[0]), min(motor_end, plot_window[1])))

    if finite_number(last_tap):
        post_start = max(float(last_tap), plot_window[0])
        windows.append(("Post ultimo tap", post_start, min(post_start + POST_LAST_TAP_SECONDS, plot_window[1])))
    elif finite_number(last_stim):
        post_start = max(float(last_stim), plot_window[0])
        windows.append(("Post ultimo tap", post_start, min(post_start + POST_LAST_TAP_SECONDS, plot_window[1])))

    return [(label, start, end) for label, start, end in windows if np.isfinite(start) and np.isfinite(end) and end > start]

def sem_or_nan(values):
    values = pd.to_numeric(values, errors="coerce").dropna()
    if len(values) <= 1:
        return np.nan
    return float(values.std(ddof=1) / np.sqrt(len(values)))

def smooth_rate(rate):
    rate = np.asarray(rate, dtype=float)
    if rate.size < 5:
        return rate
    window = min(7, rate.size if rate.size % 2 == 1 else rate.size - 1)
    if window < 5:
        return rate
    return savgol_filter(rate, window_length=window, polyorder=2, mode="interp")

def generate_neuron_metrics(neuron_id, df_export, trial_spikes_by_index, output_dir,
                            class_label_map, class_color_map, condition_counts, plot_window):
    metric_rows = []
    tap_spikes_by_class = {}
    tap_counts_by_class = {}

    for i, row in df_export.iterrows():
        if pd.isna(row.get(ALIGN_EVENT, np.nan)):
            continue
        class_val = row.get(CLASS_COL, 0)
        condition = class_label_map.get(class_val, str(row.get("Condition", f"C{int(class_val)}")))
        trial_id = int(row.get("Trial", i + 1))
        spikes = np.asarray(trial_spikes_by_index.get(i, []), dtype=float)

        for epoch_label, start, end in trial_epoch_windows(row, plot_window):
            duration = float(end - start)
            if duration <= 0:
                continue
            count = int(np.sum((spikes >= start) & (spikes < end)))
            metric_rows.append({
                "Neuron": neuron_id,
                "Trial": trial_id,
                "Trial_Original_Idx": i,
                "Class": class_val,
                "Condition": condition,
                "StrictCorrect": bool(row.get("StrictCorrect", False)),
                "CompleteTrial": bool(row.get("CompleteTrial", False)),
                "TrialOutcome": row.get("TrialOutcome", ""),
                "TrialSelectionMode": row.get("TrialSelectionMode", normalize_trial_selection_mode()),
                "Epoch": epoch_label,
                "EpochStartRelS": start,
                "EpochEndRelS": end,
                "EpochDurationS": duration,
                "SpikeCount": count,
                "FiringRateHz": count / duration,
            })

        tap_idx = 1
        while f"Tap_{tap_idx}" in row.index:
            tap_abs = row.get(f"Tap_{tap_idx}", np.nan)
            t_zero = row.get(ALIGN_EVENT, np.nan)
            if pd.notna(tap_abs) and pd.notna(t_zero):
                tap_rel = float(tap_abs) - float(t_zero)
                if plot_window[0] <= tap_rel <= plot_window[1]:
                    aligned_spikes = spikes - tap_rel
                    aligned_spikes = aligned_spikes[
                        (aligned_spikes >= METRIC_TAP_WINDOW[0]) &
                        (aligned_spikes <= METRIC_TAP_WINDOW[1])
                    ]
                    tap_spikes_by_class.setdefault(class_val, []).extend(aligned_spikes.tolist())
                    tap_counts_by_class[class_val] = tap_counts_by_class.get(class_val, 0) + 1
            tap_idx += 1

    if not metric_rows:
        return

    metrics_df = pd.DataFrame(metric_rows)
    metrics_path = join(output_dir, f"Neuron_{neuron_id}_EpochMetrics.csv")
    metrics_df.to_csv(metrics_path, index=False)

    summary_df = (
        metrics_df.groupby(["Class", "Condition", "Epoch"], sort=False)
        .agg(
            n_trials=("Trial", "nunique"),
            mean_hz=("FiringRateHz", "mean"),
            sem_hz=("FiringRateHz", sem_or_nan),
            median_hz=("FiringRateHz", "median"),
            mean_spike_count=("SpikeCount", "mean"),
        )
        .reset_index()
    )
    summary_df["status"] = np.where(
        summary_df["n_trials"] >= MIN_TRIALS_PER_CONDITION,
        "OK",
        f"LOW_N_LT_{MIN_TRIALS_PER_CONDITION}",
    )
    summary_df.to_csv(join(output_dir, f"Neuron_{neuron_id}_EpochMetricsSummary.csv"), index=False)

    psth_rows = []
    for class_val, aligned_spikes in tap_spikes_by_class.items():
        n_taps = tap_counts_by_class.get(class_val, 0)
        if n_taps <= 0:
            continue
        centers, smooth_rates = calculate_gaussian_density(
            np.asarray(aligned_spikes, dtype=float), n_taps,
            METRIC_TAP_WINDOW[0], METRIC_TAP_WINDOW[1],
            sigma=GAUSSIAN_DENSITY_SIGMA, step=GAUSSIAN_DENSITY_STEP,
        )
        condition = class_label_map.get(class_val, f"C{int(class_val)}")
        for t, smooth in zip(centers, smooth_rates):
            psth_rows.append({
                "Neuron": neuron_id,
                "Class": class_val,
                "Condition": condition,
                "TapAlignedTimeS": t,
                "RateHz": smooth,
                "SmoothedRateHz": smooth,
                "n_taps": n_taps,
                "KernelSigmaS": GAUSSIAN_DENSITY_SIGMA,
            })
    psth_df = pd.DataFrame(psth_rows)
    if len(psth_df) > 0:
        psth_df.to_csv(join(output_dir, f"Neuron_{neuron_id}_TapAlignedPSTH.csv"), index=False)

    fig, (ax_rate, ax_tap) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
    epoch_order = [label for label in EPOCH_LABELS if label in set(summary_df["Epoch"])]
    classes_to_plot = [c for c in sorted(metrics_df["Class"].dropna().unique()) if c in class_label_map]
    x = np.arange(len(epoch_order))
    bar_width = min(0.18, 0.74 / max(1, len(classes_to_plot)))

    for idx_class, class_val in enumerate(classes_to_plot):
        condition = class_label_map.get(class_val, f"C{int(class_val)}")
        color = class_color_map.get(class_val, "#4d4d4d")
        offset = (idx_class - (len(classes_to_plot) - 1) / 2) * bar_width
        class_summary = summary_df[summary_df["Class"] == class_val].set_index("Epoch")
        means = [class_summary.loc[e, "mean_hz"] if e in class_summary.index else np.nan for e in epoch_order]
        sems = [class_summary.loc[e, "sem_hz"] if e in class_summary.index else np.nan for e in epoch_order]
        ax_rate.bar(x + offset, means, width=bar_width * 0.92, color=color, alpha=0.82,
                    edgecolor="#222222", linewidth=0.45, label=condition, zorder=2)
        ax_rate.errorbar(x + offset, means, yerr=sems, color="#222222", linestyle="None",
                         linewidth=0.7, capsize=2.2, zorder=3)
        for idx_epoch, epoch_label in enumerate(epoch_order):
            trial_values = metrics_df[
                (metrics_df["Class"] == class_val) &
                (metrics_df["Epoch"] == epoch_label)
            ]["FiringRateHz"].to_numpy(dtype=float)
            if trial_values.size == 0:
                continue
            jitter = np.linspace(-bar_width * 0.20, bar_width * 0.20, trial_values.size)
            ax_rate.scatter(np.full(trial_values.size, x[idx_epoch] + offset) + jitter,
                            trial_values, s=11, facecolors="white", edgecolors=color,
                            linewidths=0.65, alpha=0.72, zorder=4)

    ax_rate.set_xticks(x)
    ax_rate.set_xticklabels(epoch_order, rotation=24, ha="right")
    ax_rate.set_ylabel("Tasa de disparo (Hz)")
    ax_rate.set_title("Actividad por epoca del ensayo")
    ax_rate.grid(axis="y", alpha=0.22, zorder=0)
    ax_rate.spines["top"].set_visible(False)
    ax_rate.spines["right"].set_visible(False)
    ax_rate.legend(fontsize="x-small", frameon=False, loc="upper left")

    if len(psth_df) > 0:
        for class_val in classes_to_plot:
            class_psth = psth_df[psth_df["Class"] == class_val]
            if len(class_psth) == 0:
                continue
            condition = class_label_map.get(class_val, f"C{int(class_val)}")
            color = class_color_map.get(class_val, "#4d4d4d")
            n_taps = int(class_psth["n_taps"].max())
            ax_tap.plot(class_psth["TapAlignedTimeS"], class_psth["SmoothedRateHz"],
                        color=color, linewidth=2.0, label=f"{condition} (taps={n_taps})")
            ax_tap.plot(class_psth["TapAlignedTimeS"], class_psth["RateHz"],
                        color=color, linewidth=0.7, alpha=0.22)

    ax_tap.axvline(0, color="#111111", linestyle="--", linewidth=1.0)
    ax_tap.set_xlim(METRIC_TAP_WINDOW)
    ax_tap.set_xlabel("Tiempo alineado a cada tap (s)")
    ax_tap.set_ylabel("Tasa de disparo (Hz)")
    ax_tap.set_title("PSTH alineado a taps")
    ax_tap.grid(True, alpha=0.22)
    ax_tap.spines["top"].set_visible(False)
    ax_tap.spines["right"].set_visible(False)
    ax_tap.legend(fontsize="x-small", frameon=False, loc="upper right")

    low_n_conditions = condition_counts.loc[condition_counts["status"] != "OK", "Condition"].astype(str).tolist()
    if low_n_conditions:
        selection_mode = str(metrics_df["TrialSelectionMode"].iloc[0]) if "TrialSelectionMode" in metrics_df.columns else normalize_trial_selection_mode()
        fig.text(0.012, 0.01, f"Nota: grupos con <{MIN_TRIALS_PER_CONDITION} {trial_selection_label(selection_mode)}: {', '.join(low_n_conditions)}",
                 fontsize=8, color="#555555", ha="left")

    fig.suptitle(f"Neurona {neuron_id} | metricas de respuesta y produccion motora", fontsize=12)
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    plt.savefig(join(output_dir, f"Neuron_{neuron_id}_ActivityMetrics.png"), dpi=220)
    plt.close("all")

def generate_neuron_output(neuron_id, spk_times, spk_trials, psycho_df, output_dir, info_txt, plot_window=None):
    if "AnalysisTrial" in psycho_df.columns:
        df_export = psycho_df[psycho_df["AnalysisTrial"]].copy()
    else:
        df_export = select_trials_for_rasters(psycho_df)
    if len(df_export) == 0:
        return
    if 'Trial' in df_export.columns:
        df_export['Trial'] = df_export['Trial'].astype(int)
    plot_window = get_session_plot_window(df_export) if plot_window is None else list(plot_window)
    
    spikes_for_csv, raster_data = [], []
    trial_spikes_by_index = {}
    spikes_by_class, trials_per_class = {}, {}
    event_data = []
    event_times_by_name = {"Stimulus": {}, "Tap": {}}

    unique_classes = sorted(df_export[CLASS_COL].unique())
    class_label_map, class_color_map = build_class_style_maps(df_export)
    group_cols = [CLASS_COL, "Condition"] if "Condition" in df_export.columns else [CLASS_COL]
    condition_counts = (
        df_export.groupby(group_cols, dropna=False)
        .agg(
            n_selected_trials=("Trial", "nunique"),
            n_strict_correct=("StrictCorrect", "sum"),
            n_complete_trials=("CompleteTrial", "sum"),
            n_with_first_tap=("HasAlignEvent", "sum"),
        )
        .reset_index()
    )
    if "Condition" not in condition_counts.columns:
        condition_counts["Condition"] = condition_counts[CLASS_COL].map(class_label_map)
    condition_counts["n_correct_trials"] = condition_counts["n_strict_correct"]
    condition_counts["status"] = np.where(
        condition_counts["n_selected_trials"] >= MIN_TRIALS_PER_CONDITION,
        "OK",
        f"LOW_N_LT_{MIN_TRIALS_PER_CONDITION}",
    )
    selection_mode = str(df_export["TrialSelectionMode"].iloc[0]) if "TrialSelectionMode" in df_export.columns else normalize_trial_selection_mode()
    condition_counts["trial_selection_mode"] = selection_mode
    condition_counts.to_csv(join(output_dir, f"Neuron_{neuron_id}_ConditionSummary.csv"), index=False)
    for c in unique_classes:
        spikes_by_class[c] = []
        trials_per_class[c] = 0

    for i, row in df_export.iterrows():
        t_zero = row.get(ALIGN_EVENT, np.nan)
        class_val = row.get(CLASS_COL, 0)
        
        if not pd.isna(t_zero):
            trials_per_class[class_val] += 1
            for event_name, prefix in (("Stimulus", "Stimulus"), ("Tap", "Tap")):
                rel_events = event_times_from_row(row, prefix, t_zero, plot_window)
                for event_idx, event_t in enumerate(rel_events, start=1):
                    event_times_by_name[event_name].setdefault(event_idx, []).append(event_t)
                    event_data.append({
                        'Time': event_t,
                        'Trial_Original_Idx': i,
                        'Class': class_val,
                        'Event': event_name,
                    })

            start = float(t_zero) + plot_window[0]
            end = float(t_zero) + plot_window[1]
            valid_ts = spk_times[(spk_times >= start) & (spk_times <= end)] - float(t_zero)
            valid_ts_list = valid_ts.tolist()
            spikes_for_csv.append(valid_ts_list)
            trial_spikes_by_index[i] = valid_ts_list
            if len(valid_ts) > 0:
                spikes_by_class[class_val].extend(valid_ts)
                for t in valid_ts:
                    raster_data.append({'Time': t, 'Trial_Original_Idx': i, 'Class': class_val})
        else:
            spikes_for_csv.append([])
            trial_spikes_by_index[i] = []

    max_spikes = max([len(x) for x in spikes_for_csv]) if spikes_for_csv else 0
    cols_spikes = [f"Spike_{k+1}" for k in range(max_spikes)]
    df_spikes_only = pd.DataFrame(spikes_for_csv, index=df_export.index, columns=cols_spikes)
    pd.concat([df_export, df_spikes_only], axis=1).to_csv(join(output_dir, f"Neuron_{neuron_id}_Data.csv"), index=False)

    generate_neuron_metrics(
        neuron_id, df_export, trial_spikes_by_index, output_dir,
        class_label_map, class_color_map, condition_counts, plot_window
    )

    if not raster_data: return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 11), sharex=True, gridspec_kw={'height_ratios': [2, 1.2]})

    meta_cols = [CLASS_COL]
    for optional_col in ("Task", "NominalTargetMs", "Condition"):
        if optional_col in df_export.columns:
            meta_cols.append(optional_col)
    df_meta = df_export[meta_cols].copy()
    df_meta['Orig_Idx'] = df_meta.index
    sort_cols = [col for col in ("Task", "NominalTargetMs", CLASS_COL, "Orig_Idx") if col in df_meta.columns]
    df_sorted = df_meta.sort_values(by=sort_cols, ascending=[True] * len(sort_cols)).reset_index(drop=True)
    display_rows = max(len(df_sorted), MIN_RASTER_DISPLAY_TRIALS)
    y_offset = max(0.0, (display_rows - len(df_sorted)) / 2.0)
    df_sorted["Plot_Y"] = np.arange(len(df_sorted), dtype=float) + y_offset
    trial_map_y = {row['Orig_Idx']: row["Plot_Y"] for _, row in df_sorted.iterrows()}
    
    df_raster = pd.DataFrame(raster_data)
    df_raster['Plot_Y'] = df_raster['Trial_Original_Idx'].map(trial_map_y)
    df_raster['Color'] = df_raster['Class'].map(class_color_map).fillna("#4d4d4d")
    
    ax1.hlines(df_sorted["Plot_Y"], plot_window[0], plot_window[1], color="#e8e8e8", linewidth=0.35, alpha=0.7, zorder=0)
    overlap_segments = overlap_segments_by_trial(df_export, plot_window)
    for orig_idx, segments in overlap_segments.items():
        if orig_idx not in trial_map_y:
            continue
        y_val = trial_map_y[orig_idx]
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
        grouped_conditions = df_sorted.reset_index().groupby("Condition", sort=False)
        for _, block in grouped_conditions:
            y0 = block["Plot_Y"].min() - 0.5
            y1 = block["Plot_Y"].max() + 0.5
            cls = block[CLASS_COL].iloc[0]
            color = class_color_map.get(cls, "#4d4d4d")
            ax1.axhspan(y0, y1, color=color, alpha=0.045, zorder=-1)

    ax1.vlines(df_raster['Time'], df_raster['Plot_Y'] - 0.25, df_raster['Plot_Y'] + 0.25,
               colors=df_raster['Color'], linewidth=0.58, alpha=0.93, zorder=3)
    if event_data:
        df_events = pd.DataFrame(event_data)
        df_events['Plot_Y'] = df_events['Trial_Original_Idx'].map(trial_map_y)
        stim_events = df_events[df_events['Event'] == 'Stimulus']
        tap_events = df_events[df_events['Event'] == 'Tap']
        if len(stim_events) > 0:
            ax1.scatter(stim_events['Time'], stim_events['Plot_Y'] + 0.33,
                        marker='s', s=10, facecolors=STIM_EVENT_COLOR,
                        edgecolors='none', linewidths=0, alpha=0.78, zorder=5)
        if len(tap_events) > 0:
            ax1.scatter(tap_events['Time'], tap_events['Plot_Y'] - 0.32, facecolors=TAP_EVENT_COLOR, edgecolors=TAP_EVENT_EDGE_COLOR,
                        s=22, marker='D', alpha=0.98, linewidths=0.75, zorder=5)

    if "Condition" in df_sorted.columns:
        condition_changes = df_sorted["Condition"].ne(df_sorted["Condition"].shift()).fillna(False)
        for y_line in condition_changes[condition_changes].index:
            if y_line > 0:
                ax1.axhline(df_sorted.loc[y_line, "Plot_Y"] - 0.5, color='#8a8a8a', linestyle=':', linewidth=0.8, alpha=0.55)
        summary_by_condition = condition_counts.set_index("Condition")
        for condition, block in df_sorted.reset_index().groupby("Condition", sort=False):
            cls = block[CLASS_COL].iloc[0]
            color = class_color_map.get(cls, "#4d4d4d")
            y_mid = (block["Plot_Y"].min() + block["Plot_Y"].max()) / 2
            if condition in summary_by_condition.index:
                row_summary = summary_by_condition.loc[condition]
                if isinstance(row_summary, pd.DataFrame):
                    row_summary = row_summary.iloc[0]
                n_trials = int(row_summary["n_selected_trials"])
                n_correct = int(row_summary.get("n_strict_correct", row_summary.get("n_correct_trials", n_trials)))
                status = str(row_summary["status"])
            else:
                n_trials = len(block)
                n_correct = n_trials
                status = "OK" if n_trials >= MIN_TRIALS_PER_CONDITION else f"LOW_N_LT_{MIN_TRIALS_PER_CONDITION}"
            label = f"{condition}  n={n_trials}"
            if n_correct != n_trials:
                label += f"  c={n_correct}"
            if status != "OK":
                label += "  (<10)"
            ax1.text(plot_window[0] + 0.015 * (plot_window[1] - plot_window[0]), y_mid, label,
                     color=color, va="center", ha="left", fontsize=7.8, fontweight="bold",
                     bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.4},
                     clip_on=True, zorder=6)
    if "Task" in df_sorted.columns:
        task_changes = df_sorted["Task"].ne(df_sorted["Task"].shift()).fillna(False)
        for y_line in task_changes[task_changes].index:
            if y_line > 0:
                ax1.axhline(df_sorted.loc[y_line, "Plot_Y"] - 0.5, color='#333333', linestyle='-', linewidth=1.0, alpha=0.65)

    ax1.set_ylabel('Ensayos ordenados por condicion')
    ax1.set_title(f"Neurona {neuron_id} | {info_txt} | {trial_selection_label(selection_mode)} n={len(df_sorted)}")
    ax1.axvline(0, color='#b2182b', linestyle='--', linewidth=1)
    ax1.set_xlim(plot_window)
    ax1.set_ylim(-0.8, display_rows - 0.2)
    event_handles = [
        Line2D([0], [0], marker='s', color=STIM_EVENT_COLOR, markerfacecolor=STIM_EVENT_COLOR, markeredgecolor=STIM_EVENT_COLOR,
               linestyle='None', label='Estímulo', markersize=5),
        Line2D([0], [0], marker='D', color=TAP_EVENT_EDGE_COLOR, markerfacecolor=TAP_EVENT_COLOR, linestyle='None', label='Tap', markersize=5),
    ]
    ax1.legend(handles=event_handles, loc='upper right', fontsize='x-small', frameon=False)

    classes_to_plot = [c for c in unique_classes if trials_per_class[c] > 0]
    max_hz = 0
    for cls in classes_to_plot:
        psth_t, psth_hz = calculate_gaussian_density(
            np.array(spikes_by_class[cls]), trials_per_class[cls],
            plot_window[0], plot_window[1],
            sigma=GAUSSIAN_DENSITY_SIGMA, step=GAUSSIAN_DENSITY_STEP,
        )
        color = class_color_map.get(cls, "#4d4d4d")
        label = class_label_map.get(cls, f'C{int(cls)}')
        ax2.plot(psth_t, psth_hz, color=color, linewidth=1.5, alpha=0.8, label=label)
        if len(psth_hz) > 0: max_hz = max(max_hz, np.max(psth_hz))
    
    ax2.set_ylabel("Tasa de Disparo (Hz)")
    ax2.set_xlabel("Tiempo alineado al primer tap (s)")
    ax2.set_xlim(plot_window)
    ax2.set_ylim(bottom=0, top=max_hz * 1.15 if max_hz > 0 else 1)
    ax2.axvline(0, color='#b2182b', linestyle='--', linewidth=1)
    ax2.grid(True, alpha=0.2)
    ax2.legend(loc='upper right', fontsize='x-small', frameon=False)
    
    low_n_conditions = condition_counts.loc[condition_counts["status"] != "OK", "Condition"].astype(str).tolist()
    if low_n_conditions:
        fig.text(0.015, 0.012, f"Nota: grupos con <{MIN_TRIALS_PER_CONDITION} {trial_selection_label(selection_mode)}: {', '.join(low_n_conditions)}",
                 fontsize=8, color="#555555", ha="left")

    plt.tight_layout(rect=[0.04, 0.04, 0.995, 0.99])
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.savefig(join(output_dir, f"Neuron_{neuron_id}_RasterPSTH.png"), dpi=220)
    plt.close('all')

# =============================================================================
# --- 1. EXTRACCIÓN (HÍBRIDA NEV / NS6) ---
# =============================================================================

def extract_data(RAW_ROOT, PROCESSED_ROOT, source="NEV"):
    sessions = list(iter_raw_sessions(RAW_ROOT))
    
    for session, sess_dir in sessions:
        
        # 1. PRIMERO verificamos que haya un archivo .mat (que sea una sesión real)
        psy_files = [f for f in os.listdir(sess_dir) if f.lower().endswith('.mat')]
        if not psy_files: continue # Si no hay .mat, saltamos y NO creamos nada
            
        # 2. AHORA SÍ creamos la carpeta de destino
        sess_out = join(PROCESSED_ROOT, session)
        os.makedirs(sess_out, exist_ok=True)
        
        print(f"\n[*] Extrayendo datos de sesión: {session} [MODO: {source}]")
        
        # Psicofísica
        ns6_files = [f for f in os.listdir(sess_dir) if f.lower().endswith('.ns6')]
        nev_files = [f for f in os.listdir(sess_dir) if f.lower().endswith('.nev')]
        psy_file = psy_files[0]
        ns6_file = ns6_files[0] if ns6_files else ""
        nev_file = nev_files[0] if nev_files else ""

        psy = scipy.io.loadmat(join(sess_dir, psy_file))
        main_psy = psy["data"][0][0][0]
        
        intervals = np.zeros(len(main_psy)+1)
        intervals[-1] = mat_scalar_float(main_psy, "trial_end", -1)
        for i in range(len(main_psy)-1):
            trial_end = mat_scalar_float(main_psy, "trial_end", i)
            next_trial_end = mat_scalar_float(main_psy, "trial_end", i + 1)
            if trial_end == next_trial_end:
                intervals[i+1] = mat_scalar_float(main_psy, "yellowsquare_onset", i)
            else:
                intervals[i+1] = trial_end
        intervals_samples = intervals * SAMPLING_RATE
        
        df_psy = build_psychometrics(
            main_psy=main_psy,
            session_label=session,
            mat_file=psy_file,
            ns6_file=ns6_file,
            nev_file=nev_file,
            ns6_path=join(sess_dir, ns6_file) if ns6_file else "",
        )
        df_psy.to_csv(join(sess_out, "psychometrics.csv"), index=False)
        plot_window = get_session_plot_window(df_psy)
        trial_start_samples, trial_end_samples, trial_window_ids = build_trial_extraction_windows(
            df_psy, intervals_samples, plot_window=plot_window
        )

        if source == "NEV":
            if not nev_files: continue
            
            nf = NevFile(join(sess_dir, nev_files[0]))
            nev_data = nf.getdata(elec_ids=list(range(1, 257)))
            nf.close()
            
            electrodes = nev_data['spike_events']['ChannelID']
            waveforms = nev_data["spike_events"]["Waveforms"]
            spike_times = nev_data["spike_events"]["TimeStamps"]
            
            data = {}
            for i, elect_num in enumerate(electrodes):
                valid_mask = mask_spikes_in_windows(spike_times[i], trial_start_samples, trial_end_samples)
                idxs_trial = np.where(valid_mask)[0]
                n_spikes = len(idxs_trial)
                if n_spikes > 0:
                    e_key = f"e{elect_num}"
                    if e_key not in data:
                        data[e_key] = {"STime": [], "Waveforms": [], "STrial": []}
                    selected_times = np.asarray(spike_times[i][idxs_trial])
                    data[e_key]["STime"].extend(selected_times)
                    data[e_key]["Waveforms"].extend([waveforms[i][j] for j in idxs_trial])
                    data[e_key]["STrial"].extend(assign_spikes_to_first_window(
                        selected_times, trial_start_samples, trial_end_samples, trial_window_ids
                    ))
            
            for e in list(data.keys()):
                if len(data[e]["STrial"]) > 100:
                    e_dir = join(sess_out, e)
                    os.makedirs(e_dir, exist_ok=True)
                    wf_denoised = spike_denoiser(np.array(data[e]["Waveforms"]))
                    wf_aligned = spike_aligner(wf_denoised)
                    np.savetxt(join(e_dir, "Waveforms.csv"), wf_aligned, delimiter=",")
                    np.savetxt(join(e_dir, "STime.csv"), np.array(data[e]["STime"]), fmt="%i")
                    np.savetxt(join(e_dir, "STrial.csv"), np.array(data[e]["STrial"]), fmt="%i")
                del data[e]
                gc.collect()
                
        elif source == "NS6":
            if not ns6_files: continue
            
            nf = NsxFile(join(sess_dir, ns6_files[0]))
            if nf.basic_header['FileSpec'] == '2.1':
                valid_ids = nf.basic_header.get('ChannelID', [])
            else:
                valid_ids = [h['ElectrodeID'] for h in nf.extended_headers]
            if not valid_ids:
                nf.close()
                continue
            
            print(f"    -> Canales NS6 detectados: {len(valid_ids)}")
            lfp_out_dir = join(sess_out, "LFP_Analysis")
            os.makedirs(lfp_out_dir, exist_ok=True)
            
            for elect_num in valid_ids:
                marker_path = join(lfp_out_dir, f"e{elect_num}", "extraction_complete.txt")
                marker_is_current = False
                if exists(marker_path):
                    try:
                        with open(marker_path, "r", encoding="utf-8") as marker:
                            marker_is_current = f"extraction_version={EXTRACTION_VERSION}" in marker.read()
                    except OSError:
                        marker_is_current = False
                if marker_is_current and not FORCE_EXTRACT:
                    print(f"    -> Saltando e{elect_num}: extracción ya completa ({EXTRACTION_VERSION})")
                    continue
                try:
                    print(f"    -> Extrayendo e{elect_num}")
                    nsx_data = nf.getdata(elec_ids=[elect_num])
                    if not nsx_data or 'data' not in nsx_data or len(nsx_data['data']) == 0: continue
                    raw_signal = nsx_data['data'][0]
                    
                    if PROCESS_LFP and RUN_LFP:
                        lfp_filt = bandpass_filter(raw_signal, 1, 200, SAMPLING_RATE, order=3)
                        lfp_dec = decimate(lfp_filt, int(SAMPLING_RATE / LFP_TARGET_FS)).astype(np.float32)
                        e_lfp_dir = join(lfp_out_dir, f"e{elect_num}")
                        os.makedirs(e_lfp_dir, exist_ok=True)
                        np.save(join(e_lfp_dir, "LFP_continuous.npy"), lfp_dec)
                        del lfp_filt, lfp_dec
                    
                    spike_filt = bandpass_filter(raw_signal, 300, 6000, SAMPLING_RATE, order=4)
                    s_times, wf_raw = detect_and_extract_spikes(spike_filt, SAMPLING_RATE, NS6_THRESHOLD_MULTIPLIER)
                    
                    if len(wf_raw) > 100:
                        e_dir = join(sess_out, f"e{elect_num}")
                        os.makedirs(e_dir, exist_ok=True)
                        
                        valid_mask = mask_spikes_in_windows(s_times, trial_start_samples, trial_end_samples)
                        strial = assign_spikes_to_first_window(
                            s_times, trial_start_samples, trial_end_samples, trial_window_ids
                        )
                        wf_valid = wf_raw[valid_mask]
                        wf_denoised = spike_denoiser(wf_valid)
                        wf_aligned = spike_aligner(wf_denoised)
                        
                        np.savetxt(join(e_dir, "Waveforms.csv"), wf_aligned, delimiter=",")
                        np.savetxt(join(e_dir, "STime.csv"), s_times[valid_mask], fmt="%i")
                        np.savetxt(join(e_dir, "STrial.csv"), strial[valid_mask], fmt="%i")
                        
                    os.makedirs(dirname(marker_path), exist_ok=True)
                    with open(marker_path, "w", encoding="utf-8") as marker:
                        marker.write(f"session={session}\nelectrode=e{elect_num}\nextraction_version={EXTRACTION_VERSION}\n")
                    del raw_signal, spike_filt, s_times, wf_raw
                    gc.collect()
                except Exception as e:
                    print(f"      [!] Error extrayendo e{elect_num}: {e}")
            nf.close()

# =============================================================================
# --- 2. ANÁLISIS LFP WAVELET ---
# =============================================================================

def run_lfp_analysis(PROCESSED_ROOT):
    sessions = list(iter_processed_sessions(PROCESSED_ROOT))
    for session, sess_out in sessions:
        psy_path = join(sess_out, "psychometrics.csv")
        lfp_dir = join(sess_out, "LFP_Analysis")
        
        if not exists(psy_path) or not exists(lfp_dir): continue
        psycho_df = pd.read_csv(psy_path)
        
        print(f"\n[*] Calculando CWT Wavelets para: {session}")
        center_freqs = np.logspace(np.log10(LFP_FREQ_RANGE[0]), np.log10(LFP_FREQ_RANGE[1]), LFP_N_FREQS)
        plot_window = get_session_plot_window(psycho_df)
        pre_s = int(abs(plot_window[0]) * LFP_TARGET_FS)
        post_s = int(plot_window[1] * LFP_TARGET_FS)
        total_s = pre_s + post_s
        time_axis = np.linspace(plot_window[0], plot_window[1], total_s)
        
        classes = sorted(psycho_df[CLASS_COL].unique())
        class_label_map, _ = build_class_style_maps(psycho_df)
        electrodes = [d for d in os.listdir(lfp_dir) if d.startswith('e')]
        
        for elec in electrodes:
            lfp_file = join(lfp_dir, elec, "LFP_continuous.npy")
            if not exists(lfp_file): continue
            lfp_cont = np.load(lfp_file)
            
            for cls in classes:
                trials = psycho_df[(psycho_df[CLASS_COL] == cls) & (psycho_df[ALIGN_EVENT].notna())]
                if len(trials) == 0: continue
                
                power_acc = np.zeros((LFP_N_FREQS, total_s), dtype=np.float32)
                valid_count = 0
                for _, row in trials.iterrows():
                    align_idx = int(row[ALIGN_EVENT] * LFP_TARGET_FS)
                    start, end = align_idx - pre_s, align_idx + post_s
                    if start >= 0 and end <= len(lfp_cont):
                        pwr, freqs = calculate_cwt_tfr(lfp_cont[start:end], LFP_TARGET_FS, center_freqs, LFP_WAVELET)
                        power_acc += pwr
                        valid_count += 1
                
                if valid_count > 0:
                    condition_label = class_label_map.get(cls, f"C{int(cls)}")
                    avg_power_db = 10 * np.log10((power_acc / valid_count) + 1e-10)
                    plt.figure(figsize=(10, 6))
                    plt.pcolormesh(time_axis, freqs, avg_power_db, shading='gouraud', cmap='jet')
                    plt.yscale('log')
                    plt.axvline(0, color='white', linestyle='--', linewidth=1.5)
                    plt.colorbar(label='Power (dB)')
                    plt.title(f"{elec} | {condition_label} | {valid_count} Trials")
                    plt.xlabel(f'Tiempo (s)')
                    plt.ylabel('Frecuencia (Hz)')
                    plt.savefig(join(lfp_dir, elec, f"Spectrogram_{safe_label(condition_label)}.png"), dpi=150)
                    plt.close('all')
            del lfp_cont
            gc.collect()

# =============================================================================
# --- 3. SORTING (UMAP + HDBSCAN + RASTERS) ---
# =============================================================================

def archive_existing_neuron_outputs(out_dir):
    if not exists(out_dir):
        return 0
    old_files = [
        name for name in os.listdir(out_dir)
        if name.startswith("Neuron_") and not isdir(join(out_dir, name))
    ]
    if not old_files:
        return 0

    if not ARCHIVE_STALE_OUTPUTS:
        removed = 0
        for name in old_files:
            os.remove(join(out_dir, name))
            removed += 1
        return -removed

    rel_out_dir = os.path.relpath(out_dir, PROCESSED_ROOT)
    archive_dir = join(BASE_DIR, "deprecated", "auto_stale_neuron_outputs", rel_out_dir)
    os.makedirs(archive_dir, exist_ok=True)

    moved = 0
    for name in old_files:
        src = join(out_dir, name)
        dst = join(archive_dir, name)
        if exists(dst):
            os.remove(dst)
        shutil.move(src, dst)
        moved += 1
    return moved

def run_sorting(PROCESSED_ROOT):
    sessions = list(iter_processed_sessions(PROCESSED_ROOT))
    
    for session, sess_out in sessions:
        psy_path = join(sess_out, "psychometrics.csv")
        if not exists(psy_path): continue
            
        psycho_df = pd.read_csv(psy_path)
        raster_df = select_trials_for_rasters(psycho_df)
        plot_window = get_session_plot_window(raster_df)
        filter_window = get_interest_filter_window(raster_df, plot_window)
        print(f"\n[*] Ejecutando UMAP+HDBSCAN en: {session}")
        print(f"    -> Selección de ensayos: {trial_selection_label(TRIAL_SELECTION_MODE)} ({normalize_trial_selection_mode(TRIAL_SELECTION_MODE)})")
        print(f"    -> Ensayos para rasters: {len(raster_df)} / {len(psycho_df)}")
        if len(raster_df) > 0 and "Condition" in raster_df.columns:
            trial_summary = (
                raster_df.groupby("Condition", dropna=False)
                .agg(
                    n=("Trial", "nunique"),
                    correct=("StrictCorrect", "sum"),
                    complete=("CompleteTrial", "sum"),
                )
            )
            print(trial_summary.to_string())
        print(f"    -> Ventana raster/PSTH: {plot_window[0]:.3f} a {plot_window[1]:.3f} s")
        print(f"    -> Ventana filtro {MIN_HZ_THRESHOLD:.1f} Hz: {filter_window[0]:.3f} a {filter_window[1]:.3f} s")
        
        electrodes = [d for d in os.listdir(sess_out) if d.startswith('e') and isdir(join(sess_out, d))]
        
        for elec in electrodes:
            e_dir = join(sess_out, elec)
            wf_path = join(e_dir, "Waveforms.csv")
            if not exists(wf_path): continue
                
            waveforms = pd.read_csv(wf_path, header=None).values.astype(np.float32)
            stime = pd.read_csv(join(e_dir, "STime.csv"), header=None).values.flatten() / SAMPLING_RATE
            strial = pd.read_csv(join(e_dir, "STrial.csv"), header=None).values.flatten()
            
            if len(waveforms) < HDBSCAN_PARAMS['min_cluster_size']: continue
            print(f"    -> Clustering {elec} ({len(waveforms)} espigas)")

            try:
                reducer = UMAP(**UMAP_PARAMS)
                embedding = reducer.fit_transform(waveforms)
                clusterer = hdbscan.HDBSCAN(**HDBSCAN_PARAMS)
                labels = clusterer.fit_predict(embedding)
	                
                out_dir = join(e_dir, OUTPUT_FOLDER)
                os.makedirs(out_dir, exist_ok=True)
                moved_old = archive_existing_neuron_outputs(out_dir)
                if moved_old > 0:
                    print(f"       -> Archivados {moved_old} archivos Neuron_* previos de {elec}")
                elif moved_old < 0:
                    print(f"       -> Eliminados {-moved_old} archivos Neuron_* derivados previos de {elec}")
                np.save(join(out_dir, "labels_umap.npy"), labels)
                
                unique_labels = np.unique(labels)
                norm = mcolors.Normalize(vmin=float(np.min(labels)), vmax=float(np.max(labels)))
                cmap = cm.get_cmap('Spectral')
                cluster_colors = {lbl: cmap(norm(lbl)) for lbl in unique_labels}
                scatter_colors = np.array([cluster_colors[lbl] for lbl in labels])

                fig, ax = plt.subplots(figsize=(10, 8))
                ax.scatter(embedding[:, 0], embedding[:, 1], c=scatter_colors, s=2, alpha=0.55)
                ax.set_title(f"UMAP Space - {session} {elec}")
                ax.set_xlabel('UMAP 1')
                ax.set_ylabel('UMAP 2')
                ax.grid(True, alpha=0.15)

                legend_handles = [Line2D([0], [0], marker='o', color='w', label=f'Cluster {int(lbl)}',
                                         markerfacecolor=cluster_colors[lbl], markersize=7, alpha=0.9)
                                  for lbl in unique_labels]
                ax.legend(handles=legend_handles, title='Cluster', frameon=False,
                          fontsize='small', title_fontsize='small', loc='best')

                plt.tight_layout()
                plt.savefig(join(out_dir, "UMAP_Space.png"), dpi=300, bbox_inches='tight')
                plt.close('all')
                
                # --- Filtro Inteligente V8 ---
                valid_trials_df = raster_df.dropna(subset=[ALIGN_EVENT])
                if len(valid_trials_df) == 0:
                    continue
                bins = np.arange(filter_window[0], filter_window[1] + 1e-9, BIN_CHECK_SIZE)
                
                for nid in np.unique(labels[labels != -1]):
                    mask = (labels == nid)
                    n_stimes, n_strials = stime[mask], strial[mask]
                    _, rel_times = relative_spikes_by_trial(n_stimes, valid_trials_df, filter_window)
                    in_window = rel_times[(rel_times >= filter_window[0]) & (rel_times <= filter_window[1])]
                    
                    if len(in_window) == 0: continue
                        
                    mean_fr = len(in_window) / (len(valid_trials_df) * (filter_window[1] - filter_window[0]))
                    hist_counts, _ = np.histogram(in_window, bins=bins)
                    max_fr = np.max(hist_counts / (len(valid_trials_df) * BIN_CHECK_SIZE)) if len(hist_counts) > 0 else 0.0
                    
                    if mean_fr >= MIN_HZ_THRESHOLD or max_fr >= MIN_HZ_THRESHOLD:
                        info = f"{session}|{elec}|M:{mean_fr:.1f}Hz P:{max_fr:.1f}Hz"
                        generate_neuron_output(nid, n_stimes, n_strials, raster_df, out_dir, info, plot_window=plot_window)

            except Exception as e:
                print(f"      [!] Error UMAP/HDBSCAN en {elec}: {e}")
            
            del waveforms, stime, strial
            gc.collect()

# =============================================================================
# --- EJECUCIÓN PRINCIPAL ---
# =============================================================================

if __name__ == "__main__":
    if not exists(PROCESSED_ROOT):
        os.makedirs(PROCESSED_ROOT)
        
    print("======================================================")
    print(f" INICIANDO PIPELINE HÍBRIDO | MODO: {DATA_SOURCE}")
    print("======================================================")
    
    if RUN_EXTRACT:
        extract_data(RAW_ROOT, PROCESSED_ROOT, source=DATA_SOURCE)
    else:
        print("[*] Saltando extracción por PIPELINE_RUN_EXTRACT=0")
    
    if DATA_SOURCE == "NS6" and PROCESS_LFP and RUN_LFP:
        run_lfp_analysis(PROCESSED_ROOT)
    elif DATA_SOURCE == "NS6" and PROCESS_LFP:
        print("[*] Saltando LFP por PIPELINE_RUN_LFP=0")
        
    if RUN_SORTING:
        run_sorting(PROCESSED_ROOT)
    else:
        print("[*] Saltando sorting por PIPELINE_RUN_SORTING=0")
    
    print("\n=== FINALIZADO CON ÉXITO ===")
