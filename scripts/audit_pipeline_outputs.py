#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audit processed pipeline outputs for one year.

The audit checks that summary, behavior, ML and dashboard artifacts are
internally consistent, that dashboard links resolve, and that generated PNGs
are not empty/corrupt. It writes a compact Markdown report under _audit.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageStat


BASE_DIR = Path(__file__).resolve().parents[1]
from rutas_pipeline import ANALYTICS_ROOT, RAW_ROOT, RESULTS_ROOT
from canales import es_canal_neural


def read_csv(path, usecols=None):
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, usecols=usecols)


def status_line(ok, text):
    return f"- {'OK' if ok else 'ISSUE'}: {text}"


def markdown_table(df, index=True):
    if df is None or df.empty:
        return "_sin datos_"
    table = df.copy()
    if index:
        table = table.reset_index()
    table = table.fillna("")
    headers = [str(col) for col in table.columns]
    rows = [[str(value) for value in row] for row in table.to_numpy()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def audit_pngs(paths):
    rows = []
    for path in sorted(paths):
        row = {
            "path": str(path),
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else 0,
            "width": np.nan,
            "height": np.nan,
            "gray_mean": np.nan,
            "gray_std": np.nan,
            "status": "missing",
        }
        if path.exists():
            try:
                image = Image.open(path).convert("L")
                stat = ImageStat.Stat(image)
                row.update({
                    "width": int(image.size[0]),
                    "height": int(image.size[1]),
                    "gray_mean": float(stat.mean[0]),
                    "gray_std": float(stat.stddev[0]),
                })
                suspicious = (
                    row["bytes"] < 5000
                    or row["width"] < 200
                    or row["height"] < 150
                    or row["gray_std"] < 2
                )
                row["status"] = "suspicious" if suspicious else "ok"
            except Exception as exc:
                row["status"] = f"error: {exc}"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    year = os.environ.get("PIPELINE_SUMMARY_YEAR", "2026").strip()
    year_root = ANALYTICS_ROOT / year
    results_year_root = RESULTS_ROOT / year
    summary_dir = year_root / "_summary"
    behavior_dir = year_root / "_behavior"
    ml_dir = year_root / "_ml"
    dashboard_path = year_root / "_dashboard" / "index.html"
    audit_dir = year_root / "_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    issues = []
    lines = [f"# Pipeline Audit {year}", ""]

    required = [
        summary_dir / "session_summary.csv",
        summary_dir / "condition_trial_summary.csv",
        summary_dir / "condition_neural_summary.csv",
        summary_dir / "neuron_outputs.csv",
        behavior_dir / "condition_timing_summary.csv",
        behavior_dir / "session_figures.csv",
        behavior_dir / "global_figures.csv",
        ml_dir / "ml_global_summary.csv",
        ml_dir / "neuron_trial_features.csv",
        ml_dir / "neural_sequence_unit_phase.csv",
        ml_dir / "neural_sequence_features.csv",
        ml_dir / "population_pca_audit.csv",
        dashboard_path,
    ]
    lines.append("## Required Artifacts")
    for path in required:
        ok = path.exists() and path.stat().st_size > 0
        if not ok:
            issues.append(f"Missing or empty artifact: {path}")
        size_mb = path.stat().st_size / 1024 / 1024 if path.exists() else 0
        lines.append(status_line(ok, f"{path.relative_to(year_root)} ({size_mb:.2f} MB)"))

    session_df = read_csv(summary_dir / "session_summary.csv")
    condition_df = read_csv(summary_dir / "condition_trial_summary.csv")
    neuron_df = read_csv(summary_dir / "neuron_outputs.csv")
    sequence_features = read_csv(
        ml_dir / "neural_sequence_features.csv",
        usecols=["Session", "UnitId", "Condition", "BiologicallyPlausible", "SequenceGroup"],
    )
    sequence_phase = read_csv(
        ml_dir / "neural_sequence_unit_phase.csv",
        usecols=["Session", "UnitId", "Condition", "SerialOrder", "PhaseBin"],
    )
    pca_audit = read_csv(ml_dir / "population_pca_audit.csv")

    analyzed_electrodes = set()
    if "Electrode" in neuron_df.columns:
        analyzed_electrodes.update(neuron_df["Electrode"].dropna().astype(str))
    for frame_path in [ml_dir / "neuron_trial_features.csv", ml_dir / "neural_sequence_unit_phase.csv"]:
        if frame_path.exists():
            columns = pd.read_csv(frame_path, nrows=0).columns
            if "Electrode" in columns:
                analyzed_electrodes.update(pd.read_csv(frame_path, usecols=["Electrode"])["Electrode"].dropna().astype(str))
    non_neural_electrodes = sorted(electrode for electrode in analyzed_electrodes if not es_canal_neural(electrode))
    if non_neural_electrodes:
        issues.append(f"Analyzed outputs contain non-neural ElectrodeID values (>128 or invalid): {non_neural_electrodes[:20]}")
    lines.append(f"- ElectrodeIDs >128 in analyzed outputs: {non_neural_electrodes if non_neural_electrodes else 'none'}")

    lines.append("")
    lines.append("## Core Counts")
    if not session_df.empty:
        lines.append(f"- Sessions in summary: {len(session_df)}")
    if not condition_df.empty:
        condition_totals = condition_df.groupby("Condition", dropna=False)[
            ["n_total", "n_correct", "n_complete", "n_first_tap"]
        ].sum()
        lines.append("- Trial totals by condition:")
        lines.append("")
        lines.append(markdown_table(condition_totals))
        lines.append("")
    if not neuron_df.empty:
        lines.append(f"- Neuron/raster rows: {len(neuron_df)}")
    if not sequence_features.empty:
        lines.append(f"- Sequence feature rows: {len(sequence_features)}")
        lines.append(f"- Unique sequence units: {sequence_features['UnitId'].nunique()}")
    if not sequence_phase.empty:
        lines.append(f"- Sequence phase rows: {len(sequence_phase)}")

    # Inventory the local NS6 source files without reading their binary payload.
    # This supports a later, explicitly approved retention/deletion decision.
    source_rows = []
    for ns6_path in sorted((RAW_ROOT / year).rglob("*.ns6")) if (RAW_ROOT / year).exists() else []:
        session_name = ns6_path.parent.name
        session_key = f"{year}/{session_name}"
        summary_row = session_df[session_df["Session"].astype(str).eq(session_key)] if not session_df.empty else pd.DataFrame()
        source_rows.append({
            "Session": session_key,
            "NS6Path": str(ns6_path.relative_to(BASE_DIR)),
            "SizeBytes": ns6_path.stat().st_size,
            "HasProcessedSession": bool(len(summary_row)),
            "NRasters": int(pd.to_numeric(summary_row.iloc[0].get("n_rasters", 0), errors="coerce") or 0) if len(summary_row) else 0,
            "ExtractionMarkers": len(list((results_year_root / session_name / "LFP_Analysis").glob("e*/extraction_complete.txt"))) if (results_year_root / session_name / "LFP_Analysis").exists() else 0,
        })
    source_inventory = pd.DataFrame(source_rows)
    if not source_inventory.empty:
        source_inventory.to_csv(audit_dir / "ns6_source_inventory.csv", index=False)
        lines.append("")
        lines.append("## Local NS6 Source Inventory")
        lines.append(f"- Local NS6 files found: {len(source_inventory)}")
        lines.append(f"- Local NS6 total size: {int(source_inventory['SizeBytes'].sum() / 1024**3)} GiB")
        lines.append(f"- Files with a processed session: {int(source_inventory['HasProcessedSession'].sum())}")
        lines.append(f"- Files whose session has rasters: {int(source_inventory['NRasters'].gt(0).sum())}")
        lines.append(f"- Inventory CSV: `{(audit_dir / 'ns6_source_inventory.csv').relative_to(year_root)}`")

    if not session_df.empty and not sequence_features.empty:
        summary_sessions = set(session_df["Session"].astype(str))
        ml_sessions = set(sequence_features["Session"].astype(str))
        missing_ml = sorted(summary_sessions - ml_sessions)
        no_raster = set(
            session_df.loc[
                pd.to_numeric(session_df.get("n_rasters", 0), errors="coerce").fillna(0).eq(0),
                "Session",
            ].astype(str)
        )
        unexpected_missing = [session for session in missing_ml if session not in no_raster]
        if unexpected_missing:
            issues.append(f"Sessions missing ML despite rasters: {unexpected_missing[:10]}")
        lines.append("")
        lines.append("## Session Coverage")
        lines.append(f"- Sessions with no ML outputs: {len(missing_ml)}")
        lines.append(f"- Missing ML sessions explained by n_rasters=0: {len(missing_ml) - len(unexpected_missing)}")
        if missing_ml:
            lines.append("- Missing ML sessions:")
            for session in missing_ml:
                lines.append(f"  - {session}")

        # Distinguish an analysis failure from a valid session with no trials
        # eligible for the default correct+first-tap raster selection.
        diagnostic = session_df[session_df["Session"].astype(str).isin(missing_ml)].copy()
        if not diagnostic.empty:
            diagnostic["n_trials"] = pd.to_numeric(diagnostic.get("n_trials", 0), errors="coerce").fillna(0).astype(int)
            diagnostic["n_rasters"] = pd.to_numeric(diagnostic.get("n_rasters", 0), errors="coerce").fillna(0).astype(int)
            condition_subset = condition_df[condition_df["Session"].astype(str).isin(missing_ml)].copy()
            if not condition_subset.empty:
                totals = condition_subset.groupby("Session", dropna=False)[
                    ["n_total", "n_correct", "n_complete", "n_first_tap"]
                ].sum().reset_index()
                diagnostic = diagnostic.drop(
                    columns=[c for c in ["n_total", "n_correct", "n_complete", "n_first_tap"] if c in diagnostic.columns],
                    errors="ignore",
                ).merge(totals, on="Session", how="left")
            for col in ["n_total", "n_correct", "n_complete", "n_first_tap"]:
                if col not in diagnostic.columns:
                    diagnostic[col] = 0
            diagnostic["n_correct_first_tap"] = diagnostic[["n_correct", "n_first_tap"]].min(axis=1)
            def reason(row):
                if row["n_correct_first_tap"] > 0:
                    return "requiere revisión: hay ensayos elegibles pero no hay rasters"
                if row["n_correct"] == 0 and row["n_first_tap"] == 0:
                    return "sin correctos y sin primer tap"
                if row["n_correct"] == 0:
                    return "sin ensayos correctos"
                if row["n_first_tap"] == 0:
                    return "sin primer tap"
                return "sin ensayos correctos con primer tap"
            diagnostic["diagnosis"] = diagnostic.apply(reason, axis=1)
            lines.append("")
            lines.append("### Diagnóstico de sesiones sin rasters")
            lines.append("La selección predeterminada requiere ensayos correctos y con primer tap; tener waveforms extraídas no garantiza que exista una unidad rasterizable.")
            keep = ["Session", "SessionDesign", "n_trials", "n_total", "n_correct", "n_complete", "n_first_tap", "n_rasters", "diagnosis"]
            lines.append("")
            lines.append(markdown_table(diagnostic[[c for c in keep if c in diagnostic.columns]], index=False))
            if (diagnostic["diagnosis"].str.startswith("requiere revisión")).any():
                issues.append("At least one session has eligible correct+first-tap trials but no rasters.")

    if not sequence_features.empty:
        plausible = sequence_features[sequence_features["BiologicallyPlausible"]]
        group_counts = plausible.groupby(["Condition", "SequenceGroup"], dropna=False).size().rename("n")
        lines.append("")
        lines.append("## Plausible Sequence Groups")
        lines.append("")
        lines.append(markdown_table(group_counts.to_frame()))
        lines.append("")

    if not pca_audit.empty:
        expected_signal = pca_audit["PCASignal"].astype(str).str.contains("suavizado gaussiano").all()
        expected_units = pd.to_numeric(pca_audit["n_units_total"], errors="coerce").gt(0).all()
        if not expected_signal:
            issues.append("PCA audit does not consistently report Gaussian-smoothed z_rate.")
        if not expected_units:
            issues.append("PCA audit has zero/invalid projected units.")
        lines.append("## PCA Audit")
        keep = [
            "Analysis",
            "Condition",
            "n_states_points",
            "n_units_total",
            "n_units_available_condition",
            "median_trials_per_unit",
        ]
        lines.append("")
        lines.append(markdown_table(pca_audit[[c for c in keep if c in pca_audit.columns]], index=False))
        lines.append("")

    png_paths = list(ml_dir.glob("*.png")) + list((behavior_dir / "_global").glob("*.png"))
    png_audit = audit_pngs(png_paths)
    png_audit.to_csv(audit_dir / "png_audit.csv", index=False)
    suspicious = png_audit[png_audit["status"].ne("ok")]
    if len(suspicious):
        issues.append(f"{len(suspicious)} suspicious PNG files.")
    lines.append("## Figure Audit")
    lines.append(f"- PNG files checked: {len(png_audit)}")
    lines.append(f"- Suspicious PNG files: {len(suspicious)}")
    if len(suspicious):
        lines.append("")
        lines.append(markdown_table(suspicious[["path", "status", "bytes", "width", "height", "gray_std"]], index=False))
        lines.append("")

    lines.append("## Dashboard Links")
    if dashboard_path.exists():
        html = dashboard_path.read_text(encoding="utf-8")
        refs = set(re.findall(r"\.\./([^\"']+\.(?:png|csv))", html))
        missing_refs = sorted(ref for ref in refs if not (year_root / ref).exists())
        for needle in [
            "PSC_550_solo",
            "1. Auditoría y señal de entrada",
            "Trayectoria 3D PC1-PC2-PC3 | compartido",
            "population_mixed_shared_pc123_3d.png",
        ]:
            if needle not in html:
                issues.append(f"Dashboard missing expected marker: {needle}")
        if missing_refs:
            issues.append(f"{len(missing_refs)} dashboard references are missing.")
        lines.append(f"- Dashboard file references: {len(refs)}")
        lines.append(f"- Missing dashboard references: {len(missing_refs)}")
    else:
        issues.append("Dashboard index.html missing.")
        lines.append("- Dashboard is missing.")

    lines.append("")
    lines.append("## Result")
    if issues:
        for issue in issues:
            lines.append(f"- ISSUE: {issue}")
    else:
        lines.append("- No critical issues detected.")

    report_path = audit_dir / "pipeline_audit.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote audit report to {report_path}")
    print(f"PNG audit table: {audit_dir / 'png_audit.csv'}")
    print(f"Issues: {len(issues)}")
    if issues:
        for issue in issues:
            print(f"ISSUE: {issue}")


if __name__ == "__main__":
    main()
