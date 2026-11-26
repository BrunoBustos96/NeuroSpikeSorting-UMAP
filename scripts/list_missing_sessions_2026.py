#!/usr/bin/env python3
"""Lista sesiones 2026 pendientes segun manifest y resumen procesado."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
from rutas_pipeline import ANALYTICS_ROOT
YEAR = "2026"
MANIFEST = ANALYTICS_ROOT / YEAR / "_audit" / f"manifest_categorias_{YEAR}.csv"
SUMMARY = ANALYTICS_ROOT / YEAR / "_summary" / "session_summary.csv"
CONDITIONS = ["PSC_550", "PSC_850", "RIU_550", "RIU_850"]
COUNT_COLS = CONDITIONS + ["PSC_550_solo"]


def classify(row):
    if row["PSC_550_solo"] > 0 and row[CONDITIONS].sum() == 0:
        return "PSC_550_solo"
    if all(row[col] > 0 for col in CONDITIONS):
        return "PSC_RIU"
    if row[["PSC_550", "PSC_850"]].sum() > 0:
        return "PSC_parcial"
    if row[["RIU_550", "RIU_850"]].sum() > 0:
        return "RIU_parcial"
    return "sin_clasificar"


def load_missing():
    manifest = pd.read_csv(MANIFEST)
    for col in COUNT_COLS:
        manifest[col] = pd.to_numeric(manifest.get(col, 0), errors="coerce").fillna(0).astype(int)
    manifest["total_manifest"] = manifest[COUNT_COLS].sum(axis=1)
    manifest["design"] = manifest.apply(classify, axis=1)

    if SUMMARY.exists():
        processed = set(
            pd.read_csv(SUMMARY)["Session"]
            .astype(str)
            .str.replace(f"^{YEAR}/", "", regex=True)
        )
    else:
        processed = set()

    missing = manifest[
        (~manifest["batch_name"].astype(str).isin(processed)) &
        (manifest["total_manifest"] > 0)
    ].copy()

    balanced = missing[CONDITIONS]
    missing["min_full_condition"] = balanced.min(axis=1)
    missing["balance_cv"] = balanced.std(axis=1) / balanced.mean(axis=1).replace(0, np.nan)
    missing["priority"] = missing["design"].map({
        "PSC_RIU": 0,
        "PSC_550_solo": 1,
        "PSC_parcial": 2,
        "RIU_parcial": 3,
        "sin_clasificar": 4,
    }).fillna(9)
    return missing.sort_values(
        ["priority", "min_full_condition", "total_manifest", "balance_cv", "batch_name"],
        ascending=[True, False, False, True, True],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", action="append", help="Filtra por diseño: PSC_RIU, PSC_550_solo, PSC_parcial, RIU_parcial")
    parser.add_argument("--limit", type=int, default=0, help="Numero maximo de sesiones a imprimir")
    parser.add_argument("--table", action="store_true", help="Imprime tabla con conteos y prioridad")
    parser.add_argument("--no-year-prefix", action="store_true", help="Imprime solo batch_name")
    args = parser.parse_args()

    missing = load_missing()
    if args.design:
        allowed = set(args.design)
        missing = missing[missing["design"].isin(allowed)]
    if args.limit > 0:
        missing = missing.head(args.limit)

    if args.table:
        cols = ["batch_name", "design"] + COUNT_COLS + ["total_manifest", "min_full_condition", "balance_cv"]
        print(missing[cols].to_string(index=False))
        return

    prefix = "" if args.no_year_prefix else f"{YEAR}/"
    for session in missing["batch_name"].astype(str):
        print(f"{prefix}{session}")


if __name__ == "__main__":
    main()
