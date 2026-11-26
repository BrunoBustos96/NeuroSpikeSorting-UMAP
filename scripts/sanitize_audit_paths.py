#!/usr/bin/env python3
"""Crea copias publicables de los archivos de auditoría y generaliza rutas locales."""

import argparse
import re
from pathlib import Path

USER_PREFIX = "/" + "Users" + "/"
VOLUME_PREFIX = "/" + "Volumes" + "/"
REPORT_TRANSLATIONS = {
    "# Pipeline Audit ": "# Auditoría del pipeline ",
    "## Required Artifacts": "## Artefactos requeridos",
    "## Core Counts": "## Conteos principales",
    "## Session Coverage": "## Cobertura de sesiones",
    "## Plausible Sequence Groups": "## Grupos de secuencia plausibles",
    "## PCA Audit": "## Auditoría de PCA",
    "## Figure Audit": "## Auditoría de figuras",
    "## Dashboard Links": "## Enlaces del dashboard",
    "## Result": "## Resultado",
    "- Sessions in summary:": "- Sesiones en el resumen:",
    "- Trial totals by condition:": "- Totales de ensayos por condición:",
    "- Neuron/raster rows:": "- Filas de unidades y rasters:",
    "- Sequence feature rows:": "- Filas de features de secuencia:",
    "- Unique sequence units:": "- Unidades únicas de secuencia:",
    "- Sequence phase rows:": "- Filas de fase de secuencia:",
    "- Sessions with no ML outputs:": "- Sesiones sin resultados de ML:",
    "- Missing ML sessions explained by n_rasters=0:": "- Sesiones sin ML explicadas por n_rasters=0:",
    "- Missing ML sessions:": "- Sesiones sin resultados de ML:",
    "- PNG files checked:": "- Archivos PNG revisados:",
    "- Suspicious PNG files:": "- Archivos PNG sospechosos:",
    "- Dashboard file references:": "- Referencias de archivos del dashboard:",
    "- Missing dashboard references:": "- Referencias faltantes del dashboard:",
    "- ElectrodeIDs >128 in analyzed outputs: none": "- ElectrodeID mayores que 128 en los resultados analizados: ninguno",
    "- No critical issues detected.": "- No se detectaron problemas críticos.",
}


def sanitize(text):
    text = re.sub(
        re.escape(USER_PREFIX) + r"[^/]+/Documents/GitHub/[^/]+/data_ns6_quarantine_20260916(?=/|[\r\n]|$)",
        "RAW_ROOT",
        text,
    )
    text = re.sub(
        re.escape(USER_PREFIX) + r"[^/]+/Documents/GitHub/[^/]+/data_processed(?=/|[\r\n]|$)",
        "PROCESSED_ROOT",
        text,
    )
    text = re.sub(
        re.escape(USER_PREFIX) + r"[^/]+/Documents/GitHub/[^/]+/data(?=/|[\r\n]|$)",
        "RAW_ROOT",
        text,
    )
    text = re.sub(re.escape(VOLUME_PREFIX) + r"[^/]+/[^/]+(?=/|$)", "RAW_ROOT", text)
    text = re.sub(re.escape(VOLUME_PREFIX) + r"[^/]+(?=/|$)", "PROCESSED_ROOT", text)
    for source, target in REPORT_TRANSLATIONS.items():
        text = text.replace(source, target)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/03_datos_analiticos/2026/_audit"),
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("data/03_datos_analiticos/2026/_audit_publicable"),
    )
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)

    copied = 0
    for source in sorted(args.source.iterdir()):
        if not source.is_file():
            continue
        text = source.read_text(encoding="utf-8")
        clean = sanitize(text)
        if USER_PREFIX in clean or VOLUME_PREFIX in clean:
            raise ValueError(f"Quedó una ruta personal sin sustituir en {source.name}")
        (args.destination / source.name).write_text(clean, encoding="utf-8")
        copied += 1
    print(f"Copias saneadas: {copied}")


if __name__ == "__main__":
    main()
