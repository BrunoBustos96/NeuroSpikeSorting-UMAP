"""Resuelve las carpetas del pipeline desde entorno, TOML o valores predeterminados."""

import os
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python anterior a 3.11
    import tomli as tomllib


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "rutas.toml"


def _config_routes():
    if not CONFIG_PATH.is_file():
        return {}
    with CONFIG_PATH.open("rb") as stream:
        config = tomllib.load(stream)
    return config.get("rutas", {})


def _resolve_root(environment_name, config_name, default_path):
    configured = os.environ.get(environment_name)
    if configured is None:
        configured = _config_routes().get(config_name)
    path = Path(configured).expanduser() if configured else default_path
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


RAW_ROOT = _resolve_root(
    "PIPELINE_RAW_ROOT",
    "raw_root",
    REPO_ROOT / "data" / "00_originales",
)
RESULTS_ROOT = _resolve_root(
    "PIPELINE_RESULTS_ROOT",
    "results_root",
    REPO_ROOT / "data" / "02_resultados_primarios",
)
ANALYTICS_ROOT = _resolve_root(
    "PIPELINE_ANALYTICS_ROOT",
    "analytics_root",
    REPO_ROOT / "data" / "03_datos_analiticos",
)
