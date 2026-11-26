# Pipeline de resultados 2026

## Rutas

`scripts/rutas_pipeline.py` resuelve `RAW_ROOT`, `RESULTS_ROOT` y `ANALYTICS_ROOT` en este orden: variable de entorno, `config/rutas.toml` y valor predeterminado bajo `data/`. El archivo `config/rutas.toml` es local e ignorado por Git; parte de `config/rutas.ejemplo.toml`.

## Reconstrucción de análisis

Desde el entorno Python de este repositorio, establece `PIPELINE_SUMMARY_YEAR=2026` y ejecuta en orden:

1. `scripts/summarize_pipeline_outputs.py` crea resúmenes a partir de las salidas primarias.
2. `scripts/build_behavior_timing_analysis.py` genera tablas y figuras de conducta y timing.
3. `scripts/build_neural_ml_analysis.py` genera features, secuencias, decodificación y trayectorias PCA.
4. `scripts/build_results_dashboard.py` crea `data/03_datos_analiticos/2026/_dashboard/index.html` para uso local.
5. `scripts/audit_pipeline_outputs.py` verifica los artefactos y las referencias.

Los análisis 1, 3 y 4 excluyen `ElectrodeID > 128`. El catálogo conserva todos los canales y añade su tipo. El dashboard no se publica porque puede enlazar figuras que quedan fuera del repositorio.

## Entradas y salidas

- `data/02_resultados_primarios/2026/<sesion>/eXX/`: resultados de extracción/sorting y archivos por neurona.
- `data/03_datos_analiticos/2026/_summary/`: resúmenes por sesión, condición y unidad neural.
- `data/03_datos_analiticos/2026/_behavior/`: tablas y figuras de conducta y timing.
- `data/03_datos_analiticos/2026/_ml/`: análisis de features, secuencias, decodificación y PCA.
- `data/03_datos_analiticos/2026/_audit/`: auditoría y manifiestos.

## Trayectorias poblacionales

Las trayectorias PCA usan `z_rate` suavizado gaussiano en fase (`sigma=1 bin`), con filas de estados condición/serial/fase y columnas de unidades. PSC aporta 4 intervalos por 40 bins; RIU aporta 1 intervalo por 40 bins. El PCA compartido mixto usa las unidades presentes en `PSC_550`, `PSC_850`, `RIU_550` y `RIU_850`. El PCA por condición emplea sus propios componentes y permite inspeccionar condiciones no compartidas como `PSC_550_solo`.

## Canalización y auditoría

Los resúmenes toman las unidades a partir de rasters y métricas por unidad bajo `Unsupervised_UMAP`. El ML consume `Neuron_*_Data.csv`, `Neuron_*_EpochMetrics.csv` y `Neuron_*_TapAlignedPSTH.csv`. La auditoría verifica artefactos requeridos, cobertura de sesiones, selección por condición, plausibilidad de secuencias, señal PCA, figuras PNG, enlaces del dashboard y ausencia de canales mayores que 128 en los análisis.
