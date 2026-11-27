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

## Caso e14 de 20260320 LAP_007

Por autorización específica, Git puede incluir las salidas existentes de `data/02_resultados_primarios/2026/20260320_Gil_4_PSC_RIU_LAP_007/e14/`: formas de onda alineadas, tiempos, ensayos, etiquetas, figuras y productos de las neuronas 2, 4, 6 y 7. El resto de los resultados individuales continúa ignorado. `.gitattributes` conserva los bytes de estos archivos al sincronizar entre sistemas.

Las entradas contienen 5.942 espigas y las formas de onda tienen 48 columnas. Las etiquetas originales tienen 8 clusters más ruido; los clusters 2 y 4 contienen 1.038 y 1.229 espigas, y los clusters 6 y 7 contienen 523 y 695. Se necesita contrastar las etiquetas espiga por espiga con el inventario externo para confirmar la correspondencia con los candidatos publicados. Los hashes SHA-256 de las entradas locales son:

| Archivo | SHA-256 |
|---|---|
| `Waveforms.csv` | `073063abfeac0663e2cb082fd42fa38071bc7c6df8c0f7b4866f175206d21903` |
| `STime.csv` | `f745e622fd3e6970945a9cfb64890255272b9fa7f3e1ecccc83cdd01f969343a` |
| `STrial.csv` | `60ee36b3c800811ef22b1b50f582e3be60405d45c1d50d0fa54ec472bd184292` |
| `Unsupervised_UMAP/labels_umap.npy` | `3000c09320c69bbfeff954f06306258b23231645042e4df5e8f47f4bd71187aa` |

El sorter actual guarda las etiquetas y `UMAP_Space.png`, pero no las coordenadas del embedding. No se encontraron las coordenadas originales para este caso. Una reproducción aislada en macOS ARM con las formas de onda locales, los parámetros del sorter actual, `umap-learn 0.5.12` y `hdbscan 0.8.43` produjo 2 clusters y 186 espigas de ruido, frente a 8 clusters y 1.771 espigas de ruido en las etiquetas originales (índice de Rand ajustado: 0,138). Una segunda prueba con los parámetros de la copia local del sorter recibido, que difieren en las opciones de hilos, produjo los mismos conteos e índice. UMAP indicó que la semilla fuerza un solo hilo. Los parámetros principales también aparecen en la guía recibida, pero no se ha verificado el entorno efectivo de la corrida de julio. La reproducción no sustituye al embedding original ni debe presentarse como equivalente; quedan pendientes la recuperación de coordenadas o la validación de una reproducción frente a las etiquetas originales.

## Trayectorias poblacionales

Las trayectorias PCA usan `z_rate` suavizado gaussiano en fase (`sigma=1 bin`), con filas de estados condición/serial/fase y columnas de unidades. PSC aporta 4 intervalos por 40 bins; RIU aporta 1 intervalo por 40 bins. El PCA compartido mixto usa las unidades presentes en `PSC_550`, `PSC_850`, `RIU_550` y `RIU_850`. El PCA por condición emplea sus propios componentes y permite inspeccionar condiciones no compartidas como `PSC_550_solo`.

## Canalización y auditoría

Los resúmenes toman las unidades a partir de rasters y métricas por unidad bajo `Unsupervised_UMAP`. El ML consume `Neuron_*_Data.csv`, `Neuron_*_EpochMetrics.csv` y `Neuron_*_TapAlignedPSTH.csv`. La auditoría verifica artefactos requeridos, cobertura de sesiones, selección por condición, plausibilidad de secuencias, señal PCA, figuras PNG, enlaces del dashboard y ausencia de canales mayores que 128 en los análisis.
