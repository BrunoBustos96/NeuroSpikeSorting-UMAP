# Interfaz por archivos con NeuroBehaviorAnalysis

Este repositorio produce archivos que NeuroBehaviorAnalysis puede leer en su propio entorno Python. La integración es por archivos, sin importar módulos de este pipeline.

## Unidades y canales

El catálogo `data/03_datos_analiticos/catalogo_unidades_umap.parquet` conserva todas las unidades encontradas, con sesión local y central, periodo, `electrode`, `unit_umap_id`, `n_spikes`, `mean_rate_hz`, métricas de calidad calculadas, `fuente_espigas` y `canal_tipo`. `fuente_espigas` es `NS6` para las 111 sesiones procesadas.

Los análisis de resumen, ML y dashboard excluyen las unidades con `ElectrodeID > 128`. En la cabecera NS6 P3 de 2026 inspeccionada, los IDs 257–259 se identifican como `ainp1`–`ainp3` en `PhysicalConnector=9` (canales de entrada analógica); los IDs neurales presentes son 1–32 y 97–128. Los mapas de adquisición describen esos mismos subconjuntos para P3 y 1–64 para P4. El catálogo conserva los IDs excluidos con `canal_tipo="analogico"` para transparencia.

La etiqueta `unit_umap_id` identifica un clúster de este sorting. No equivale automáticamente a una unidad de Kilosort ni a una unidad online. La correspondencia entre métodos sigue pendiente en `nota_central: notas/PENDIENTES.md`.

## Referencia temporal y ensayos

En `sorting_Hugo_v2.py`, `ALIGN_EVENT="First Tap"`. El valor se construye como el primer elemento de `tap_times` del `.mat` convertido y se exporta en `psychometrics.csv` como `First Tap`. También se exporta `yellowsquare_onset` directamente desde el campo homónimo del `.mat`. Así, `spike_time_s` en la tabla larga de espigas es relativo a `First Tap`.

En NeuroBehaviorAnalysis, t=0 es `yellowsquare_onset` para PSC/RIU y `start_oddball_task` para Odd. Para PSC/RIU, el tiempo relativo al inicio del ensayo se obtiene exactamente así:

```text
spike_time_s_desde_inicio = spike_time_s + t_first_tap_s_rel_inicio_ensayo
```

`t_first_tap_s_rel_inicio_ensayo` es `First Tap - yellowsquare_onset` y está en `data/03_datos_analiticos/2026/_behavior/trial_alignment.parquet`. Se comparó con los `.mat` convertidos del proyecto central disponibles en esta máquina: 107 sesiones y 4,828 pares de ensayo con primer tap finito coincidieron con error máximo menor que 0.001 ms; hay cuatro sesiones locales sin un `.mat` central convertido (`20260316_Gil_4_PSC_RIU_LAP_001` a `_004`) y los ensayos sin primer tap no tienen latencia comparable. La secuencia `trial` coincide con la posición uno basada en el arreglo `data.trials` en los archivos comparados; la correspondencia temporal queda confirmada en ese conjunto.

`trial` es `trial_idx + 1` en el orden del arreglo de ensayos del `.mat`; en archivos de análisis puede aparecer también `Trial_Original_Idx`, que empieza en cero. Para unir con otra tabla, conserva siempre la sesión y el número de ensayo; no emparejes solo por `trial`.

La selección predeterminada de sorting es solo ensayos correctos (`PIPELINE_TRIAL_SELECTION=correct`). En PSC se registran típicamente cinco taps y en RIU dos; cuando el ensayo está incompleto puede tener menos. El cero del sorting siempre es el primer tap disponible, incluso en PSC; los taps siguientes se expresan respecto a ese primer tap. No se calcula conversión para Odd mientras no se identifique un `start_oddball_task` en la salida de esta canalización.

Para ensayos con primer tap, la ventana de asignación comienza en `First Tap - 4 s` y termina en el máximo entre el fin heredado del ensayo, `Last Tap + 0.5 s` y `Last Stimulus + 0.5 s`. Si no hay primer tap, se usan los límites heredados del ensayo. Las ventanas superpuestas se recortan para que el siguiente ensayo comience al terminar el anterior. El raster parte de `[-4, 4] s` relativo a `First Tap` y se extiende si los eventos posteriores quedan más lejos. El filtro V8 de 2 Hz se calcula sobre una ventana derivada del primer estímulo y del último evento más 0.5 s, acotada por la ventana del raster; por ello no siempre equivale a `[-4, 4] s`. **Nota:** el código inspeccionado no usa un margen fijo `fin + 2 s`; esa descripción previa no coincide con `build_trial_assignment_bounds()` y `build_trial_extraction_windows()`.

## Catálogo y tabla larga de espigas

- `catalogo_unidades_umap.parquet`: una fila por unidad y electrodo, incluso canales analógicos, con `canal_tipo` para distinguirlos.
- `spikes_por_sesion/<sesion>.parquet`: tabla larga particionada por sesión, con sesión central, sesión local, electrodo, `unit_umap_id`, `trial` y `spike_time_s`; solo incluye IDs neurales (1–128).
- `mapeo_nombres_sesion.csv`: relación determinista de nombres locales con los nombres del catálogo central. Los nombres locales de carpetas no se renombraron.

Los ensayos de `psychometrics.csv` se enlazan mediante la sesión y `trial`; las columnas de tarea/clase y `correct` permiten recuperar el contexto conductual. Los casos sin emparejamiento o ambiguos se conservan señalados en el archivo de mapeo, no se adivinan.

## Entorno, procedencia y pendientes

El pipeline usa un entorno Python separado y publica tablas/archivos compatibles con el proyecto central. `data/03_datos_analiticos/_procedencia.json` registra parámetros, versiones, fecha, commit y sesiones cuando es posible; los manifiestos por etapa especifican sus entradas y tamaños.

Los NS6 de 2026 están en el volumen externo bajo `datosGil/2026`; se leyó la cabecera de `20260227_Gil_4_PSC_RIU_LAP_001.ns6` el 2026-11-26 (67 canales; IDs neurales presentes 1–32 y 97–128; IDs 257–259 analógicos). Los archivos originales no se publican y esta copia de trabajo no tiene hashes para las 111 sesiones. **TODO(Bruno):** resolver la correspondencia entre clúster UMAP, Kilosort y unidades online.
