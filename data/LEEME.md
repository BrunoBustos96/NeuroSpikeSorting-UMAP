# Datos y resultados

Este árbol conserva salidas por etapas. Los datos crudos Blackrock no se distribuyen sin autorización y quedan fuera de Git; están sujetos a las políticas del Merchant Lab, INB-UNAM.

| Ruta | Contenido y procedencia | Regeneración |
|---|---|---|
| `00_originales/` | `.nev`, `.ns6`, `.mat` originales, cuando están disponibles localmente. Ignorados por Git. | No se regeneran; requieren los archivos de adquisición. |
| `02_resultados_primarios/2026/<sesion>/eXX/` | Extracción y sorting UMAP por sesión y electrodo. | Requiere los crudos, dependencias Blackrock autorizadas y ejecutar el pipeline principal. |
| `03_datos_analiticos/` | Catálogo de unidades, espigas en tablas largas, mapeo de sesiones, resúmenes, conducta, ML, auditorías y procedencia. | Algunas tablas se derivan de los resultados primarios mediante scripts de `scripts/`. |

Los `.nev`, `.ns6`, `.mat`, `.dat`, `Waveforms.csv`, `STime.csv`, `STrial.csv`, `LFP_continuous.npy`, `venv/`, `deprecated/`, `logs/` y salidas individuales voluminosas quedan fuera del repositorio. El dashboard se genera localmente con `PIPELINE_SUMMARY_YEAR=2026 python scripts/build_results_dashboard.py`; no se publica porque enlaza a figuras que no se distribuyen.

Los análisis de ML, resúmenes y dashboard excluyen unidades de `ElectrodeID > 128`, identificados como canales analógicos en las cabeceras consultadas. El catálogo mantiene las unidades de todos los canales y marca el tipo para que la exclusión sea auditable. La tabla larga de espigas publicada contiene solo canales neurales.

`03_datos_analiticos/2026/_behavior/trial_alignment.parquet` contiene la latencia del primer tap respecto al inicio del ensayo para enlazar las espigas alineadas a `First Tap` con `yellowsquare_onset`. Su comparación con los `.mat` convertidos disponibles del proyecto central está descrita en `docs/INTERFAZ_NEUROBEHAVIOR.md`.

`fuente_espigas` vale `NS6` para las 111 sesiones locales con resultados. La cabecera de `20260227_Gil_4_PSC_RIU_LAP_001.ns6` (leída el 2026-11-26 desde el volumen externo montado bajo `datosGil/2026`; 67 canales) muestra IDs neurales 1–32 y 97–128, y canales analógicos `ainp1`–`ainp3` en 257–259 (`mV`). Los demás NS6 de 2026 están en el volumen externo y no se distribuyen aquí. Las cinco sesiones `20260304_Gil_4_PSC_RIU_LAP_006`, `20260317_Gil_4_PSC_RIU_LAP_001`, `20260317_Gil_4_PSC_RIU_LAP_002`, `20260317_Gil_4_PSC_RIU_LAP_003` y `20260317_Gil_4_PSC_RIU_LAP_004` no se procesaron localmente; la causa sigue por determinar. No se encontraron `.nev` ni `.ns6` de esas sesiones en `datosGil/2026` del volumen externo.

El dashboard y sus figuras se regeneran con `PIPELINE_SUMMARY_YEAR=2026 python scripts/build_results_dashboard.py`; el dashboard no forma parte de la lista blanca de Git porque enlaza a figuras que no se distribuyen. Los dos CSV grandes de ML se regeneran con `PIPELINE_SUMMARY_YEAR=2026 python scripts/build_neural_ml_analysis.py`; las copias Parquet comprimidas con zstd se construyen desde esos CSV, sin alterarlos.

Los archivos anteriores a la exclusión de canales analógicos se conservaron localmente en `03_datos_analiticos/2026/_previo_con_canales_analogicos/` y quedan ignorados.
