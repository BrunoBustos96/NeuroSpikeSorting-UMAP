# NeuroSpikeSorting-UMAP

NeuroSpikeSorting-UMAP procesa registros crónicos de macaco del Merchant Lab, INB-UNAM, con una versión del pipeline híbrido que Lucas Bayones y su equipo adaptaron para nuestros datos. Se configura para usar espigas detectadas por Blackrock en `.nev` o detectarlas fuera de línea desde la señal cruda `.ns6`. Con NS6 también extrae LFP y genera espectrogramas CWT promediados por clase a partir de los ensayos y marcas de tiempo de archivos `.mat`; la lectura de NS6 grandes se pagina mediante la biblioteca Blackrock. El sorting agrupa las formas de onda con UMAP + HDBSCAN.

Esta copia incorpora adaptaciones posteriores para nuestro análisis: alineación a `First Tap`, selección y resumen de ensayos, análisis de conducta y timing, ML de trayectorias poblacionales, auditoría y dashboard. NeuroBehaviorAnalysis consume los resultados mediante archivos, sin importar módulos de este proyecto.

## Basado en

Suárez-Barrera D, Bayones L, Encinas-Rodríguez N, Parra S, Monroy V, Pujalte S, Andrade-Ortega B, Díaz H, Alvarez M, Zainos A, Franci A, Rossi-Pool R (2025). “Efficient and reliable spike sorting from neural recordings with UMAP-based unsupervised nonlinear dimensionality reduction”. *PLOS Biology*, 23(11): e3003527. https://doi.org/10.1371/journal.pbio.3003527. El código publicado asociado está en https://doi.org/10.5281/zenodo.17575203.

El código base y sus notas de uso se atribuyen a Lucas Bayones y colaboradores del IFC-UNAM. Las “Notas de Lucas” conservadas del documento de uso se distinguen como notas atribuidas; la procedencia exacta archivo por archivo sigue pendiente de comparación con el depósito de Zenodo.

## Qué se recibió y qué se agregó

El 8 de abril de 2026, Lucas Bayones envió a Hugo y Adriana el script y la guía en PDF incluidos entre los adjuntos originales. En su mensaje indicó que él y su equipo habían adaptado el pipeline para estos datos. El PDF identifica a Lucas Bayones como autor y contiene una sección “Nota de Lucas”, conservada con atribución en [la guía convertida](docs/README_PIPELINE_ORIGINAL.md).

La comparación directa confirma que el `sorting_Hugo_v2.py` actual difiere ampliamente del archivo adjunto: se cambiaron el evento de alineación y las ventanas, se añadieron opciones de selección de ensayos y se expandieron los productos de análisis. Por eso se describe como una adaptación recibida y posteriormente ampliada para el proyecto. La comparación con el código de Zenodo aún no se ha verificado; tampoco hay historial por autor que permita asignar cada cambio posterior a una persona.

| Archivo o grupo de scripts | Procedencia conocida y cambios |
|---|---|
| `sorting_Hugo_v2.py` | Adaptación enviada para nuestros datos y ampliada después para el proyecto; cotejo con Zenodo y atribución de los cambios posteriores pendientes. |
| `audit_pipeline_outputs.py`, `audit_post_tap_coverage.py`, `build_behavior_timing_analysis.py`, `build_neural_ml_analysis.py`, `build_results_dashboard.py`, `list_missing_sessions_2026.py`, `plot_cluster_waveforms.py`, `regenerate_rasters_from_outputs.py`, `summarize_pipeline_outputs.py` | Herramientas añadidas para resumen, conducta/timing, análisis poblacional, dashboard y auditoría; el cotejo archivo por archivo con Zenodo sigue pendiente. |
| `rutas_pipeline.py`, `canales.py`, `sanitize_audit_paths.py` | Nuevos archivos de este repositorio. |
| `brpylib.py`, `brMiscFxns.py` | Adjuntos del correo con cabeceras que los atribuyen a Blackrock Microsystems; no se incluyen mientras la licencia y los términos de redistribución estén sin verificar. |

## Parámetros del artículo frente a este pipeline

Los valores del artículo se transcribieron de Methods, pp. 17–18 del PDF incluido en `docs/`; para HDBSCAN, Methods describe el algoritmo pero no especifica valores numéricos.

| Parámetro | Artículo | Este pipeline |
|---|---|---|
| Filtro Savitzky–Golay | Orden 3; ventana de 5 muestras | Orden 3; ventana de 5 (`spike_denoiser`) |
| Interpolación | PCHIP | PCHIP (`PchipInterpolator`) |
| Alineación | Al mínimo de la forma de onda; luego remuestreo al número original de puntos | Al mínimo tras PCHIP; ventana Tukey y remuestreo a los 48 puntos originales |
| UMAP `n_neighbors` | 15 | 25 |
| UMAP `n_components` | 2 | 2 |
| UMAP `min_dist` | 0 | 0.0 |
| UMAP `metric` | no especificado | `manhattan` |
| HDBSCAN `min_cluster_size` | no especificado | 35 |
| HDBSCAN `min_samples` | no especificado | 55 |
| HDBSCAN `cluster_selection_epsilon` | no especificado | 0.15 |

## Canales y selección de unidades

La cabecera de `20260227_Gil_4_PSC_RIU_LAP_001.ns6` (leída el 26-11-2026; 67 canales) identifica `ElectrodeID` 257–259 como `ainp1`–`ainp3` en el conector analógico 9. Los IDs neurales presentes en esa cabecera P3 son 1–32 y 97–128; la documentación de P4 describe 1–64. Los análisis excluyen IDs mayores que 128. El catálogo conserva todas las unidades y marca `canal_tipo` como `neural` o `analogico` para trazabilidad. `sorting_Hugo_v2.py` no se modificó para esta exclusión.

Las 111 sesiones locales procesadas indican `DATA_SOURCE="NS6"`. La cabecera de `20260227_Gil_4_PSC_RIU_LAP_001.ns6`, leída el 26-11-2026 desde el volumen externo de datos, contiene 67 canales: los IDs neurales presentes son 1–32 y 97–128; `ElectrodeID` 257–259 son las entradas analógicas `ainp1`–`ainp3` (`mV`). Por ello los análisis excluyen IDs mayores que 128. Esta cabecera confirma el tipo de 257–259 para el archivo inspeccionado; los NS6 originales no se distribuyen en este repositorio.

## Instalación y ejecución

Usa un entorno Python propio para este pipeline; NeuroBehaviorAnalysis consume los archivos de salida y no importa estos módulos. Las versiones fijadas están en `requirements.txt`.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Define las rutas fuera del código mediante variables de entorno (`PIPELINE_RAW_ROOT`, `PIPELINE_RESULTS_ROOT`, `PIPELINE_ANALYTICS_ROOT`) o en `config/rutas.toml`; consulta `config/rutas.ejemplo.toml`. Si no se define nada, se usan las carpetas bajo `data/` del repositorio.

Para ejecutar un análisis:

```bash
PIPELINE_SUMMARY_YEAR=2026 python scripts/sorting_Hugo_v2.py
```

La corrida de sorting no forma parte de la preparación de esta versión del repositorio. En Apple Silicon, el script fija `n_jobs=1` para UMAP/HDBSCAN. Los análisis de resultados compartidos se regeneran mediante los scripts de `scripts/` descritos en [docs/PIPELINE_2026.md](docs/PIPELINE_2026.md).

## Dependencias Blackrock

`brpylib.py` y `brMiscFxns.py` se excluyen del repositorio mientras su licencia no esté verificada. Consíguelos desde una fuente autorizada de Blackrock Microsystems y colócalos junto a `sorting_Hugo_v2.py` dentro de `scripts/` (o en una ruta añadida a `PYTHONPATH`). **TODO(Bruno):** verificar los términos de redistribución de ambos archivos. La página de `brpylib` en PyPI devolvió 404 al consultarla el 26-11-2026; no se encontró un paquete publicado con ese nombre.

## Datos y resultados

Consulta [data/LEEME.md](data/LEEME.md) para las etapas de datos, reglas de publicación y salidas conservadas. Los datos crudos no se distribuyen sin autorización y están sujetos a las políticas del Merchant Lab, INB-UNAM. Los archivos voluminosos regenerables y los resultados individuales originales permanecen ignorados por Git, salvo la excepción autorizada de e14 descrita en [docs/PIPELINE_2026.md](docs/PIPELINE_2026.md).

## Interfaz conductual

La descripción de las tablas que se intercambian, el ancla temporal `First Tap`, la transformación a tiempo desde el inicio del ensayo y las verificaciones pendientes está en [docs/INTERFAZ_NEUROBEHAVIOR.md](docs/INTERFAZ_NEUROBEHAVIOR.md).

## Pendientes antes de hacerlo público

- Comparar el código de este repositorio archivo por archivo con el depósito de Zenodo.
- Confirmar la licencia del código base y definir la licencia del repositorio.
- Verificar los términos de redistribución y la atribución de `brpylib.py` y `brMiscFxns.py`.
- Precisar quién hizo cada modificación local posterior al script enviado en abril de 2026 y confirmar permiso para redistribuir esa adaptación.
- Calcular MD5 de las fuentes NS6 si se requiere completar su trazabilidad.
- Resolver la correspondencia entre unidades UMAP, Kilosort y unidades online.

## Citación y licencia

Cita el repositorio mediante [CITATION.cff](CITATION.cff). Referencias adicionales:

- McInnes L, Healy J, Saul N, Großberger L (2018). “UMAP: Uniform Manifold Approximation and Projection”. *Journal of Open Source Software*, 3(29):861. DOI: 10.21105/joss.00861.
- McInnes L, Healy J, Astels S (2017). “hdbscan: Hierarchical density based clustering”. *Journal of Open Source Software*, 2(11):205. DOI: 10.21105/joss.00205.
- Frankel M, Hou S (2016). `brpylib.py`, Blackrock Microsystems, versión indicada en la cabecera del módulo. Cítalo junto con la documentación oficial de Blackrock al usar el lector; **TODO(Bruno):** confirmar la referencia preferida y la licencia de redistribución.

**Licencia: pendiente de verificación (TODO).** No se incluye un archivo `LICENSE` hasta que se confirme la licencia del código base y la autorización del titular.

El hook de `hooks/pre-commit` rechaza archivos preparados mayores de 50 MB (50,000,000 bytes). Para activarlo en este clon: `git config core.hooksPath hooks`.
