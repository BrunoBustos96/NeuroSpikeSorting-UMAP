# Auditoría del pipeline 2026

## Artefactos requeridos
- OK: _summary/session_summary.csv (0.01 MB)
- OK: _summary/condition_trial_summary.csv (0.02 MB)
- OK: _summary/condition_neural_summary.csv (0.04 MB)
- OK: _summary/neuron_outputs.csv (2.79 MB)
- OK: _behavior/condition_timing_summary.csv (0.12 MB)
- OK: _behavior/session_figures.csv (0.07 MB)
- OK: _behavior/global_figures.csv (0.00 MB)
- OK: _ml/ml_global_summary.csv (0.00 MB)
- OK: _ml/neuron_trial_features.csv (265.06 MB)
- OK: _ml/neural_sequence_unit_phase.csv (418.89 MB)
- OK: _ml/neural_sequence_features.csv (7.25 MB)
- OK: _ml/population_pca_audit.csv (0.00 MB)
- OK: _dashboard/index.html (9.60 MB)
- ElectrodeID mayores que 128 en los resultados analizados: ninguno

## Conteos principales
- Sesiones en el resumen: 111
- Totales de ensayos por condición:

| Condition | n_total | n_correct | n_complete | n_first_tap |
| --- | --- | --- | --- | --- |
| PSC_550 | 1639 | 836 | 941 | 1328 |
| PSC_550_solo | 662 | 436 | 460 | 558 |
| PSC_850 | 1286 | 892 | 998 | 1110 |
| RIU_550 | 1076 | 572 | 932 | 971 |
| RIU_850 | 1151 | 605 | 1034 | 1031 |

- Filas de unidades y rasters: 6337
- Filas de features de secuencia: 20214
- Unidades únicas de secuencia: 6337
- Filas de fase de secuencia: 2158320

## Cobertura de sesiones
- Sesiones sin resultados de ML: 4
- Sesiones sin ML explicadas por n_rasters=0: 4
- Sesiones sin resultados de ML:
  - 2026/20260303_Gil_4_PSC_RIU_LAP_002
  - 2026/20260305_Gil_4_PSC_RIU_LAP_002
  - 2026/20260319_GIl_4_PSC_RIU_LAP_006
  - 2026/20260319_GIl_4_PSC_RIU_LAP_007

### Diagnóstico de sesiones sin rasters
La selección predeterminada requiere ensayos correctos y con primer tap; tener waveforms extraídas no garantiza que exista una unidad rasterizable.

| Session | SessionDesign | n_trials | n_total | n_correct | n_complete | n_first_tap | n_rasters | diagnosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026/20260303_Gil_4_PSC_RIU_LAP_002 | RIU_parcial | 4 | 4 | 0 | 1 | 1 | 0 | sin ensayos correctos |
| 2026/20260305_Gil_4_PSC_RIU_LAP_002 | PSC_parcial | 10 | 10 | 0 | 7 | 8 | 0 | sin ensayos correctos |
| 2026/20260319_GIl_4_PSC_RIU_LAP_006 | PSC_RIU | 62 | 62 | 0 | 59 | 0 | 0 | sin correctos y sin primer tap |
| 2026/20260319_GIl_4_PSC_RIU_LAP_007 | PSC_550_solo | 25 | 25 | 0 | 24 | 0 | 0 | sin correctos y sin primer tap |

## Grupos de secuencia plausibles

| Condition | SequenceGroup | n |
| --- | --- | --- |
| PSC_550 | baja_modulacion | 35 |
| PSC_550 | secuencia | 4261 |
| PSC_550 | tap_reset | 1411 |
| PSC_850 | baja_modulacion | 22 |
| PSC_850 | secuencia | 3121 |
| PSC_850 | tap_reset | 1408 |
| RIU_550 | baja_modulacion | 505 |
| RIU_550 | secuencia | 2708 |
| RIU_550 | tap_reset | 1114 |
| RIU_850 | baja_modulacion | 452 |
| RIU_850 | secuencia | 2641 |
| RIU_850 | tap_reset | 1092 |

## Auditoría de PCA

| Analysis | Condition | n_states_points | n_units_total | n_units_available_condition | median_trials_per_unit |
| --- | --- | --- | --- | --- | --- |
| PCA compartido mixto | PSC_550 | 160 | 3438 | 5672 | 10.0 |
| PCA compartido mixto | PSC_850 | 160 | 3438 | 4529 | 10.0 |
| PCA compartido mixto | RIU_550 | 40 | 3438 | 3822 | 7.0 |
| PCA compartido mixto | RIU_850 | 40 | 3438 | 3733 | 7.0 |
| PCA global | PSC_550 | 160 | 5672 | 5672 | 10.0 |
| PCA global | PSC_850 | 160 | 4529 | 4529 | 10.0 |
| PCA global | RIU_550 | 40 | 3822 | 3822 | 7.0 |
| PCA global | RIU_850 | 40 | 3733 | 3733 | 7.0 |
| PCA por condicion | PSC_550 | 160 | 5672 | 5672 | 10.0 |
| PCA por condicion | PSC_850 | 160 | 4529 | 4529 | 10.0 |
| PCA por condicion | RIU_550 | 40 | 3822 | 3822 | 7.0 |
| PCA por condicion | RIU_850 | 40 | 3733 | 3733 | 7.0 |

## Auditoría de figuras
- Archivos PNG revisados: 31
- Archivos PNG sospechosos: 0
## Enlaces del dashboard
- Referencias de archivos del dashboard: 34280
- Referencias faltantes del dashboard: 0

## Resultado
- No se detectaron problemas críticos.
