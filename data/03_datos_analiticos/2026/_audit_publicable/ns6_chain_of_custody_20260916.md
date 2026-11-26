# Cadena de custodia de archivos NS6

## Estado

- Fecha de verificacion: 2026-09-16
- Archivos comparados: 111
- Coincidencias SHA-256: 111/111
- Discrepancias: 0
- Archivos eliminados: 0
- Archivos `.ns6` restantes en `data/2026`: 0

## Copias verificadas

Cada archivo local se comparo contra el archivo con el mismo nombre y sesion en:

`RAW_ROOT/2026`

La copia local fue movida, sin modificar su contenido, a:

`data_ns6_quarantine_20260916/2026/2026/<sesion>/<archivo>.ns6`

La carpeta duplicada `2026/2026` es intencionalmente conservada por ahora para no alterar la trazabilidad del movimiento. Los resultados procesados, archivos `.nev`, tablas, logs y dashboard no fueron modificados.

## Evidencia

- Comparacion original: `ns6_hash_comparison_20260915_201113.csv`
- Log de comparacion original: `ns6_hash_comparison_20260915_201113.log`
- Manifiesto de movimiento: `ns6_quarantine_move_20260916.csv`
- Log de movimiento: `ns6_quarantine_move_20260916.log`
- Verificacion desde cuarentena: `ns6_quarantine_hash_verification_20260916.csv`
- Log de verificacion: `ns6_quarantine_hash_verification_20260916.log`

## Politica de borrado

## Verificacion previa al borrado

- Resultados procesados encontrados: 111 sesiones.
- Dashboard: `data_processed/2026/_dashboard/index.html` presente.
- Resumen principal: `data_processed/2026/_summary/session_summary.csv` presente.
- Verificacion desde cuarentena: 111/111 coincidencias SHA-256.
- El dashboard, resumen, conducta y ML no leen los `.ns6`; estos solo son entradas para repetir el procesamiento bruto.

La cuarentena se conserva hasta autorizar el borrado. El borrado debe limitarse exclusivamente a los 111 archivos `.ns6` dentro de `data_ns6_quarantine_20260916`; no deben eliminarse carpetas de sesion, resultados procesados, `.nev`, tablas, logs ni el manifiesto.
