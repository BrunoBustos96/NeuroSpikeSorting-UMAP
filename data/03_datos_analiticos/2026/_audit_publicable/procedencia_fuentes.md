# Procedencia de espigas y tipos de canal

## Fuente de espigas

El código de sorting fija `DATA_SOURCE="NS6"`. Las 111 sesiones con resultados tienen marcadores de extracción por electrodo y salidas de sorting; el catálogo asigna `fuente_espigas="NS6"` a sus unidades. No se encontró una sesión activa de resultados marcada como `NEV`.

Los `.ns6` de 2026 están disponibles en el volumen externo montado, bajo `datosGil/2026`; no se distribuyen en este repositorio. Cinco sesiones pendientes no tienen `.nev` ni `.ns6` en esa ubicación. No se calcularon MD5 nuevos de las fuentes NS6.

## Cabecera NS6 inspeccionada de 2026

Se leyó solo la cabecera de `20260227_Gil_4_PSC_RIU_LAP_001.ns6` el 2026-11-26 mediante `brpylib.NsxFile`. Contiene 67 canales; los IDs neurales presentes son 1–32 y 97–128. Los IDs 257–259 son entradas analógicas:

| ElectrodeID | Etiqueta | Tipo | Conector físico | Unidades | Clasificación |
|---:|---|---|---:|---|---|
| 257 | `ainp1` | `CC` | 9 | mV | entrada analógica |
| 258 | `ainp2` | `CC` | 9 | mV | entrada analógica |
| 259 | `ainp3` | `CC` | 9 | mV | entrada analógica |

Se encontraron 1,113 unidades UMAP en esos canales: e257 = 203, e258 = 719 y e259 = 191. El catálogo las conserva con `canal_tipo="analogico"` e `is_neural=false`. Los análisis publicados excluyen `ElectrodeID > 128`; los resultados fuente no se borraron.

## Sesiones sin archivos de unidad

En las cuatro sesiones siguientes no hay `Neuron_*_Data.csv`. El resumen registra cero ensayos correctos en las cuatro. Con el modo predeterminado `correct`, la selección de ensayos queda vacía y el código no llega a generar salidas de unidad; no hay evidencia de un error de sorting en las salidas existentes.

Las cuatro tienen marcadores de extracción (67 por sesión) y resultados `labels_umap.npy` en 67, 62, 67 y 60 electrodos, respectivamente.

| Sesión local | Ensayos | Correctos | Con primer tap |
|---|---:|---:|---:|
| `20260303_Gil_4_PSC_RIU_LAP_002` | 4 | 0 | 1 |
| `20260305_Gil_4_PSC_RIU_LAP_002` | 10 | 0 | 8 |
| `20260319_GIl_4_PSC_RIU_LAP_006` | 62 | 0 | 0 |
| `20260319_GIl_4_PSC_RIU_LAP_007` | 25 | 0 | 0 |
