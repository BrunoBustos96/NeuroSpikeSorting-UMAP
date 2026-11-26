"""Criterio de canales neuronales confirmado en una cabecera NS6 de 2026.

El archivo 20260227_Gil_4_PSC_RIU_LAP_001.ns6 (leído el 2026-11-26) tiene
67 canales: IDs neurales presentes 1-32 y 97-128, y entradas analógicas 257-259.
El criterio conserva IDs de electrodo hasta 128; el mapa P4 consultado documenta
el subconjunto neural 1-64. La cobertura de todas las adquisiciones debe tratarse
según sus respectivos mapas de hardware.
"""

ELECTRODOS_NEURALES_MAX = 128


def es_canal_neural(electrode_id):
    """Indica si un ID de electrodo está dentro del rango neural 1-128."""
    text = str(electrode_id).strip().lower()
    if text.startswith("e"):
        text = text[1:]
    try:
        value = int(text)
    except (TypeError, ValueError):
        return False
    return 1 <= value <= ELECTRODOS_NEURALES_MAX
