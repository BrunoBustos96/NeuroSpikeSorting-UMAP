#!/bin/bash
# =============================================================================
# Instalación de NeuroSpikeSorting-UMAP
# Para: Apple Silicon M1/M2/M3/M4 Pro/Max con macOS
# =============================================================================

set -e  # Salir si hay error

echo "🔧 === INSTALACIÓN NeuroSpikeSorting-UMAP ==="
echo ""

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# =============================================================================
# PASO 1: Verificar y instalar Homebrew
# =============================================================================
echo -e "${BLUE}[1/4] Verificando Homebrew...${NC}"

if ! command -v brew &> /dev/null; then
    echo -e "${YELLOW}Homebrew no encontrado. Instalando...${NC}"
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
else
    echo -e "${GREEN}✓ Homebrew ya instalado${NC}"
fi

# Agregar homebrew al PATH si es necesario
eval "$(/opt/homebrew/bin/brew shellenv)"

# =============================================================================
# PASO 2: Instalar dependencias del sistema con Homebrew
# =============================================================================
echo -e "${BLUE}[2/4] Instalando dependencias del sistema con Homebrew...${NC}"

# Python 3.11 optimizado para Apple Silicon
echo "  → Instalando Python 3.11..."
brew install python@3.11

# Qt Framework (para qtpy)
echo "  → Instalando Qt5..."
brew install qt@5

# Librerías de optimización numérica
echo "  → Instalando OpenBLAS y LAPACK..."
brew install openblas lapack

echo -e "${GREEN}✓ Dependencias del sistema instaladas${NC}"

# =============================================================================
# PASO 3: Crear entorno virtual
# =============================================================================
echo -e "${BLUE}[3/4] Creando entorno virtual con Python 3.11...${NC}"

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

if [ -d "$SCRIPT_DIR/venv" ]; then
    echo -e "${YELLOW}Directorio venv ya existe. Removiendo...${NC}"
    rm -rf "$SCRIPT_DIR/venv"
fi

# Detectar ruta de Python (Apple Silicon vs Intel)
if [ -f "/opt/homebrew/bin/python3.11" ]; then
    PYTHON_PATH="/opt/homebrew/bin/python3.11"
elif [ -f "/usr/local/bin/python3.11" ]; then
    PYTHON_PATH="/usr/local/bin/python3.11"
else
    echo -e "${RED}✗ Python 3.11 no encontrado. Verifica la instalación de Homebrew.${NC}"
    exit 1
fi

$PYTHON_PATH -m venv "$SCRIPT_DIR/venv"
source "$SCRIPT_DIR/venv/bin/activate"

echo -e "${GREEN}✓ Entorno virtual creado en $SCRIPT_DIR/venv${NC}"

# =============================================================================
# PASO 4: Instalar dependencias Python con optimizaciones ARM64
# =============================================================================
echo -e "${BLUE}[4/4] Instalando paquetes Python con optimizaciones...${NC}"

# Actualizar pip y herramientas
python -m pip install --upgrade pip wheel setuptools

# Detectar rutas de OpenBLAS y LAPACK
if [ -d "/opt/homebrew/opt/openblas" ]; then
    OPENBLAS_PATH="/opt/homebrew/opt/openblas"
else
    OPENBLAS_PATH="/usr/local/opt/openblas"
fi

if [ -d "/opt/homebrew/opt/lapack" ]; then
    LAPACK_PATH="/opt/homebrew/opt/lapack"
else
    LAPACK_PATH="/usr/local/opt/lapack"
fi

# Instalar con flags de optimización para Apple Silicon
export ARCHFLAGS=-Qunused-arguments
export LDFLAGS="-L$OPENBLAS_PATH/lib -L$LAPACK_PATH/lib"
export CPPFLAGS="-I$OPENBLAS_PATH/include -I$LAPACK_PATH/include"
export LIBRARY_PATH="$OPENBLAS_PATH/lib:$LAPACK_PATH/lib"

echo "  → Instalando librerías científicas..."
pip install --no-cache-dir numpy scipy pandas matplotlib seaborn PyWavelets

echo "  → Instalando ML (UMAP + HDBSCAN)..."
pip install --no-cache-dir umap-learn hdbscan

echo "  → Instalando GUI (PyQt5 + QtPy)..."
pip install --no-cache-dir PyQt5 QtPy

# Instalar desde requirements.txt
echo "  → Instalando desde requirements.txt..."
pip install -r "$SCRIPT_DIR/requirements.txt" --no-cache-dir

echo -e "${GREEN}✓ Todos los paquetes Python instalados${NC}"

# =============================================================================
# VERIFICACIÓN FINAL
# =============================================================================
echo ""
echo -e "${BLUE}=== VERIFICACIÓN FINAL ===${NC}"

python -c "
import sys
print(f'Python: {sys.version}')
print(f'Ejecutable: {sys.executable}')
"

echo ""
echo "Verificando imports..."
python -c "
import numpy as np
import pandas as pd
import scipy
import matplotlib
import pywt
import umap
import hdbscan
import PyQt5
print('✓ Todos los imports funcionan correctamente')
"

echo ""
echo -e "${GREEN}=== ✅ INSTALACIÓN COMPLETADA ===${NC}"
echo ""
echo -e "${YELLOW}Para activar el entorno en futuras sesiones, ejecuta:${NC}"
echo "  source $SCRIPT_DIR/venv/bin/activate"
echo ""
echo -e "${YELLOW}Para ejecutar el pipeline:${NC}"
echo "  python scripts/sorting_Hugo_v2.py"
echo ""
echo -e "${RED}⚠️  IMPORTANTE PARA APPLE SILICON:${NC}"
echo "  - Los parámetros n_jobs están seteados a 1 (no -1)"
echo "  - Esto evita conflictos LLVM y crashes de kernel"
echo "  - Ver: apple_silicon_config.py para más detalles"
echo ""
