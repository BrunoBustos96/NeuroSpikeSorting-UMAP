> Documento de uso convertido del PDF original del proyecto. Sus valores y explicaciones se conservan como referencia histórica; para el estado vigente, prevalecen el código y la tabla comparativa de `README.md`.

# NeuroSpikeSorting-UMAP: guía original de uso

Este pipeline procesa registros extracelulares de microelectrodos guardados en el ecosistema de Blackrock Microsystems (.nev, .ns6). Realiza limpieza de señales, detección de espigas desde la señal cruda, spike sorting no supervisado mediante aprendizaje automático (UMAP + HDBSCAN) y análisis de tiempo-frecuencia (Espectrogramas obtenidos por el método de wavelet) para los potenciales locales de campo (LFP).

UMAP (Uniform Manifold Approximation and Projection): Es un algoritmo de Manifold Learning (aprendizaje de variedades). Lo que hace es "aprender" la topología subyacente de los datos en alta dimensión (en este caso los 48 puntos de cada forma de onda) y construir un grafo matemático para proyectarlos en 2D.

HDBSCAN (Hierarchical Density-Based Clustering): Es un algoritmo clásico de Clustering (agrupamiento). En lugar de usar reglas fijas (como un simple filtro de amplitud), el algoritmo evalúa la densidad espacial de los puntos y "aprende" por sí solo dónde están los grupos reales y qué puntos son simplemente ruido de fondo.

- 0. Requisitos previos y dependencias
Para que este pipeline funcione correctamente, el entorno de Python debe tener instaladas ciertas librerías científicas y, muy importante, contar con los módulos nativos de Blackrock Microsystems.

## A. Dependencias de Blackrock (Crítico)

El código utiliza las librerías oficiales de Blackrock para leer los archivos .nev y .ns6. Estas no se instalan vía pip, sino que son scripts sueltos. Debes asegurarte de tener los siguientes dos archivos:

- 1. brpylib.py
- 2. brMiscFxns.py

¿Dónde deben estar? Tienes dos opciones para que el pipeline los encuentre:

- Opción recomendada: Colocar ambos archivos exactamente en la misma carpeta
donde tienes guardado este script principal (sorting_Hugo_v2.py). Python siempre busca dependencias primero en su propio directorio.
- Opción alternativa (rutas absolutas): Si prefieres tener las librerías en una carpeta
centralizada (ej. un disco duro externo), debes modificar la línea 29 del script para apuntar a esa carpeta:

lib_path = '/Ruta/A/Tus/Librerias/Blackrock' if lib_path not in sys.path: sys.path.append(lib_path)

## B. Entorno de Python (librerías de terceros)

Se recomienda utilizar un entorno virtual (Conda o venv) con Python 3.9 o superior. Debes instalar los siguientes paquetes. Desde la terminal, puedes ejecutar:

pip install numpy pandas scipy matplotlib seaborn pip install pywavelets pip install umap-learn hdbscan

Nota para usuarios de Mac (Apple Silicon - M1/M2/M3): La instalación de umap-learn y hdbscan instalará automáticamente numba. El código se puede optimizar (n_jobs: 1) para evitar conflictos de compilación LLVM en esta arquitectura.

- 1. Estructura de directorios requerida
Para que el pipeline funcione de manera iterativa y automatizada, los datos deben estar estructurados estrictamente de la siguiente manera antes de ejecutar el código:

RAW_ROOT/ (Ej. RAW_ROOT/)
├- Sesion_01/
│ ├-- archivo.mat (Datos psicofísicos y marcas de tiempo)
│ ├-- archivo.nev (Espigas extraídas online por el Blackrock)
│ └── archivo.ns6 (Señal cruda continua a 30 kHz)
├- Sesion_02/
│ ├-- ...

- 2. Parámetros principales de configuración
Esta sección del código es donde el usuario dicta el comportamiento del pipeline.

## A. Modos de operación

- DATA_SOURCE ("NEV" o "NS6"):
  - "NEV": Procesamiento rápido. Toma las espigas ya detectadas por el
sistema de adquisición en vivo. Ignora el LFP.
  - "NS6": Procesamiento profundo (Raw). Abre la señal continua a 30 kHz.
Permite modificar el umbral del filtro pasabanda a discreción y también permite extraer las oscilaciones (LFP).
- PROCESS_LFP (True o False): Si está en True (y DATA_SOURCE = "NS6"), se extraerán los
LFP, se calcularán y graficarán los espectrogramas por el método de Wavelet.

## B. Parámetros de extracción desde Raw (NS6)

- SAMPLING_RATE = 30000.0 : Frecuencia de muestreo nativa del hardware (30 kHz).
- NS6_THRESHOLD_MULTIPLIER = 4.5: Umbral de detección de espigas. El script calcula
el ruido basal del electrodo usando la Desviación Absoluta de la Mediana (MAD). Una espiga se detecta solo si la señal cruza 4.5 veces este ruido basal. Por ejemplo

bajarlo a 3.5 detecta más espigas pequeñas; subirlo a 5.5 aísla solo neuronas dominantes.
- SPIKE_WINDOW_MS = (-0.5, 1.1): Tamaño de la "foto" de la espiga en milisegundos.
  - Cálculo de puntos: A 30 kHz, hay 30 puntos de muestreo por cada
milisegundo.
  - 0.5 ms pre-pico = 15 puntos.
  - 1.1 ms post-pico = 33 puntos.
  - Total: Se usan 48 puntos de tiempo para reconstruir la forma de onda de
cada espiga.
- refractory_ms = 1.5 (interno en la función): Período refractario. Si ocurren dos cruces
de umbral en menos de 1.5 ms, el código asume que es la misma espiga y evita registrarla dos veces.

## C. Parámetros de LFP y Wavelets

- LFP_TARGET_FS = 1000 : El LFP se "decima" (reduce) de 30,000 Hz a 1,000 Hz. Esto
salva drásticamente la memoria RAM sin perder información de oscilaciones relevantes (el límite de Nyquist permite analizar hasta 500 Hz).
- LFP_FREQ_RANGE = (5, 150): El espectro de interés (Hz). Cubre bandas Theta, Alfa,
Beta y Gamma.
- LFP_N_FREQS = 80: El número de resoluciones de frecuencia (bins logarítmicos) a
calcular. Mayor número = mayor suavidad visual, pero mayor costo computacional.
- LFP_WAVELET = 'cmor1.5-1.0': La Wavelet Compleja de Morlet. Parámetros óptimos
(ancho de banda 1.5, frecuencia central 1.0) para balancear la precisión en el tiempo frente a la precisión en la frecuencia en señales neurofisiológicas.
- LFP_TIME_WINDOW = (-4.0, 4.0): La ventana (en segundos) alrededor del evento de
interés (ej. Estímulo) para graficar el espectrograma.

Es importante mencionar que todos estos parámetros son un estándar en el análisis de LFP y deben ajustarse a las necesidades del usuario.

## D. Parámetros de clustering (Machine learning no supervisado adaptado a
Spike Sorting)

El aislamiento de unidades (Spike Sorting) se realiza en dos etapas matemáticas: reducción de dimensionalidad topológica (UMAP) y agrupamiento espacial basado en densidad (HDBSCAN).

- 1. UMAP_PARAMS: Transformando 48 puntos temporales a 2 dimensiones.

- n_components: 2. Define el espacio de salida. Comprime la forma de onda de la
espiga de 48 dimensiones a solo 2 coordenadas (X, Y) para facilitar el clustering y la visualización.
- n_neighbors: 25. Controla el balance entre la estructura local y global de los
datos. Un valor bajo (ej. 5) se enfocará en diferencias minúsculas (riesgo de dividir una misma neurona en varios pedazos). Un valor de 25 permite ver el panorama

general de cada "nube" de espigas manteniendo separados los distintos tipos de neuronas.
- min_dist: 0.0. Define cuán apretados se permite que estén los puntos en el
espacio 2D. Al setearlo en 0.0, obligamos a UMAP a colapsar las espigas idénticas unas exactamente sobre otras. Esto crea "manchas" densas súper compactas que son ideales para que HDBSCAN las encuentre luego.
- metric: 'manhattan'. La forma de medir la "distancia" (diferencia) entre dos
formas de onda. En series temporales de alta dimensión, la distancia Manhattan (L1) es mucho más robusta que la Euclidiana (L2) porque es menos sensible a un solo punto de ruido extremo (ej. un artefacto de alta frecuencia en un milisegundo de la espiga).
- random_state: 42. Semilla de aleatoriedad. Garantiza que si corres la misma
sesión dos veces, el mapa 2D resultante sea exactamente idéntico (reproducibilidad científica).
- low_memory: True. Fuerza al algoritmo a utilizar aproximaciones matemáticas que
consumen menos RAM, algo vital cuando se procesan cientos de miles de espigas en un ordenador personal.
- n_jobs: -1. Hilos de procesamiento (valor de -1 quiere decir que usa todos).
Crucial: En arquitecturas ARM (Mac Apple Silicon), debe mantenerse en 1 para evitar un Segmentation Fault por conflictos de compilación en C++. En servidores Linux (Superclusters), se puede cambiar a -1 para usar todos los núcleos disponibles.

Nota de Lucas: yo trabajo con una macbook pro y generalmente el parámetro n_jobs lo tengo seteado para que use todos los nucleos (-1), sin embargo me he encontrado con cluster superdensos donde la RAM se dispara astronómicamente y por protección de la arquitectura de los procesadores de mac, se activa el reinicio del kernel automáticamente, lo cual es un dolor de cabeza. No es frecuente, pero sugiero fuertemente correr este pipeline en una PC con más de 16 GB de RAM (idealmente).

- 2. HDBSCAN_PARAMS: Encontrando las Neuronas en el mapa 2D.

- min_cluster_size: 35. El tamaño mínimo absoluto para que un grupo sea
considerado una neurona. Si una nube tiene 34 espigas, será clasificada como ruido basal (etiqueta -1). Evita que ráfagas cortas de artefactos se clasifiquen como unidades aisladas.
- min_samples: 55. Controla cuán "conservador" es el algoritmo. Al ser mayor que
el min_cluster_size, obliga al algoritmo a ser muy estricto: solo las espigas que estén en el corazón (el núcleo más denso) de la nube serán etiquetadas como la neurona. Las espigas en los bordes difusos de la nube serán enviadas a la papelera de ruido (-1), garantizando unidades mucho más limpias y puras (Single Units reales).
- cluster_selection_epsilon: 0.15. Un umbral de fusión. Si HDBSCAN
encuentra dos núcleos densos de espigas, pero la distancia entre ellos en el mapa UMAP es menor a 0.15, los fusionará en una sola neurona. Esto es el seguro de vida contra el over-splitting (evita que la varianza natural de amplitud de una misma neurona genere dos clústeres separados).
- allow_single_cluster: False. En registros extracelulares in vivo, un electrodo
capta ruido de fondo MÁS la actividad de las neuronas cercanas. Si esto fuera

True, el algoritmo podría equivocarse y decir "todo lo que grabaste es una sola neurona gigante". Al ponerlo en False, obligamos a la matemática a buscar "islas" separadas del mar de ruido.

🛠 3. Cómo opera la Limpieza y Reconstrucción de Señales Paso 1: Aislamiento frecuencial (Filtros Butterworth)

Si se usa el .ns6, la señal cruda pasa por filtros Butterworth de fase cero ( sosfiltfilt), lo que garantiza que las ondas no se desplacen en el tiempo:

- Para LFP: Filtro pasabanda de 1 a 200 Hz (Orden 3).
- Para Espigas: Filtro pasabanda de 300 a 6000 Hz (Orden 4) para eliminar
fluctuaciones lentas y dejar solo los "disparos" agudos.

Paso 2: Suavizado analítico (Denoising)

- Función: spike_denoiser (utilizando Filtro Savitzky-Golay).
- A cada espiga extraída (vector de 48 puntos) se le aplica un suavizado polinómico
(ventana de 5 puntos, polinomio de grado 3). Esto elimina el "micro-ruido" de alta frecuencia montado sobre la espiga, preservando la altura y forma real del potencial de acción.

Paso 3: Alineación sub-milisegundo (Alignment)

- Función: spike_aligner.
- El error de digitalización hace que el pico de la espiga no siempre caiga en la
muestra exacta de tiempo. El código realiza un upsampling de 8x utilizando interpolación PCHIP (PchipInterpolator).
- Luego, busca el mínimo global de la espiga hiper-resolucionada y la re-alinea al
centro aplicando un desplazamiento circular (np.roll).
- Se le aplica una ventana de Tukey a los extremos para llevar la señal a cero y evitar
artefactos, y luego se devuelve a sus 48 puntos originales (downsampling).

- 4. Flujo Principal de Trabajo
- 1. Análisis psicométrico (mat): El código abre el archivo de MATLAB del experimento.
Mapea todos los eventos y traduce la columna de la "Tarea" ( task) a clases experimentales genéricas (Clase 1, Clase 2, etc.) que se guardarán en un archivo central psychometrics.csv.
- 2. Generación de LFP continuo: Se genera y guarda un archivo LFP_continuous.npy por
cada electrodo en float32 para ahorrar espacio.
- 3. Cálculo de TFR (Espectrogramas): El código recorta el LFP_continuous en ventanas
específicas (ensayos) basadas en el .mat (ALIGN_EVENT). Calcula la potencia Wavelet

para cada ensayo, y luego hace un promedio por Clase Experimental. El resultado final se expresa en decibelios (dB) para normalizar las diferencias de amplitud y se guarda como una imagen gráfica.
- 4. Extracción dinámica y válvula RAM: El .ns6 se procesa estrictamente canal por
canal (utilizando elec_ids=[elect_num]). Después de extraer el LFP y los Spikes de un canal, se escriben en el disco duro y se fuerza una limpieza agresiva de memoria (gc.collect()).
- 5. Spike Sorting (UMAP + HDBSCAN): Se cargan los Waveforms.csv preprocesados.
UMAP simplifica la topología de los datos (de 48 a 2 dimensiones), y HDBSCAN dibuja las fronteras de los clústeres.
- 6. Filtro Inteligente V8: Los clústeres encontrados por la IA deben validar su calidad.
El código revisa su Tasa de Disparo (Firing Rate) en la ventana activa (FILTER_WINDOW = [-4, 4]). Si su Tasa Promedio o Tasa Pico (por ventana de tiempo) es menor a MIN_HZ_THRESHOLD (2.0 Hz), la "neurona" se descarta como artefacto
  - ruido basal. Nota de Lucas: se llama “V8” porque hubo 7 versiones anteriores.

- 5. Salidas (Outputs generados)
En la carpeta final PROCESSED_ROOT/Sesion_XX/eXX/ , se encontrará:

- 1. UMAP_Space.png: Un mapa en 2D de todas las espigas del electrodo. Los colores
distintos (distintos de rosa oscuro) indican las diferentes neuronas putativas encontradas.
- 2. Neuron_X_Data.csv: Una matriz inmensa que contiene todo el historial de la
psicofísica trial-por-trial acoplado con los tiempos de disparo precisos de ESA neurona específica.
- 3. Neuron_X_RasterPSTH.png:
  - Raster (Arriba): Cada línea es un ensayo, ordenado y coloreado por clase
experimental. Cada "palito" vertical es un potencial de acción.
  - PSTH (Abajo): Histograma Peri-Estímulo (Peri-Stimulus Time Histogram).
Una curva continua que muestra la dinámica promedio de la Tasa de Disparo en Hz a lo largo del tiempo, calculada mediante una ventana causal (PSTH_WIN = 0.20 seg y paso de 0.05 seg) para cada condición experimental o clase.
- 4. Carpeta LFP_Analysis/eXX/: Contiene los espectrogramas (Spectrogram_C1.png, etc.)
alineados temporalmente con los Rasters para cada clase experimental.

Archivos Intermedios de Extracción (El Puente al Sorting)

Antes de que el algoritmo de inteligencia artificial separe las neuronas, la fase de extracción genera tres archivos .csv fundamentales por cada electrodo válido (dentro de PROCESSED_ROOT/Sesion_XX/eXX/). Estos archivos son el puente de datos estandarizado entre el procesamiento de señales y el clasificador automático:

- Waveforms.csv: Una matriz bidimensional donde cada fila representa una espiga
detectada y las columnas son sus 48 puntos de voltaje en el tiempo. Estas ondas ya han pasado por el filtro pasabanda, el suavizado analítico (denoising) y la alineación sub-milisegundo. Es la "foto" limpia que UMAP utilizará para encontrar las topologías y agrupar.
- STime.csv: Un vector unidimensional que contiene la marca de tiempo absoluta
(timestamp) exacta en la que ocurrió cada espiga registrada en Waveforms.csv. Estos tiempos se mantienen en la resolución nativa del hardware (30 kHz).
- STrial.csv: Un vector del mismo tamaño que el anterior, pero en lugar de
tiempos, contiene el número de ensayo (trial) correspondiente a cada espiga. El script calcula esto cruzando los tiempos de disparo (STime) con los intervalos de inicio y fin de cada ensayo dictados por el archivo .mat. Si el valor es 1, la espiga ocurrió durante el Ensayo 1; si es 2, en el Ensayo 2, etc. (Las espigas fuera de los ensayos válidos son filtradas y descartadas automáticamente para mantener la limpieza de los datos).
