# Visión por Computadora 2 — lluvia semanal con GOES-16

Trabajo práctico de segmentación binaria: con 14 imágenes diarias de las 16 bandas de GOES-16 se predice para cada celda si la lluvia acumulada durante los siete días siguientes alcanza 1 mm. El umbral se puede cambiar en la notebook. Las etiquetas son estimaciones diarias CPC de NOAA; los píxeles sin datos para alguno de los siete días se excluyen de las métricas.

El modelo combina una CNN multiescala (kernels 1×1, 3×3 y 5×5), una ConvGRU y un decoder. Se comparan dos métodos de reducción espacial: convoluciones con stride y MaxPooling. La selección usa validación temporal y se muestra la evaluación de test. Se usan cinco épocas por variante como configuración inicial.

## Requisitos

Python 3.10 o posterior, conexión a Internet y espacio en disco. Las capturas originales son grandes: se descarga temporalmente una por día y se conserva una versión reducida. Las descargas de CPC ocupan varios cientos de MB. Para usar GPU, instalar PyTorch según las instrucciones de [PyTorch](https://pytorch.org/get-started/locally/).

## Preparación

Desde la raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name vision2-goes --display-name "Python (vision2-goes)"
```

1. Descargar y reducir las imágenes a la grilla incluida (`cpc_grilla.nc`). La notebook usa imágenes de las 15 UTC. El intervalo indicado reproduce la cobertura utilizada en el experimento; la descarga completa requiere tiempo y espacio:

```bash
python descargar_goes_diario.py --grilla cpc_grilla.nc --inicio 2018-01-01 --fin 2025-04-07 --hora 15
```

La descarga se puede reanudar: omite archivos ya existentes. Cada captura de disco completo pesa unos 360 MB: se baja a un temporal, se recorta a la región, se reduce y se borra, así que el período completo transfiere unos 950 GB pero ocupa unos 550 MB en disco. `--procesos` (4 por defecto) define cuántos días se procesan en paralelo; con unos 450 Mbps el período completo tarda alrededor de 5 horas. Por defecto exige 10 GiB libres (`--min-libre-gib`). Funciona en Linux, macOS y Windows. El producto MCMIPF se obtiene del bucket público `noaa-goes16` de AWS sin credenciales. Algunos días pueden no estar disponibles: la notebook descarta ventanas de entrada incompletas. El tamaño del dataset, las fechas y las métricas pueden cambiar si cambia la cobertura.

2. Iniciar Jupyter desde la raíz del repositorio y abrir `TP_GOES16_lluvia_semanal.ipynb` con el kernel **Python (vision2-goes)**:

```bash
jupyter lab
```

3. Ejecutar las celdas en orden. La notebook descarga automáticamente los archivos anuales de precipitación diaria [CPC Global](https://psl.noaa.gov/data/gridded/data.cpc.globalprecip.html) en `datos_crnn/cpc_diario/`, calcula la normalización solo con entrenamiento y entrena ambos modelos. No se suben datos ni pesos a Git.

## Backbones preentrenados

`TP_GOES16_preentrenados.ipynb` usa los mismos datos y particiones, pero reemplaza el encoder entrenado desde cero por backbones preentrenados en ImageNet ([timm](https://github.com/huggingface/pytorch-image-models)). Compara cinco variantes con varias semillas:

| Variante | Qué mide |
|---|---|
| `multiescala_desde_cero` | modelo de la notebook original (referencia) |
| `resnet18_aleatorio` | ResNet-18 con pesos aleatorios (control) |
| `resnet18_imagenet` | ResNet-18 preentrenado con ajuste fino: aporte del preentrenamiento |
| `resnet18_imagenet_congelado` | ResNet-18 preentrenado congelado: ajustar o no el encoder |
| `efficientnet_b0_imagenet` | EfficientNet-B0 preentrenado: alternativa con menos operaciones |

El encoder procesa cada día con los mismos pesos (primera convolución adaptada a 16 bandas), una ConvGRU resume los 14 días en el nivel más profundo y un decoder tipo U-Net recupera la grilla de 0,5°. La primera ejecución descarga los pesos de ImageNet desde Hugging Face.

Cada variante se entrena con dos cantidades de datos (`PASOS_TRAIN`): una ventana por semana (287 ventanas, como la notebook original) y una por día (unas 7 veces más, solapadas). Validación y test usan siempre una ventana por semana. Además de la frecuencia constante, se compara contra una **climatología mensual** por celda calculada con 2018–2023: la columna `BSS_clima` (Brier skill score) es positiva solo si el modelo mejora sobre esa climatología, es decir, si aprovecha las imágenes.

Los checkpoints quedan en `datos_crnn/modelos/` y las tablas de validación y test en `resultados/`. Con tres semillas se entrenan 30 modelos; para una prueba rápida, dejar una sola semilla en `SEMILLAS` y solo `PASOS_TRAIN = [7]`.

Código compartido:

- `modelo_datos.py`: lectura de GOES y CPC, ventanas semanales, climatología, normalización y dataset en memoria.
- `modelos.py`: modelo original, modelo con encoder preentrenado, entrenamiento, métricas y latencia.

## Particiones y evaluación

Entrenamiento: 2018–2023; validación: 2024; test: 2025. Una ventana se descarta si cruza los límites de una partición. La última imagen corresponde a las 15 UTC del día D y la etiqueta a D+1 hasta D+7 (00 UTC de D+1 a 00 UTC de D+8): queda un intervalo de 9 horas entre entrada y etiqueta. El test disponible en el experimento original comprende solo 12 semanas, por lo que no representa necesariamente todo un año. La comparación debe considerar BCE, precisión, recall, F1 e IoU, además de la referencia que siempre predice la clase mayoritaria. Las celdas vecinas están correlacionadas.

CPC es una estimación grillada basada en observaciones y tiene cobertura espacial incompleta. Las métricas se calculan solo sobre píxeles con lluvia válida durante toda la semana. En una corrida anterior, la variante con MaxPooling obtuvo F1 0,801 y recall 0,900 en validación; son resultados orientativos, no una garantía de reproducción exacta entre hardware y versiones.
