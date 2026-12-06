# Visión por Computadora 2 — lluvia semanal con GOES-16

**Integrantes:** Walter Gabriel Sotelo (a2637), Esteban Leonardo Torres Martín (a2639), Juan Pablo Castellino (a2610). CEIA, Universidad de Buenos Aires.

## Notebooks

| Notebook | Contenido |
|---|---|
| `TP_GOES16_lluvia_semanal.ipynb` | Modelo base: CNN multiescala + ConvGRU, stride vs. MaxPooling. |
| `TP_GOES16_preentrenados.ipynb` | Experimento principal: encoders ResNet-18 y EfficientNet-B0 (ImageNet, `timm`) vs. modelo multiescala desde cero, baselines (frecuencia y climatología mensual), 3 semillas, y extensión con estimación de mm. |

El paper (formato IEEE) está en `paper/` (`paper.tex`, `paper.pdf`, `figs/`). Para compilarlo: `cd paper && pdflatex paper.tex` (dos veces).

### Resultados principales (experimento con preentrenados)

Validación 2024, BCE media de 3 semillas (menor es mejor; la climatología mensual obtiene 0,534):

| Variante | BCE ventana semanal | BCE ventana diaria |
|---|---|---|
| Multiescala desde cero (32 mil parámetros) | 0,523 | **0,510** |
| ResNet-18 aleatorio | 0,521 | 0,516 |
| ResNet-18 ImageNet | 0,544 | 0,534 |
| ResNet-18 ImageNet congelado | 0,542 | 0,545 |
| EfficientNet-B0 ImageNet | 0,546 | 0,542 |

El preentrenamiento en ImageNet no mejora la predicción; en test (12 semanas) ningún modelo supera claramente a la climatología. Detalles en el paper.

Módulos: `modelo_datos.py` (lectura de datos, ventanas, etiquetas, climatología, ConvGRU) y `modelos.py` (arquitecturas, entrenamiento, métricas y latencia). La segunda notebook escribe tablas en `resultados/` y checkpoints en `datos_crnn/modelos/` (ambos fuera de Git).

---

Trabajo práctico de segmentación binaria: con 14 imágenes diarias de las 16 bandas de GOES-16 se predice para cada celda si la lluvia acumulada durante los siete días siguientes alcanza 1 mm. El umbral se puede cambiar en la notebook. Las etiquetas son estimaciones diarias CPC de NOAA; los píxeles sin datos para alguno de los siete días se excluyen de las métricas.

El modelo combina una CNN multiescala (kernels 1×1, 3×3 y 5×5), una ConvGRU y un decoder. Se comparan dos métodos de reducción espacial: convoluciones con stride y MaxPooling. La selección usa validación temporal y se muestra la evaluación de test. La cantidad de épocas y las demás opciones de entrenamiento se configuran al inicio de cada notebook.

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

La descarga se puede reanudar: omite archivos ya existentes. Por defecto exige 50 GiB libres y revisa el crecimiento de Git; ajustar `--min-libre-gib` según la máquina. El producto MCMIPF se obtiene del bucket público `noaa-goes16` de AWS sin credenciales. Algunos días pueden no estar disponibles: la notebook descarta ventanas de entrada incompletas. El tamaño del dataset, las fechas y las métricas pueden cambiar si cambia la cobertura.

2. Iniciar Jupyter desde la raíz del repositorio y abrir `TP_GOES16_lluvia_semanal.ipynb` o `TP_GOES16_preentrenados.ipynb` con el kernel **Python (vision2-goes)**:

```bash
jupyter lab
```

3. Ejecutar las celdas en orden. La notebook descarga automáticamente los archivos anuales de precipitación diaria [CPC Global](https://psl.noaa.gov/data/gridded/data.cpc.globalprecip.html) en `datos_crnn/cpc_diario/`, calcula la normalización solo con entrenamiento y entrena ambos modelos. No se suben datos ni pesos a Git.

### Notebook de backbones en Colab o en local

Para `TP_GOES16_preentrenados.ipynb`, instala `requirements.txt` y ejecuta desde la raíz del proyecto. La primera celda de código descarga desde los enlaces compartidos de Drive tanto en Colab como en local: guarda el ZIP GOES en `datos_crnn/`, extrae las imágenes de las 15 UTC en `datos_crnn/goes_diario/` y guarda los archivos CPC en `datos_crnn/cpc_diario/`. Reutiliza los archivos existentes y verifica que las imágenes extraídas coincidan con el ZIP. Se necesita espacio para el ZIP, su contenido y los archivos CPC; en Colab se pierden al reiniciar el entorno salvo que se use almacenamiento persistente.

La sección de cantidad de lluvia usa un modelo de dos salidas: BCE para ocurrencia y Smooth L1 sobre `log1p(mm)` para cantidad. Softplus asegura cantidades no negativas; el umbral se elige por F1 en validación entre 0,01 y 0,99, con desempate hacia 0,5. El código de este experimento fue reconstruido y requiere una nueva ejecución; los resultados guardados en la notebook son históricos.

Para esta máquina Windows con RTX 2060 y controlador NVIDIA 517.00 se probó un entorno separado con Python 3.11, PyTorch 2.7.1 y CUDA 11.8. Con [uv](https://docs.astral.sh/uv/) instalado, se puede reproducir desde la raíz:

```powershell
uv venv --python 3.11 .venv-gpu
uv pip install --python .venv-gpu\Scripts\python.exe "torch==2.7.1+cu118" "torchvision==0.22.1+cu118" --extra-index-url https://download.pytorch.org/whl/cu118
uv pip install --python .venv-gpu\Scripts\python.exe -r requirements.txt
.venv-gpu\Scripts\python.exe -m ipykernel install --sys-prefix --name vision2-goes-gpu --display-name "Python (vision2-goes GPU)"
```

Selecciona el intérprete `.venv-gpu` como kernel de la notebook. La celda de configuración muestra el dispositivo; si CUDA no está disponible, avisa que se usará CPU. Otras placas o controladores pueden requerir una combinación distinta de PyTorch y CUDA.

## Particiones y evaluación

Entrenamiento: 2018–2023; validación: 2024; test: 2025. Una ventana se descarta si cruza los límites de una partición. La última imagen corresponde a las 15 UTC del día D y la etiqueta a D+1 hasta D+7 (00 UTC de D+1 a 00 UTC de D+8): queda un intervalo de 9 horas entre entrada y etiqueta. El test disponible en el experimento original comprende solo 12 semanas, por lo que no representa necesariamente todo un año. La comparación debe considerar BCE, precisión, recall, F1 e IoU, además de la referencia que siempre predice la clase mayoritaria. Las celdas vecinas están correlacionadas.

CPC es una estimación grillada basada en observaciones y tiene cobertura espacial incompleta. Las métricas se calculan solo sobre píxeles con lluvia válida durante toda la semana. En una corrida anterior, la variante con MaxPooling obtuvo F1 0,801 y recall 0,900 en validación; son resultados orientativos, no una garantía de reproducción exacta entre hardware y versiones.
