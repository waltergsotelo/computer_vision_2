# Visión por Computadora 2 — lluvia semanal con GOES-16

**Integrantes:** Walter Gabriel Sotelo (a2637), Esteban Leonardo Torres Martín (a2639), Juan Pablo Castellino (a2610). CEIA, Universidad de Buenos Aires.

## Notebooks

| Notebook | Contenido |
|---|---|
| `TP_GOES16_lluvia_semanal.ipynb` | Modelo base: CNN multiescala + ConvGRU, stride vs. MaxPooling. |
| `TP_GOES16_preentrenados.ipynb` | Experimento principal: encoders ResNet-18 y EfficientNet-B0 (ImageNet, `timm`) vs. modelo multiescala desde cero, baselines (frecuencia y climatología mensual), 3 semillas, y extensión con estimación de mm. |

El paper (formato IEEE) está en `paper/` (`paper.tex`, `paper.pdf`, `figs/`). Para compilarlo: `cd paper && pdflatex paper.tex` (dos veces).

### Resultados principales (experimento con preentrenados)

Validación 2024, BCE media de 3 semillas (menor es mejor; la climatología mensual obtiene 0,534). Corrida guardada en la notebook, en una NVIDIA RTX 5060 Ti:

| Variante | BCE ventana semanal | BCE ventana diaria |
|---|---|---|
| Multiescala desde cero (32 mil parámetros) | 0,527 | **0,512** |
| ResNet-18 aleatorio | **0,523** | 0,514 |
| ResNet-18 ImageNet | 0,540 | 0,531 |
| ResNet-18 ImageNet congelado | 0,543 | 0,543 |
| EfficientNet-B0 ImageNet | 0,546 | 0,550 |

El preentrenamiento en ImageNet no mejora la predicción; en test (12 semanas) ningún modelo supera a la climatología. Las tablas de `resultados/`, las figuras del paper y sus cifras provienen de esa misma corrida. Detalles en el paper.

### Demo interactiva

`demo/app.py` es un prototipo en [Gradio](https://www.gradio.app/) para las 12 semanas de test (enero a abril de 2025):

- **Entrada:** se elige una semana y se ve la animación de los 14 días de la banda infrarroja 13 de GOES-16.
- **Predicción:** se elige el modelo (multiescala elegido, ResNet-18 con ImageNet o ResNet-18 sin preentrenar) y la app muestra:
  - el mapa de probabilidad y su latencia de inferencia;
  - la máscara de lluvia, comparada con lo observado por CPC, según el umbral elegido;
  - la climatología del mes;
  - el acumulado en mm.
- **Métricas de la semana:** BCE, Brier, F1, IoU y BSS contra la climatología.
- **Resultados del experimento:** una segunda pestaña resume la comparación completa.

Requiere haber ejecutado `TP_GOES16_preentrenados.ipynb`, porque usa sus checkpoints. Desde la raíz:

```bash
python demo/preparar_demo.py   # genera demo/paquete/ (unos 38 MB) y verifica que reproduce las métricas de test
python demo/app.py             # abre http://127.0.0.1:7860
```

### Presentación

`presentacion/presentacion_final_lluvia_goes16.html` es la presentación final; se abre en cualquier navegador (flechas para avanzar, `N` para ver las notas del orador). Incluye la demo en video (`presentacion/demo_lluvia_goes16_editado.mp4`). Empieza con una diapositiva sobre el satélite GOES-16: la plataforma, el sensor ABI y sus 16 bandas, y el formato del dataset (un vector de 16 valores por celda, tensor 16 × 70 × 46 por día).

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

La descarga se puede reanudar: omite archivos ya existentes. Cada captura de disco completo pesa unos 360 MB: se baja a un temporal, se recorta a la región, se reduce y se borra, así que el período completo transfiere unos 950 GB pero ocupa unos 550 MB en disco. `--procesos` (4 por defecto) define cuántos días se procesan en paralelo; con unos 450 Mbps el período completo tarda alrededor de 5 horas. Por defecto exige 10 GiB libres (`--min-libre-gib`). Funciona en Linux, macOS y Windows. El producto MCMIPF se obtiene del bucket público `noaa-goes16` de AWS sin credenciales. Algunos días pueden no estar disponibles: la notebook descarta ventanas de entrada incompletas. El tamaño del dataset, las fechas y las métricas pueden cambiar si cambia la cobertura.

2. Iniciar Jupyter desde la raíz del repositorio y abrir `TP_GOES16_lluvia_semanal.ipynb` o `TP_GOES16_preentrenados.ipynb` con el kernel **Python (vision2-goes)**:

```bash
jupyter lab
```

3. Ejecutar las celdas en orden. La notebook descarga automáticamente los archivos anuales de precipitación diaria [CPC Global](https://psl.noaa.gov/data/gridded/data.cpc.globalprecip.html) en `datos_crnn/cpc_diario/`, calcula la normalización solo con entrenamiento y entrena ambos modelos. No se suben datos ni pesos a Git.

### Notebook de backbones en Colab o en local

Para `TP_GOES16_preentrenados.ipynb`, instala `requirements.txt` y ejecuta desde la raíz del proyecto. La primera celda de código descarga desde los enlaces compartidos de Drive tanto en Colab como en local: guarda el ZIP GOES en `datos_crnn/`, extrae las imágenes de las 15 UTC en `datos_crnn/goes_diario/` y guarda los archivos CPC en `datos_crnn/cpc_diario/`. Reutiliza los archivos existentes y verifica que las imágenes extraídas coincidan con el ZIP. Se necesita espacio para el ZIP, su contenido y los archivos CPC; en Colab se pierden al reiniciar el entorno salvo que se use almacenamiento persistente.

Cada variante se entrena con dos cantidades de datos (`PASOS_TRAIN`): una ventana por semana (287) y una por día (unas 7 veces más, solapadas); validación y test usan siempre una ventana por semana. Con tres semillas se entrenan 30 modelos (unos 45 minutos en una RTX 5060 Ti). Para una prueba rápida, dejar una sola semilla en `SEMILLAS` y `PASOS_TRAIN = [7]`. Los checkpoints quedan en `datos_crnn/modelos/`.

La sección de cantidad de lluvia usa un modelo de dos salidas: BCE para ocurrencia y Smooth L1 sobre `log1p(mm)` para cantidad. Softplus asegura cantidades no negativas; el umbral se elige por F1 en validación entre 0,01 y 0,99, con desempate hacia 0,5.

Ejemplo de entorno con GPU probado en Windows con una RTX 2060 (controlador NVIDIA 517.00): Python 3.11, PyTorch 2.7.1 y CUDA 11.8. Con [uv](https://docs.astral.sh/uv/) instalado, se crea desde la raíz:

```powershell
uv venv --python 3.11 .venv-gpu
uv pip install --python .venv-gpu\Scripts\python.exe "torch==2.7.1+cu118" "torchvision==0.22.1+cu118" --extra-index-url https://download.pytorch.org/whl/cu118
uv pip install --python .venv-gpu\Scripts\python.exe -r requirements.txt
.venv-gpu\Scripts\python.exe -m ipykernel install --sys-prefix --name vision2-goes-gpu --display-name "Python (vision2-goes GPU)"
```

Selecciona el intérprete `.venv-gpu` como kernel de la notebook. La celda de configuración muestra el dispositivo; si CUDA no está disponible, avisa que se usará CPU. Otras placas o controladores pueden requerir una combinación distinta de PyTorch y CUDA.

## Particiones y evaluación

Entrenamiento: 2018–2023; validación: 2024; test: 2025. Una ventana se descarta si cruza los límites de una partición. La última imagen corresponde a las 15 UTC del día D y la etiqueta a D+1 hasta D+7 (00 UTC de D+1 a 00 UTC de D+8): queda un intervalo de 9 horas entre entrada y etiqueta. El test disponible en el experimento original comprende solo 12 semanas, por lo que no representa necesariamente todo un año. La comparación debe considerar BCE, precisión, recall, F1 e IoU, además de la referencia que siempre predice la clase mayoritaria. Las celdas vecinas están correlacionadas.

CPC es una estimación grillada basada en observaciones y tiene cobertura espacial incompleta. Las métricas se calculan solo sobre píxeles con lluvia válida durante toda la semana. En la corrida guardada en la notebook (NVIDIA RTX 5060 Ti), la variante con MaxPooling obtuvo BCE 0,534, F1 0,803 y recall 0,910 en validación; son resultados orientativos, no una garantía de reproducción exacta entre hardware y versiones.
