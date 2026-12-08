"""Demo interactiva: ¿lloverá al menos 1 mm la próxima semana? Predicción con 14 días de GOES-16.

Desde la raíz del repositorio, después de generar el paquete con demo/preparar_demo.py:

    python demo/app.py            # abre http://127.0.0.1:7860
    python demo/app.py --no-abrir --puerto 7861
"""
import argparse
import base64
from functools import lru_cache
import io
from pathlib import Path
import statistics
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from lluvia_cantidad import separar_salidas  # noqa: E402
from modelos import crear_modelo, metricas, sincronizar  # noqa: E402

PAQUETE = RAIZ / 'demo' / 'paquete'
if not (PAQUETE / 'semanas_test.npz').exists():
    sys.exit('Falta el paquete de la demo: ejecutar primero  python demo/preparar_demo.py')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
NOMBRE_DEVICE = torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else DEVICE.type.upper()
DATOS = dict(np.load(PAQUETE / 'semanas_test.npz'))
LAT, LON = DATOS['lat'], DATOS['lon']
EXTENSION = [LON.min() - 0.25, LON.max() + 0.25, LAT.min() - 0.25, LAT.max() + 0.25]

# Colores compartidos con las figuras de la notebook.
SIN_DATO = '#bdbdbd'
PALETA_PROB = plt.get_cmap('Blues').copy()
PALETA_PROB.set_bad(SIN_DATO)
PALETA_OBS = ListedColormap(['#f4f4f4', '#2370cd']).with_extremes(bad=SIN_DATO)
CORTES_MM = [1, 10, 30, 60]
COLORES_MM = ['#fafafa', '#56b4e9', '#009e73', '#e69f00', '#89215e']
ETIQUETAS_MM = ['<1 mm', '1–10', '10–30', '30–60', '≥60']
PALETA_MM = ListedColormap(COLORES_MM).with_extremes(bad=SIN_DATO)
COLORES_ERROR = ['#fafafa', '#ce4b14', '#3764aa', '#404040']
ETIQUETAS_ERROR = ['Ambos secos', 'Falsa alarma', 'Lluvia omitida', 'Ambos con lluvia']
PALETA_ERROR = ListedColormap(COLORES_ERROR).with_extremes(bad=SIN_DATO)
MESES = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre',
         'noviembre', 'diciembre']


def cargar_modelo(archivo):
    guardado = torch.load(archivo, map_location='cpu')
    modelo = crear_modelo(guardado['config'])
    modelo.load_state_dict(guardado['estado'])
    return modelo.to(DEVICE).eval(), guardado


MODELOS = {}
for clave in ('multiescala', 'resnet18_imagenet', 'resnet18_aleatorio'):
    modelo, guardado = cargar_modelo(PAQUETE / 'modelos' / f'{clave}.pt')
    MODELOS[guardado['nombre']] = modelo
MODELO_CANTIDAD, _ = cargar_modelo(PAQUETE / 'modelos' / 'cantidad.pt')


def fecha(texto):
    return pd.Timestamp(str(texto)).strftime('%d/%m/%Y')


SEMANAS = {f'Semana del {fecha(i)} al {fecha(f)}': n
           for n, (i, f) in enumerate(zip(DATOS['inicio_semana'], DATOS['fin_semana']))}


def entrada(n):
    x = DATOS['goes'][DATOS['indices'][n]].astype(np.float32)  # [14, 16, lat, lon]
    return torch.from_numpy(x)[None].to(DEVICE)


@torch.no_grad()
def inferir(modelo, x, repeticiones=5):
    """Devuelve la salida y la mediana de la latencia en ms (con sincronización de la GPU)."""
    tiempos = []
    for _ in range(repeticiones):
        sincronizar(DEVICE)
        inicio = time.perf_counter()
        salida = modelo(x)
        sincronizar(DEVICE)
        tiempos.append((time.perf_counter() - inicio) * 1000)
    return salida.cpu(), statistics.median(tiempos)


for modelo in [*MODELOS.values(), MODELO_CANTIDAD]:  # calentamiento: la primera llamada a CUDA es lenta
    inferir(modelo, entrada(0), repeticiones=2)


@lru_cache(maxsize=None)
def animacion(n):
    """GIF con los 14 días de la banda 13 (infrarrojo): las nubes altas y frías se ven blancas."""
    cuadros = []
    for k, d in enumerate(DATOS['indices'][n]):
        fig, ax = plt.subplots(figsize=(4.6, 5.6), dpi=80, layout='constrained')
        im = ax.imshow(DATOS['c13'][d], origin='lower', extent=EXTENSION, cmap='gray_r', vmin=200, vmax=305)
        ax.contour(LON, LAT, DATOS['tierra'].astype(float), levels=[0.5], colors='#f2a600', linewidths=0.8)
        ax.set_title(f'{fecha(DATOS["dias"][d])} · 15 UTC  (día {k + 1} de 14)', fontsize=10)
        ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=ax, shrink=0.75, label='Temperatura de brillo (K)')
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png')
        plt.close(fig)
        cuadros.append(Image.open(buffer).convert('P', palette=Image.ADAPTIVE))
    gif = io.BytesIO()
    cuadros[0].save(gif, format='gif', save_all=True, append_images=cuadros[1:], duration=350, loop=0)
    datos = base64.b64encode(gif.getvalue()).decode()
    return (f'<img src="data:image/gif;base64,{datos}" style="width:100%;max-width:420px" '
            f'alt="Animación de 14 días de la banda 13 de GOES-16">')


def mostrar_animacion(semana):
    return animacion(SEMANAS[semana])


def mapa(ax, valores, valido, paleta, titulo, vmin=0, vmax=1):
    im = ax.imshow(np.where(valido, valores, np.nan), origin='lower', extent=EXTENSION, cmap=paleta,
                   vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_title(titulo, fontsize=11)
    ax.tick_params(labelsize=7)
    return im


def leyenda(ax, colores, etiquetas, columnas=3):
    # Fuera del cálculo de la distribución: si no, las leyendas anchas achican los mapas.
    caja = ax.legend(handles=[Patch(facecolor=c, edgecolor='0.5', label=t) for c, t in zip(colores, etiquetas)],
                     loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=columnas, fontsize=8, frameon=False,
                     handlelength=1.2, columnspacing=0.8)
    caja.set_in_layout(False)


def barra_color(fig, ax, im):
    # Pegada al borde del mapa (coordenadas del eje), no al de la celda de la grilla.
    cax = ax.inset_axes([1.04, 0.12, 0.05, 0.76])
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=7)


def formato(valor, decimales=3):
    return f'{valor:.{decimales}f}'.replace('.', ',')


def predecir(semana, nombre_modelo, umbral):
    n = SEMANAS[semana]
    x = entrada(n)
    logits, latencia = inferir(MODELOS[nombre_modelo], x)
    salida_cantidad, _ = inferir(MODELO_CANTIDAD, x, repeticiones=1)
    _, cantidad_log = separar_salidas(salida_cantidad)
    estimado_mm = torch.expm1(cantidad_log.clamp(max=30))[0, 0].numpy()

    observado = DATOS['etiqueta'][n].astype(float)
    valido = DATOS['mascara'][n]
    acumulado = DATOS['acumulado_mm'][n]
    prob = logits.sigmoid()[0, 0].numpy()
    mes = pd.Timestamp(str(DATOS['inicio_semana'][n])) + pd.Timedelta(days=3)
    clima = DATOS['climatologia'][mes.month - 1]

    y = torch.from_numpy(observado[None, None]).float()
    m = torch.from_numpy(valido[None, None])
    clima_logits = torch.from_numpy(np.log(clima / (1 - clima))[None, None])
    r_modelo, r_clima = metricas(logits, y, m, umbral), metricas(clima_logits, y, m, umbral)
    bss = 1 - r_modelo['Brier'] / r_clima['Brier']

    fig, ejes = plt.subplots(2, 3, figsize=(9.6, 8.6), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.08, hspace=0.15)
    mapa(ejes[0, 0], observado, valido, PALETA_OBS, 'Observado (CPC): lluvia ≥ 1 mm')
    leyenda(ejes[0, 0], ['#f4f4f4', '#2370cd', SIN_DATO], ['Sin lluvia', 'Lluvia ≥ 1 mm', 'Sin dato'])
    im = mapa(ejes[0, 1], prob, valido, PALETA_PROB, 'Probabilidad del modelo')
    barra_color(fig, ejes[0, 1], im)
    predicho = prob >= umbral
    acuerdo = 2 * observado.astype(int) + predicho.astype(int)
    mapa(ejes[0, 2], acuerdo, valido, PALETA_ERROR, f'Máscara (p ≥ {formato(umbral, 2)}) vs. observado',
         vmin=-0.5, vmax=3.5)
    leyenda(ejes[0, 2], COLORES_ERROR, ETIQUETAS_ERROR, columnas=2)
    im = mapa(ejes[1, 0], clima, valido, PALETA_PROB, f'Climatología de {MESES[mes.month - 1]} (sin satélite)')
    barra_color(fig, ejes[1, 0], im)
    mapa(ejes[1, 1], np.digitize(acumulado, CORTES_MM), valido, PALETA_MM, 'Acumulado observado (mm)',
         vmin=-0.5, vmax=4.5)
    mapa(ejes[1, 2], np.digitize(estimado_mm, CORTES_MM), valido, PALETA_MM, 'Acumulado estimado (mm)',
         vmin=-0.5, vmax=4.5)
    fig.legend(handles=[Patch(facecolor=c, edgecolor='0.5', label=t) for c, t in zip(COLORES_MM, ETIQUETAS_MM)],
               loc='outside lower center', ncol=5, fontsize=8, frameon=False, handlelength=1.2,
               title='Acumulado semanal (mm)', title_fontsize=8)
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=110, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    imagen = Image.open(buffer)
    imagen.load()

    mae = np.abs(estimado_mm - acumulado)[valido].mean()
    filas = [('BCE (menor es mejor)', 'BCE'), ('Brier (menor es mejor)', 'Brier'),
             (f'F1 (umbral {formato(umbral, 2)})', 'F1'), ('IoU', 'IoU')]
    tabla = '\n'.join(f'| {etiqueta} | {formato(r_modelo[k])} | {formato(r_clima[k])} |' for etiqueta, k in filas)
    inicio_entrada = fecha(DATOS['dias'][DATOS['indices'][n][0]])
    fin_entrada = fecha(DATOS['dias'][DATOS['indices'][n][-1]])
    resumen = f"""
### {semana}
**{nombre_modelo}**
Imágenes del {inicio_entrada} al {fin_entrada} → lluvia de los 7 días siguientes.

| Métrica | Modelo | Climatología |
|---|---|---|
{tabla}

Lluvia en el mapa: **{formato(100 * predicho[valido].mean(), 0)} %** predicha · **{formato(100 * observado[valido].mean(), 0)} %** observada.

> **BSS frente a la climatología: {'+' if bss >= 0 else '−'}{formato(abs(bss))}**
> {'Mejor' if bss > 0 else 'Peor'} que la climatología esta semana.

Acumulado en mm (modelo de dos salidas): MAE {formato(mae, 1)} mm.
Inferencia: **{formato(latencia, 1)} ms** en {NOMBRE_DEVICE} (14 días → 1 mapa).
"""
    return imagen, resumen


def tabla_resultados():
    val = pd.read_csv(RAIZ / 'resultados' / 'preentrenados_validacion.csv')
    test = pd.read_csv(RAIZ / 'resultados' / 'preentrenados_test.csv')
    nombres = {'multiescala_desde_cero': 'Multiescala desde cero', 'resnet18_aleatorio': 'ResNet-18 sin preentrenar',
               'resnet18_imagenet': 'ResNet-18 ImageNet', 'resnet18_imagenet_congelado': 'ResNet-18 ImageNet congelado',
               'efficientnet_b0_imagenet': 'EfficientNet-B0 ImageNet',
               'climatologia_mensual_train': 'Climatología mensual (sin satélite)',
               'referencia_frecuencia_train': 'Frecuencia constante (sin satélite)'}
    filas = []
    for variante, nombre in nombres.items():
        v, t = val[val.variante == variante], test[test.variante == variante]
        if v.paso_train.notna().any():
            v, t = v[v.paso_train == 1], t[t.paso_train == 1]
        filas.append({'Variante': nombre, 'BCE validación': round(v.BCE.mean(), 3),
                      'BSS validación': round(v.BSS_clima.mean(), 3), 'BCE test': round(t.BCE.mean(), 3),
                      'BSS test': round(t.BSS_clima.mean(), 3)})
    return pd.DataFrame(filas)


CSS = """
#titulo h1 {margin: 0; font-size: 1.7rem}
#titulo p {margin: 0.15rem 0 0}
#metricas table {width: 100%}
#metricas blockquote {margin: 0.75rem 0; padding: 0.5rem 0.9rem; border-left: 4px solid var(--color-accent)}
#animacion img {display: block; margin: 0 auto}
"""

# Tres columnas a todo el ancho: entrada | mapas | métricas. Los mapas se limitan al alto de la ventana.
with gr.Blocks(title='Lluvia semanal con GOES-16', fill_width=True) as demo:
    gr.Markdown('# ¿Lloverá la próxima semana?\n'
                'Lluvia semanal (≥ 1 mm) sobre Argentina a partir de 14 días de GOES-16 (16 bandas, 15 UTC) · '
                'semanas de test de enero a abril de 2025, nunca vistas en el entrenamiento.',
                elem_id='titulo')
    with gr.Tab('Predicción'):
        with gr.Row():
            semana = gr.Dropdown(list(SEMANAS), value=list(SEMANAS)[0], label='Semana a predecir')
            modelo = gr.Dropdown(list(MODELOS), value=list(MODELOS)[0], label='Modelo')
            umbral = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label='Umbral de decisión',
                               info='Probabilidad mínima para declarar lluvia')
            boton = gr.Button('Predecir', variant='primary', scale=0)
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=280):
                gr.Markdown('**Entrada:** 14 días de la banda 13 (infrarrojo, 10,3 µm)')
                gif = gr.HTML(mostrar_animacion(list(SEMANAS)[0]), elem_id='animacion')
            with gr.Column(scale=5, min_width=520):
                figura = gr.Image(show_label=False, interactive=False, type='pil', height='calc(100vh - 230px)',
                                  buttons=['fullscreen'], elem_id='figura')
            with gr.Column(scale=3, min_width=320):
                resumen = gr.Markdown(elem_id='metricas')
    with gr.Tab('Resultados del experimento'):
        gr.Markdown('### Calidad contra costo (validación 2024, 3 semillas)\n'
                    'Media de tres semillas con ventana de entrenamiento diaria. BSS: mejora del error de Brier '
                    'respecto de la climatología (positivo = mejor que la climatología).')
        with gr.Row(equal_height=False):
            with gr.Column(scale=2):
                gr.Dataframe(tabla_resultados(), interactive=False)
            with gr.Column(scale=3):
                figura_costo = RAIZ / 'paper' / 'figs' / 'cell14_3.png'
                if figura_costo.exists():
                    gr.Image(str(figura_costo), show_label=False, interactive=False, height=480,
                             buttons=['fullscreen'])

    entradas = [semana, modelo, umbral]
    semana.change(mostrar_animacion, semana, gif)
    for evento in (boton.click, semana.change, modelo.change, umbral.release):
        evento(predecir, entradas, [figura, resumen])
    demo.load(predecir, entradas, [figura, resumen])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Demo de lluvia semanal con GOES-16')
    parser.add_argument('--puerto', type=int, default=7860)
    parser.add_argument('--no-abrir', action='store_true', help='No abrir el navegador automáticamente')
    args = parser.parse_args()
    demo.launch(server_name='127.0.0.1', server_port=args.puerto, inbrowser=not args.no_abrir,
                theme=gr.themes.Soft(), css=CSS)
