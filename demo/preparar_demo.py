"""Genera el paquete liviano que usa la demo (demo/paquete/).

Requiere los datos completos en datos_crnn/ y los checkpoints que guarda TP_GOES16_preentrenados.ipynb.
Desde la raíz del repositorio:

    python demo/preparar_demo.py

El paquete contiene solo las 12 semanas de test (2025): las 16 bandas GOES ya normalizadas, la banda 13
sin normalizar para la animación, las etiquetas CPC, la climatología mensual y los pesos de los modelos
que muestra la demo. Al final verifica que las predicciones reproduzcan las métricas de test guardadas
en resultados/preentrenados_test.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from modelo_datos import (CANALES_GOES, cargar_goes, climatologia_mensual, construir_ventanas,  # noqa: E402
                          etiqueta_semanal, indexar_goes, leer_cpc, leer_grilla, normalizar_goes)
from modelos import crear_modelo, metricas  # noqa: E402

DATOS = RAIZ / 'datos_crnn'
PESOS = DATOS / 'modelos'
SALIDA = RAIZ / 'demo' / 'paquete'
HISTORIAL, HORIZONTE, UMBRAL_MM, PASO = 14, 7, 1.0, 7
TRAIN = (pd.Timestamp('2018-01-01'), pd.Timestamp('2023-12-31'))
TEST = (pd.Timestamp('2025-01-01'), pd.Timestamp('2025-12-31'))
SEMILLA = 42
# clave en la demo: (nombre visible, variante en los checkpoints). Todos con ventana diaria (paso 1).
MODELOS = {
    'multiescala': ('Multiescala desde cero (modelo elegido)', 'multiescala_desde_cero'),
    'resnet18_imagenet': ('ResNet-18 con ImageNet', 'resnet18_imagenet'),
    'resnet18_aleatorio': ('ResNet-18 sin preentrenar', 'resnet18_aleatorio'),
}
CANTIDAD = f'cantidad_multiescala_desde_cero_paso1_s{SEMILLA}.pt'


def main():
    (SALIDA / 'modelos').mkdir(parents=True, exist_ok=True)
    lat, lon = leer_grilla(RAIZ / 'cpc_grilla.nc')
    forma = (len(lat), len(lon))
    rutas = indexar_goes(DATOS / 'goes_diario', hora=15)
    ventanas = construir_ventanas(rutas, {'test': TEST}, HISTORIAL, HORIZONTE, PASO)['test']
    print(f'{len(ventanas)} semanas de test')

    anios = range(TRAIN[0].year, max(d.year for _, objetivo in ventanas for d in objetivo) + 1)
    lluvia = leer_cpc([DATOS / 'cpc_diario' / f'precip.{a}.nc' for a in anios], lat, lon)
    climatologia, frecuencia = climatologia_mensual(lluvia, *TRAIN, HORIZONTE, UMBRAL_MM, forma)
    dias_train = [d for d in lluvia if TRAIN[0] <= d <= TRAIN[1]]
    tierra = np.isfinite(np.stack([lluvia[d] for d in dias_train])).any(axis=0)
    etiquetas = [etiqueta_semanal(objetivo, lluvia, forma, UMBRAL_MM, incluir_acumulado=True)
                 for _, objetivo in ventanas]

    # Normalización de la corrida oficial: la guarda el checkpoint del experimento de cantidad.
    cantidad = torch.load(PESOS / CANTIDAD, map_location='cpu', weights_only=False)
    media, desvio = cantidad['media'].numpy(), cantidad['desvio'].numpy()
    assert tuple(cantidad['canales']) == CANALES_GOES

    dias = sorted({d for entrada, _ in ventanas for d in entrada})
    goes = cargar_goes(rutas, dias, lat, lon, cada=0)
    c13 = np.stack([goes[d][CANALES_GOES.index('CMI_C13')] for d in dias]).astype(np.float32)
    goes = normalizar_goes(goes, media, desvio)
    posicion = {d: i for i, d in enumerate(dias)}
    np.savez_compressed(
        SALIDA / 'semanas_test.npz',
        lat=lat, lon=lon, tierra=tierra,
        dias=np.array([str(d.date()) for d in dias]),
        goes=np.stack([goes[d] for d in dias]).astype(np.float16),
        c13=c13,
        indices=np.array([[posicion[d] for d in entrada] for entrada, _ in ventanas], dtype=np.int16),
        inicio_semana=np.array([str(objetivo[0].date()) for _, objetivo in ventanas]),
        fin_semana=np.array([str(objetivo[-1].date()) for _, objetivo in ventanas]),
        etiqueta=np.stack([y[0] for y, _, _ in etiquetas]).astype(np.uint8),
        mascara=np.stack([m[0] for _, m, _ in etiquetas]),
        acumulado_mm=np.stack([mm[0] for _, _, mm in etiquetas]).astype(np.float32),
        climatologia=climatologia, frecuencia_train=frecuencia,
    )

    for clave, (nombre, variante) in MODELOS.items():
        guardado = torch.load(PESOS / f'{variante}_paso1_s{SEMILLA}.pt', map_location='cpu', weights_only=False)
        # Los pesos de ImageNet ya están en el estado entrenado: no hace falta descargarlos de nuevo.
        config = {**guardado['clave']['modelo'], **({'preentrenado': False} if 'preentrenado' in guardado['clave']['modelo'] else {})}
        torch.save({'nombre': nombre, 'variante': variante, 'config': config, 'estado': guardado['estado']},
                   SALIDA / 'modelos' / f'{clave}.pt')
    torch.save({'nombre': 'Multiescala con dos salidas (ocurrencia y mm)', 'config': dict(cantidad['modelo']),
                'estado': cantidad['estado'], 'umbral': float(cantidad['umbral_val'])},
               SALIDA / 'modelos' / 'cantidad.pt')
    verificar()
    tamano = sum(f.stat().st_size for f in SALIDA.rglob('*') if f.is_file()) / 1e6
    print(f'Paquete listo en {SALIDA} ({tamano:.1f} MB)')


def verificar():
    """Compara las métricas de test del paquete con las guardadas por la notebook (misma semilla)."""
    paquete = np.load(SALIDA / 'semanas_test.npz')
    x = torch.from_numpy(paquete['goes'][paquete['indices']].astype(np.float32))
    y = torch.from_numpy(paquete['etiqueta'][:, None].astype(np.float32))
    m = torch.from_numpy(paquete['mascara'][:, None])
    tabla = pd.read_csv(RAIZ / 'resultados' / 'preentrenados_test.csv')
    for clave, (nombre, variante) in MODELOS.items():
        guardado = torch.load(SALIDA / 'modelos' / f'{clave}.pt', map_location='cpu')
        modelo = crear_modelo(guardado['config'])
        modelo.load_state_dict(guardado['estado'])
        with torch.no_grad():
            logits = torch.cat([modelo.eval()(x[i:i + 1]) for i in range(len(x))])
        bce = metricas(logits, y, m)['BCE']
        fila = tabla[(tabla.variante == variante) & (tabla.paso_train == 1) & (tabla.semilla == SEMILLA)]
        esperado = float(fila.BCE.iloc[0])
        print(f'{nombre}: BCE test {bce:.4f} (notebook {esperado:.4f})')
        assert abs(bce - esperado) < 2e-3, f'El paquete no reproduce la BCE de {variante}'


if __name__ == '__main__':
    main()
