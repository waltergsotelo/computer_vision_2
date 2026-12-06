"""Lectura de datos GOES/CPC, ventanas semanales y celda ConvGRU usadas por las notebooks del TP.

La notebook original (TP_GOES16_lluvia_semanal.ipynb) usa solo leer_goes, CANALES_GOES y ConvGRUCell.
El resto de las funciones arma el mismo pipeline de datos con parámetros explícitos, para que otras
notebooks lo reutilicen sin copiar celdas.
"""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
import xarray as xr

CANALES_GOES = tuple(f'CMI_C{i:02d}' for i in range(1, 17))
URL_CPC = 'https://downloads.psl.noaa.gov/Datasets/cpc_global_precip/precip.{anio}.nc'


def leer_goes(ruta, latitudes, longitudes):
    with xr.open_dataset(ruta) as ds:
        campo = ds['goes']
        if tuple(campo.canal.values.astype(str)) != CANALES_GOES:
            raise ValueError(f'Orden de canales GOES inesperado: {ruta}')
        if not np.array_equal(campo.lat.values, latitudes) or not np.array_equal(campo.lon.values, longitudes):
            raise ValueError(f'La grilla GOES no coincide con CPC: {ruta}')
        return campo.transpose('canal', 'lat', 'lon').values.astype(np.float32)


class ConvGRUCell(nn.Module):
    def __init__(self, canales_entrada, canales_ocultos):
        super().__init__()
        self.canales_ocultos = canales_ocultos
        self.compuertas = nn.Conv2d(canales_entrada + canales_ocultos, 2 * canales_ocultos, 3, padding=1)
        self.candidato = nn.Conv2d(canales_entrada + canales_ocultos, canales_ocultos, 3, padding=1)

    def forward(self, x, estado=None):
        if estado is None:
            estado = x.new_zeros(x.shape[0], self.canales_ocultos, x.shape[2], x.shape[3])
        reset, actualizar = torch.sigmoid(self.compuertas(torch.cat((x, estado), dim=1))).chunk(2, dim=1)
        candidato = torch.tanh(self.candidato(torch.cat((x, reset * estado), dim=1)))
        return (1 - actualizar) * estado + actualizar * candidato


# ---------------------------------------------------------------------------
# Pipeline de datos reutilizable
# ---------------------------------------------------------------------------

def leer_grilla(ruta):
    """Devuelve las coordenadas lat/lon de la grilla CPC recortada que acompaña al repositorio."""
    with xr.open_dataset(ruta) as grid:
        return grid.lat.values.copy(), grid.lon.values.copy()


def indexar_goes(carpeta, hora=15):
    """Mapea fecha -> archivo GOES reducido (nombres goes_AAAA-MM-DD_HHutc.nc)."""
    rutas = {}
    for ruta in sorted(Path(carpeta).glob(f'goes_*_{hora:02d}utc.nc')):
        fecha = pd.to_datetime(ruta.name[len('goes_'):len('goes_') + 10], errors='raise')
        if fecha in rutas:
            raise ValueError(f'Fecha GOES duplicada: {fecha}')
        rutas[fecha] = ruta
    if not rutas:
        raise ValueError(f'No hay archivos GOES diarios en {carpeta}')
    return rutas


def construir_ventanas(rutas, limites, historial, horizonte, paso):
    """Ventanas (días de entrada, días de etiqueta) que no cruzan los límites de cada partición.

    `paso` puede ser un entero o un diccionario {partición: paso}; así se puede muestrear
    entrenamiento cada día y validación/test cada semana.
    """
    pasos = paso if isinstance(paso, dict) else dict.fromkeys(limites, paso)
    ventanas = {}
    for nombre, (inicio, fin) in limites.items():
        ejemplos = []
        cortes = pd.date_range(inicio + pd.Timedelta(days=historial - 1), fin - pd.Timedelta(days=horizonte),
                               freq=f'{pasos[nombre]}D')
        for dia in cortes:
            entrada = tuple(pd.date_range(end=dia, periods=historial, freq='D'))
            objetivo = tuple(pd.date_range(dia + pd.Timedelta(days=1), periods=horizonte, freq='D'))
            # Si falta un día GOES completo, se descarta la ventana entera.
            if all(d in rutas for d in entrada):
                ejemplos.append((entrada, objetivo))
        ventanas[nombre] = ejemplos
    return ventanas


def descargar_cpc(carpeta, anios):
    """Descarga los archivos anuales CPC que falten; escribe primero a .part para no dejar archivos truncados."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    for anio in anios:
        destino = carpeta / f'precip.{anio}.nc'
        if destino.exists():
            continue
        url = URL_CPC.format(anio=anio)
        temporal = destino.with_suffix('.nc.part')
        print('Descargando', url, flush=True)
        try:
            urllib.request.urlretrieve(url, temporal)
            with xr.open_dataset(temporal) as ds:
                assert 'precip' in ds and ds.sizes['time'] > 0
            temporal.replace(destino)
        finally:
            temporal.unlink(missing_ok=True)
    return [carpeta / f'precip.{anio}.nc' for anio in anios]


def leer_cpc(rutas_anuales, lat, lon):
    """Lluvia diaria CPC (mm) en la grilla GOES, como diccionario fecha -> matriz [lat, lon]."""
    partes = []
    for ruta in rutas_anuales:
        with xr.open_dataset(ruta) as ds:
            p = ds['precip']
            if p.attrs.get('units') != 'mm' or ds.time.attrs.get('coordinate_defines') != 'start':
                raise ValueError(f'Verificar unidades y convención temporal en {ruta}')
            p = p.assign_coords(lon=((p.lon + 180) % 360) - 180).sortby('lon').sortby('lat')
            # Las grillas son coincidentes: una selección exacta evita inventar valores.
            p = p.sel(lat=lat, lon=lon).transpose('time', 'lat', 'lon').load()
            partes.append(p)
    lluvia = xr.concat(partes, dim='time').sortby('time')
    fechas = pd.DatetimeIndex(lluvia.time.values)
    if fechas.has_duplicates or not (fechas == fechas.normalize()).all():
        raise ValueError('Fechas CPC duplicadas o no diarias a las 00 UTC.')
    valores = lluvia.values.astype(np.float32)
    valores[(valores < 0) | (valores > 1000)] = np.nan
    return dict(zip(fechas, valores))


def etiqueta_semanal(fechas, lluvia, forma, umbral, incluir_acumulado=False):
    """Etiqueta binaria, máscara y, opcionalmente, acumulado semanal en mm."""
    campos = np.stack([lluvia.get(d, np.full(forma, np.nan, np.float32)) for d in fechas])
    valida = np.isfinite(campos).all(axis=0)
    acumulado = np.where(valida, np.sum(campos, axis=0), 0).astype(np.float32)
    objetivo = (valida & (acumulado >= umbral)).astype(np.float32)
    if incluir_acumulado:
        return objetivo[None], valida[None], acumulado[None]
    return objetivo[None], valida[None]


def climatologia_mensual(lluvia, inicio, fin, horizonte, umbral, forma):
    """Frecuencia, por celda y mes, de que la lluvia de `horizonte` días alcance el umbral.

    Usa todas las semanas que empiezan y terminan dentro de [inicio, fin] (pasar solo el período de
    entrenamiento). A cada semana le corresponde el mes de su día central. Con suavizado de Laplace,
    (positivos + 1) / (válidos + 2), ninguna probabilidad queda en 0 o 1.
    Devuelve (matriz [12, lat, lon], frecuencia global de esas semanas).
    """
    positivos = np.zeros((12, *forma))
    validos = np.zeros((12, *forma))
    for comienzo in pd.date_range(inicio, fin - pd.Timedelta(days=horizonte - 1), freq='D'):
        fechas = pd.date_range(comienzo, periods=horizonte, freq='D')
        y, m = etiqueta_semanal(fechas, lluvia, forma, umbral)
        mes = fechas[horizonte // 2].month - 1
        positivos[mes] += y[0] * m[0]
        validos[mes] += m[0]
    return ((positivos + 1) / (validos + 2)).astype(np.float32), float(positivos.sum() / validos.sum())


def logits_climatologia(ejemplos, climatologia):
    """Logits [N, 1, lat, lon] de la climatología para cada ventana, en el orden de `ejemplos`."""
    p = np.stack([climatologia[objetivo[len(objetivo) // 2].month - 1] for _, objetivo in ejemplos])[:, None]
    return torch.from_numpy(np.log(p / (1 - p)))


def cargar_goes(rutas, dias, lat, lon, cada=500):
    """Lee una sola vez los días GOES necesarios (unos 200 KB por día en la grilla CPC)."""
    goes = {}
    for i, dia in enumerate(sorted(dias)):
        goes[dia] = leer_goes(rutas[dia], lat, lon)
        if cada and (i + 1) % cada == 0:
            print(f'GOES en memoria: {i + 1}/{len(dias)} días', flush=True)
    return goes


def estadisticas_normalizacion(goes, dias_train):
    """Media y desvío por banda calculados solo con días de entrenamiento, ignorando faltantes."""
    suma = np.zeros(len(CANALES_GOES), np.float64)
    suma2, cuenta = suma.copy(), suma.copy()
    for dia in dias_train:
        x = goes[dia].astype(np.float64)
        ok = np.isfinite(x)
        suma += np.where(ok, x, 0).sum(axis=(1, 2))
        suma2 += np.where(ok, x * x, 0).sum(axis=(1, 2))
        cuenta += ok.sum(axis=(1, 2))
    if (cuenta == 0).any():
        raise ValueError('Hay bandas sin datos válidos en train')
    media = suma / cuenta
    desvio = np.sqrt(np.maximum(suma2 / cuenta - media ** 2, 0))
    if (desvio < 1e-8).any():
        raise ValueError('Hay bandas constantes en train')
    return media.astype(np.float32), desvio.astype(np.float32)


def normalizar_goes(goes, media, desvio):
    """Normaliza en el lugar; los faltantes toman la media de entrenamiento (0 tras normalizar)."""
    m, s = media[:, None, None], desvio[:, None, None]
    for dia, x in goes.items():
        goes[dia] = ((np.where(np.isfinite(x), x, m) - m) / s).astype(np.float32)
    return goes


class SemanalEnMemoria(Dataset):
    """Ventanas semanales con GOES ya normalizado en memoria y etiquetas precalculadas."""

    def __init__(self, ejemplos, goes_normalizado, lluvia, forma, umbral, incluir_acumulado=False):
        self.ejemplos = ejemplos
        self.goes = goes_normalizado
        self.etiquetas = [etiqueta_semanal(objetivo, lluvia, forma, umbral, incluir_acumulado)
                          for _, objetivo in ejemplos]

    def __len__(self):
        return len(self.ejemplos)

    def __getitem__(self, i):
        entrada, _ = self.ejemplos[i]
        x = np.stack([self.goes[dia] for dia in entrada])  # [días, bandas, alto, ancho]
        return (torch.from_numpy(x), *(torch.from_numpy(etiqueta) for etiqueta in self.etiquetas[i]))
