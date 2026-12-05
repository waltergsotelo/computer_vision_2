"""Descarga y preparación de los datasets compartidos de GOES y CPC."""
from pathlib import Path
import re
import shutil
import urllib.request
import zipfile
import zlib

import xarray as xr

ID_GOES = '1FHVhigx9Ae8ZB9mPINfTLcN9MZNwuJoq'
ID_CPC = {
    2018: '1X9boX6_0yGpOuxjsnOpSJn18eqA8gVkv',
    2019: '1h37JVqFgHWqhxNgdxWtaexkEQOYaRgc4',
    2020: '1uXNwsJ4YtovDdDO-nXZkzopFYuePBRZV',
    2021: '1VVusUOs4-OYiAzJSOhT_NwRBCbA_ZEqn',
    2022: '1ruI_a-MMj9PBfbLhzvB1fo6I0G1VwWP0',
    2023: '1pe19ZSQZ_bISyX6ZC11qlQ_5w7k3hYEy',
    2024: '16t-lorwRJTM8ls4abVdBf_zB86H0kmDT',
    2025: '1U9EvDx_9_PBA7asSOv1Mxuk2L_LTkIv-',
}


def validar_zip(ruta):
    with zipfile.ZipFile(ruta) as archivo:
        if not any(re.fullmatch(r'goes_\d{4}-\d{2}-\d{2}_15utc\.nc', Path(info.filename).name)
                   for info in archivo.infolist() if not info.is_dir()):
            raise ValueError(f'El ZIP no contiene archivos GOES de las 15 UTC: {ruta}')


def validar_cpc(ruta):
    with xr.open_dataset(ruta, engine='netcdf4') as ds:
        if 'precip' not in ds or ds.sizes.get('time', 0) == 0:
            raise ValueError(f'Archivo CPC inválido: {ruta}')


def descargar_drive(identificador, destino, validar):
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists():
        validar(destino)
        print(f'Ya existe: {destino}')
        return
    url = f'https://drive.usercontent.google.com/download?id={identificador}&export=download&confirm=t'
    temporal = destino.with_suffix(destino.suffix + '.part')
    print(f'Descargando: {destino}', flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as respuesta, temporal.open('wb') as salida:
            longitud = respuesta.headers.get('Content-Length')
            shutil.copyfileobj(respuesta, salida, length=1024 * 1024)
        if longitud is not None and temporal.stat().st_size != int(longitud):
            raise IOError(f'Descarga incompleta: {destino}')
        validar(temporal)
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)


def preparar_datos(proyecto):
    """Descarga o reutiliza el ZIP y CPC; devuelve la carpeta de datos preparados."""
    datos = Path(proyecto) / 'datos_crnn'
    zip_goes = datos / 'dataset_goes_16_disponible_2018-2025.zip'
    descargar_drive(ID_GOES, zip_goes, validar_zip)
    with zipfile.ZipFile(zip_goes) as archivo:
        entradas = [info for info in archivo.infolist() if not info.is_dir() and
                    re.fullmatch(r'goes_\d{4}-\d{2}-\d{2}_15utc\.nc', Path(info.filename).name)]
        nombres = [Path(info.filename).name for info in entradas]
        if len(nombres) != len(set(nombres)):
            raise ValueError('El ZIP contiene nombres GOES duplicados.')
        carpeta_goes = datos / 'goes_diario'
        carpeta_goes.mkdir(parents=True, exist_ok=True)
        for info, nombre in zip(entradas, nombres):
            destino = carpeta_goes / nombre
            if destino.exists():
                crc = 0
                with destino.open('rb') as existente:
                    for bloque in iter(lambda: existente.read(1024 * 1024), b''):
                        crc = zlib.crc32(bloque, crc)
                if destino.stat().st_size != info.file_size or crc != info.CRC:
                    raise ValueError(f'El archivo GOES existente difiere del ZIP: {destino}')
                continue
            temporal = destino.with_suffix('.nc.part')
            try:
                with archivo.open(info) as origen, temporal.open('wb') as salida:
                    shutil.copyfileobj(origen, salida, length=1024 * 1024)
                temporal.replace(destino)
            finally:
                temporal.unlink(missing_ok=True)
    for anio, identificador in ID_CPC.items():
        descargar_drive(identificador, datos / 'cpc_diario' / f'precip.{anio}.nc', validar_cpc)
    print(f'Datos preparados: {len(entradas)} archivos GOES y {len(ID_CPC)} archivos CPC en {datos}')
    return datos
