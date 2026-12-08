"""Descarga capturas GOES y las guarda reducidas a una grilla CPC existente.

Ejemplo: python descargar_goes_diario.py --grilla cpc_grilla.nc --inicio 2018-01-01 --fin 2025-04-07
La grilla de entrada debe contener coordenadas lat y lon CPC, en grados.

Cada captura de disco completo (unos 360 MB) se descarga a un directorio temporal, se reduce a la
grilla CPC y se borra; solo queda el archivo reducido (unos 200 KB por día). Varios días se procesan
en paralelo. La descarga se puede interrumpir y reanudar: los días ya guardados se omiten.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import numpy as np
import xarray as xr
from pyproj import CRS, Transformer

BUCKET = 'noaa-goes16'  # GOES-16 dejó de operar como GOES-East en abril de 2025
_cliente = None


class EspacioInsuficiente(RuntimeError):
    pass


def cliente_s3():
    """Un cliente anónimo por proceso (el bucket es público y los clientes no se comparten entre procesos)."""
    global _cliente
    if _cliente is None:
        _cliente = boto3.client('s3', config=Config(signature_version=UNSIGNED,
                                                    retries={'max_attempts': 5, 'mode': 'standard'}))
    return _cliente


def procesar_captura(ruta, latitudes, longitudes, margen=2):
    with xr.open_dataset(ruta) as ds:
        p = ds.goes_imager_projection.attrs
        altura = p['perspective_point_height']
        crs = CRS.from_proj4(
            f"+proj=geos +h={altura} +lon_0={p['longitude_of_projection_origin']} "
            f"+sweep={p['sweep_angle_axis']} +a={p['semi_major_axis']} "
            f"+b={p['semi_minor_axis']} +units=m +no_defs"
        )
        lon, lat = np.meshgrid(longitudes, latitudes)
        x, y = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(lon, lat)
        x, y = x / altura, y / altura
        # Recortar el disco a la región antes de leer las bandas: solo se descomprimen los bloques
        # que cubren la grilla. El margen deja dentro del recorte el vecino más cercano de cada punto,
        # así que el resultado es idéntico al de interpolar sobre el disco completo.
        columnas = np.abs(ds.x.values[None, :] - x.ravel()[:, None]).argmin(axis=1)
        filas = np.abs(ds.y.values[None, :] - y.ravel()[:, None]).argmin(axis=1)
        ds = ds.isel(x=slice(max(columnas.min() - margen, 0), columnas.max() + margen + 1),
                     y=slice(max(filas.min() - margen, 0), filas.max() + margen + 1))
        x = xr.DataArray(x, dims=('lat', 'lon'))
        y = xr.DataArray(y, dims=('lat', 'lon'))
        canales = []
        for numero in range(1, 17):
            nombre = f'CMI_C{numero:02d}'
            calidad = f'DQF_C{numero:02d}'
            if nombre not in ds or calidad not in ds:
                raise KeyError(f'Falta {nombre} o {calidad} en {ruta}')
            # DQF 0: píxel considerado válido por el producto.
            campo = ds[nombre].where(ds[calidad] == 0)
            canales.append(campo.interp(x=x, y=y, method='nearest').values.astype('float32'))
        return np.stack(canales)


def archivo_destino(salida, fecha, hora):
    return Path(salida) / f'goes_{fecha.isoformat()}_{hora:02d}utc.nc'


def procesar_dia(fecha, hora, salida, lat, lon, min_libre_gib, intentos=3):
    """Descarga, reduce y guarda un día. Devuelve (clave S3 o None si no hay captura, bytes descargados)."""
    salida = Path(salida)
    destino = archivo_destino(salida, fecha, hora)
    if destino.exists():
        return 'existente', 0
    s3 = cliente_s3()
    prefijo = f"ABI-L2-MCMIPF/{fecha.year}/{fecha.timetuple().tm_yday:03d}/{hora:02d}/"
    objetos = sorted(s3.list_objects_v2(Bucket=BUCKET, Prefix=prefijo).get('Contents', []), key=lambda o: o['Key'])
    if not objetos:
        return None, 0
    objeto = objetos[0]  # primer escaneo de la hora (hh:00 UTC)
    requerido = min_libre_gib * 1024 ** 3 + objeto['Size']
    for ruta in (Path(tempfile.gettempdir()), salida):
        libre = shutil.disk_usage(ruta).free
        if libre < requerido:
            raise EspacioInsuficiente(f'Espacio insuficiente en {ruta}: {libre / 1024**3:.2f} GiB libres; se reservan '
                                      f'{min_libre_gib:.2f} GiB más el archivo a descargar')
    for intento in range(1, intentos + 1):
        try:
            # El archivo grande va a un temporal fuera del repositorio y se borra al terminar.
            with tempfile.TemporaryDirectory(prefix='goes_') as temporal:
                captura = Path(temporal) / 'captura.nc'
                s3.download_file(BUCKET, objeto['Key'], str(captura))
                valores = procesar_captura(captura, lat, lon)
            break
        except Exception:
            if intento == intentos:
                raise
            time.sleep(10 * intento)
    reducido = xr.DataArray(
        valores, dims=('canal', 'lat', 'lon'),
        coords={'canal': [f'CMI_C{i:02d}' for i in range(1, 17)], 'lat': lat, 'lon': lon},
        name='goes', attrs={'archivo_origen': objeto['Key'], 'hora_utc': hora},
    )
    # Escritura atómica: un corte a mitad de camino no deja un archivo truncado con el nombre final.
    with tempfile.NamedTemporaryFile(prefix='.goes_', suffix='.nc', dir=salida, delete=False) as archivo:
        parcial = Path(archivo.name)
    try:
        reducido.to_netcdf(parcial)
        os.replace(parcial, destino)
    finally:
        parcial.unlink(missing_ok=True)
    return objeto['Key'], objeto['Size']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--grilla', required=True, help='NetCDF con coordenadas CPC lat/lon')
    parser.add_argument('--inicio', default='2018-01-01')
    parser.add_argument('--fin', default='2025-04-07', help='Último día con GOES-16 como GOES-East: 2025-04-07')
    parser.add_argument('--hora', type=int, default=15, choices=range(24), help='Hora UTC')
    parser.add_argument('--salida', default='datos_crnn/goes_diario')
    parser.add_argument('--procesos', type=int, default=4, help='Días procesados en paralelo')
    parser.add_argument('--min-libre-gib', type=float, default=10, help='Espacio mínimo libre por filesystem en GiB')
    args = parser.parse_args()
    if args.min_libre_gib < 0 or args.procesos < 1:
        parser.error('El mínimo libre no puede ser negativo y debe haber al menos un proceso')
    inicio, fin = dt.date.fromisoformat(args.inicio), dt.date.fromisoformat(args.fin)
    if inicio > fin:
        parser.error('La fecha inicial debe ser anterior o igual a la final')
    with xr.open_dataset(args.grilla) as grid:
        lat = grid['lat'].values
        lon = ((grid['lon'].values + 180) % 360) - 180
        lat = np.sort(lat[(lat >= -56) & (lat <= -21)])
        lon = np.sort(lon[(lon >= -76) & (lon <= -53)])
    if not len(lat) or not len(lon):
        raise ValueError('La grilla CPC no cubre el área de Argentina solicitada')
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    fechas = [inicio + dt.timedelta(days=i) for i in range((fin - inicio).days + 1)]
    pendientes = [f for f in fechas if not archivo_destino(salida, f, args.hora).exists()]
    print(f'{len(fechas)} días pedidos; {len(fechas) - len(pendientes)} ya estaban; faltan {len(pendientes)}. '
          f'Destino: {salida.resolve()}', flush=True)
    sin_captura, fallidos, descargados, bytes_totales = [], [], 0, 0
    comienzo = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.procesos) as pool:
        futuros = {pool.submit(procesar_dia, f, args.hora, str(salida), lat, lon, args.min_libre_gib): f
                   for f in pendientes}
        for hechos, futuro in enumerate(as_completed(futuros), 1):
            fecha = futuros[futuro]
            try:
                clave, tamano = futuro.result()
            except EspacioInsuficiente as error:
                print(f'{fecha}: {error}. Se cancela el resto.', flush=True)
                pool.shutdown(cancel_futures=True)
                sys.exit(1)
            except Exception as error:
                fallidos.append(fecha)
                print(f'{fecha}: ERROR {type(error).__name__}: {error}', flush=True)
                continue
            if clave is None:
                sin_captura.append(fecha)
                print(f'[{hechos}/{len(pendientes)}] {fecha}: sin captura', flush=True)
                continue
            descargados += 1
            bytes_totales += tamano
            transcurrido = time.perf_counter() - comienzo
            restante = transcurrido / hechos * (len(pendientes) - hechos)
            print(f'[{hechos}/{len(pendientes)}] {fecha}: {Path(clave).name} ({tamano / 1e6:.0f} MB) | '
                  f'{bytes_totales / 1e9:.1f} GB descargados | faltan ~{restante / 3600:.1f} h', flush=True)
    print(f'Listo: {descargados} días nuevos en {(time.perf_counter() - comienzo) / 3600:.2f} h; '
          f'{len(sin_captura)} sin captura; {len(fallidos)} con error.', flush=True)
    if sin_captura:
        print('Sin captura (la notebook descarta las ventanas que los incluyen):',
              ', '.join(str(f) for f in sin_captura), flush=True)
    if fallidos:
        print('Volver a ejecutar el mismo comando para reintentar:', ', '.join(str(f) for f in fallidos), flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
