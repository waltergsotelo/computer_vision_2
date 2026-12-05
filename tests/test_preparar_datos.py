import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import xarray as xr

from preparar_datos import ID_GOES, preparar_datos


class Respuesta(io.BytesIO):
    def __init__(self, contenido):
        super().__init__(contenido)
        self.headers = {'Content-Length': str(len(contenido))}


class PreparacionTest(unittest.TestCase):
    def test_descarga_reutilizacion_y_comprobacion_de_crc(self):
        with tempfile.TemporaryDirectory() as carpeta:
            proyecto = Path(carpeta)
            cpc = proyecto / 'fuente.nc'
            xr.Dataset({'precip': (('time', 'lat', 'lon'), np.ones((1, 1, 1), dtype=np.float32))}).to_netcdf(cpc)
            zip_bytes = io.BytesIO()
            with zipfile.ZipFile(zip_bytes, 'w') as archivo:
                archivo.writestr('nested/goes_2018-01-01_15utc.nc', b'GOES')
                archivo.writestr('goes_2018-01-01_09utc.nc', b'IGNORAR')
            def respuesta(url, timeout):
                return Respuesta(zip_bytes.getvalue() if ID_GOES in url else cpc.read_bytes())
            with patch('preparar_datos.ID_CPC', {2018: 'id_cpc'}), \
                    patch('preparar_datos.urllib.request.urlopen', side_effect=respuesta) as descargas:
                datos = preparar_datos(proyecto)
                self.assertEqual(descargas.call_count, 2)
                self.assertEqual((datos / 'goes_diario' / 'goes_2018-01-01_15utc.nc').read_bytes(), b'GOES')
                self.assertFalse((datos / 'goes_diario' / 'goes_2018-01-01_09utc.nc').exists())
                preparar_datos(proyecto)
                self.assertEqual(descargas.call_count, 2)
                (datos / 'goes_diario' / 'goes_2018-01-01_15utc.nc').write_bytes(b'OTRO')
                with self.assertRaises(ValueError):
                    preparar_datos(proyecto)


if __name__ == '__main__':
    unittest.main()
