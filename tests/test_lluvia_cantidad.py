import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from lluvia_cantidad import elegir_umbral, entrenar_cantidad, evaluar_cantidad, metricas_cantidad
from modelo_datos import SemanalEnMemoria, etiqueta_semanal
from modelos import crear_modelo


class CantidadTest(unittest.TestCase):
    def test_acumulado_y_mascara(self):
        lluvia = {0: np.array([[1.0, np.nan]], dtype=np.float32),
                  1: np.array([[2.0, 4.0]], dtype=np.float32)}
        anterior = etiqueta_semanal([0, 1], lluvia, (1, 2), 1.0)
        y, mascara, mm = etiqueta_semanal([0, 1], lluvia, (1, 2), 1.0, True)
        np.testing.assert_array_equal(anterior[0], y)
        np.testing.assert_array_equal(anterior[1], mascara)
        np.testing.assert_array_equal(y, [[[1, 0]]])
        np.testing.assert_array_equal(mascara, [[[True, False]]])
        np.testing.assert_array_equal(mm, [[[3, 0]]])

    def test_metricas_y_umbral_solo_usan_celdas_validas(self):
        logits = torch.logit(torch.tensor([[[[0.8, 0.2, 0.9]]]]))
        cantidad = torch.log1p(torch.full_like(logits, 2))
        y = torch.tensor([[[[1.0, 0.0, 0.0]]]])
        mascara = torch.tensor([[[[True, True, False]]]])
        mm = torch.tensor([[[[2.0, 5.0, 999.0]]]])
        umbral = elegir_umbral(logits, y, mascara)
        self.assertEqual(umbral, 0.5)
        resultado = metricas_cantidad(logits, cantidad, y, mascara, mm, umbral)
        self.assertEqual(resultado['F1'], 1.0)
        self.assertAlmostEqual(resultado['MAE_mm_sin_mascara'], 1.5)
        self.assertAlmostEqual(resultado['MAE_mm_con_mascara'], 2.5)
        self.assertAlmostEqual(resultado['RMSE_mm_con_mascara'], 25**0.5 / 2**0.5)
        with self.assertRaises(ValueError):
            elegir_umbral(logits, torch.zeros_like(y), mascara)

    def test_entrenamiento_y_salidas(self):
        torch.manual_seed(42)
        goes = {0: np.zeros((16, 8, 8), dtype=np.float32)}
        lluvia = {1: np.ones((8, 8), dtype=np.float32)}
        ejemplos = [((0,), (1,)), ((0,), (1,))]
        original = SemanalEnMemoria(ejemplos, goes, lluvia, (8, 8), 1.0)
        datos = SemanalEnMemoria(ejemplos, goes, lluvia, (8, 8), 1.0, incluir_acumulado=True)
        self.assertEqual(len(original[0]), 3)
        self.assertEqual(len(datos[0]), 4)
        modelo = crear_modelo({'tipo': 'multiescala', 'pooling': True, 'salidas': 2})
        info = entrenar_cantidad(modelo, datos, datos, torch.device('cpu'), 42, 1, 2, 1e-3, 1e-4, 1)
        logits, q, y, mascara, mm = evaluar_cantidad(modelo, DataLoader(datos, batch_size=2), torch.device('cpu'))
        self.assertEqual(info['mejor_epoca'], 1)
        self.assertEqual(tuple(logits.shape), (2, 1, 8, 8))
        self.assertTrue(torch.all(q >= 0))
        self.assertTrue(torch.all(mm == 1))
        self.assertTrue(torch.all(mascara))
        self.assertTrue(torch.all(y == 1))

    def test_backbone_dos_salidas_y_modelo_original(self):
        x = torch.zeros(1, 1, 16, 16, 16)
        for config in ({'tipo': 'multiescala'},
                       {'tipo': 'preentrenado', 'backbone': 'resnet18', 'preentrenado': False}):
            for salidas in (1, 2):
                modelo = crear_modelo({**config, 'salidas': salidas}).eval()
                with torch.no_grad():
                    self.assertEqual(tuple(modelo(x).shape), (1, salidas, 16, 16))


if __name__ == '__main__':
    unittest.main()
