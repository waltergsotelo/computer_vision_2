import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from lluvia_cantidad import elegir_umbral, entrenar_cantidad, evaluar_cantidad, metricas_cantidad
from modelos import crear_modelo


class TransformerTest(unittest.TestCase):
    def test_forma_gradientes_y_orden_temporal(self):
        torch.manual_seed(42)
        modelo = crear_modelo({'tipo': 'transformer_espaciotemporal', 'historial': 3,
                               'grilla_tokens': (2, 2), 'dimension': 8, 'cabezas': 2,
                               'capas': 1, 'dropout': 0, 'salidas': 2})
        x = torch.randn(2, 3, 16, 13, 11)
        salida = modelo(x)
        self.assertEqual(tuple(salida.shape), (2, 2, 13, 11))
        salida.square().mean().backward()
        self.assertGreater(modelo.pos_tiempo.grad.abs().sum().item(), 0)
        self.assertGreater(modelo.pos_espacio.grad.abs().sum().item(), 0)
        self.assertGreater(modelo.transformer.layers[0].self_attn.in_proj_weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            self.assertFalse(torch.allclose(modelo(x), modelo(x.flip(1))))

    def test_errores_de_configuracion_y_longitud(self):
        with self.assertRaises(ValueError):
            crear_modelo({'tipo': 'transformer_espaciotemporal', 'dimension': 7, 'cabezas': 2})
        modelo = crear_modelo({'tipo': 'transformer_espaciotemporal', 'historial': 2, 'grilla_tokens': (2, 2)})
        with self.assertRaises(ValueError):
            modelo(torch.zeros(1, 3, 16, 8, 8))

    def test_entrenamiento_conjunto(self):
        torch.manual_seed(42)
        x = torch.randn(2, 2, 16, 8, 8)
        y = torch.ones(2, 1, 8, 8)
        mascara = torch.ones_like(y, dtype=torch.bool)
        mm = torch.full_like(y, 2)
        datos = TensorDataset(x, y, mascara, mm)
        modelo = crear_modelo({'tipo': 'transformer_espaciotemporal', 'historial': 2,
                               'grilla_tokens': (2, 2), 'dimension': 8, 'cabezas': 2,
                               'capas': 1, 'salidas': 2})
        info = entrenar_cantidad(modelo, datos, datos, torch.device('cpu'), 42, 1, 2, 1e-3, 1e-4, 1)
        valores = evaluar_cantidad(modelo, DataLoader(datos, batch_size=2), torch.device('cpu'))
        umbral = elegir_umbral(valores[0], valores[2], valores[3])
        resultados = metricas_cantidad(*valores, umbral)
        self.assertEqual(info['mejor_epoca'], 1)
        self.assertTrue(torch.isfinite(valores[1]).all())
        self.assertGreaterEqual(resultados['MAE_mm_sin_mascara'], 0)


if __name__ == '__main__':
    unittest.main()
