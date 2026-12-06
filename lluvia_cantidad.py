"""Entrenamiento y evaluación conjunta de ocurrencia y cantidad semanal de lluvia."""
import math
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from modelos import crear_optimizador, metricas


def separar_salidas(salida):
    if salida.ndim != 4 or salida.shape[1] != 2:
        raise ValueError('El modelo de cantidad debe devolver dos canales [lote, 2, lat, lon].')
    return salida[:, :1], F.softplus(salida[:, 1:2])


def perdida_cantidad(logits, cantidad_log, etiqueta, mascara, acumulado):
    if not mascara.any():
        raise ValueError('No hay píxeles válidos para calcular la pérdida.')
    return (F.binary_cross_entropy_with_logits(logits[mascara], etiqueta[mascara]) +
            F.smooth_l1_loss(cantidad_log[mascara], torch.log1p(acumulado[mascara])))


@torch.no_grad()
def evaluar_cantidad(modelo, loader, device):
    """Devuelve logits, log1p(mm) estimado, etiqueta, máscara y acumulado observado en CPU."""
    modelo.eval()
    resultados = [[], [], [], [], []]
    for x, y, mascara, acumulado in loader:
        logits, cantidad_log = separar_salidas(modelo(x.to(device)))
        for lista, valor in zip(resultados, (logits.cpu(), cantidad_log.cpu(), y, mascara, acumulado)):
            lista.append(valor)
    if not resultados[0]:
        raise ValueError('No hay ejemplos para evaluar.')
    return tuple(torch.cat(lista) for lista in resultados)


def elegir_umbral(logits, etiqueta, mascara):
    """Elige por F1 en validación entre 0,01 y 0,99; los empates prefieren 0,5."""
    if not mascara.any():
        raise ValueError('No hay píxeles válidos para elegir el umbral.')
    probabilidades = logits[mascara].sigmoid()
    reales = etiqueta[mascara].bool()
    if not reales.any():
        raise ValueError('No hay eventos positivos en validación para elegir el umbral por F1.')
    mejor_f1, mejor_umbral = -1.0, None
    for entero in sorted(range(1, 100), key=lambda valor: (abs(valor - 50), valor)):
        umbral = entero / 100
        predichos = probabilidades >= umbral
        verdaderos = int((predichos & reales).sum())
        denominador = int(predichos.sum()) + int(reales.sum())
        f1 = 2 * verdaderos / denominador
        if f1 > mejor_f1:
            mejor_f1, mejor_umbral = f1, umbral
    return mejor_umbral


def metricas_cantidad(logits, cantidad_log, etiqueta, mascara, acumulado, umbral):
    """Métricas de clasificación y errores en mm, con y sin máscara de ocurrencia."""
    if not mascara.any():
        raise ValueError('No hay píxeles válidos para calcular las métricas.')
    resultado = metricas(logits, etiqueta, mascara, umbral)
    cantidad = torch.expm1(cantidad_log.clamp(max=30))
    cantidad_filtrada = torch.where(logits.sigmoid() >= umbral, cantidad, 0)
    for nombre, prediccion in (('sin_mascara', cantidad), ('con_mascara', cantidad_filtrada)):
        error = prediccion[mascara] - acumulado[mascara]
        resultado[f'MAE_mm_{nombre}'] = error.abs().mean().item()
        resultado[f'RMSE_mm_{nombre}'] = error.square().mean().sqrt().item()
    return resultado


def entrenar_cantidad(modelo, datos_train, datos_val, device, semilla, epocas, batch, tasa, tasa_encoder, paciencia):
    """Optimiza BCE + Smooth L1 y restaura el estado con menor pérdida conjunta de validación."""
    if epocas < 1:
        raise ValueError('Se necesita al menos una época de entrenamiento.')
    modelo.to(device)
    optimizador = crear_optimizador(modelo, tasa, tasa_encoder)
    entrenables = [p for p in modelo.parameters() if p.requires_grad]
    trainloader = DataLoader(datos_train, batch_size=batch, shuffle=True,
                             generator=torch.Generator().manual_seed(semilla))
    valloader = DataLoader(datos_val, batch_size=batch, shuffle=False)
    mejor, mejor_epoca, estado, historia = float('inf'), 0, None, []
    inicio = time.perf_counter()
    for epoca in range(1, epocas + 1):
        modelo.train()
        total, cuenta = 0.0, 0
        for x, etiqueta, mascara, acumulado in trainloader:
            x, etiqueta, mascara, acumulado = (v.to(device) for v in (x, etiqueta, mascara, acumulado))
            if not mascara.any():
                continue
            optimizador.zero_grad(set_to_none=True)
            logits, cantidad_log = separar_salidas(modelo(x))
            perdida = perdida_cantidad(logits, cantidad_log, etiqueta, mascara, acumulado)
            if not torch.isfinite(perdida):
                raise ValueError('La pérdida de entrenamiento no es finita.')
            perdida.backward()
            nn.utils.clip_grad_norm_(entrenables, 1.0)
            optimizador.step()
            n = int(mascara.sum())
            total += perdida.item() * n
            cuenta += n
        if not cuenta:
            raise ValueError('No hay píxeles válidos en entrenamiento.')
        valores = evaluar_cantidad(modelo, valloader, device)
        val = perdida_cantidad(*valores).item()
        if not math.isfinite(val):
            raise ValueError('La pérdida de validación no es finita.')
        historia.append((total / cuenta, val))
        print(f'Semilla {semilla}, época {epoca}: pérdida conjunta val={val:.4f}', flush=True)
        if val < mejor:
            mejor, mejor_epoca = val, epoca
            estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        elif paciencia and epoca - mejor_epoca >= paciencia:
            break
    modelo.load_state_dict(estado)
    return {'historia': historia, 'mejor_epoca': mejor_epoca, 'segundos': time.perf_counter() - inicio}
