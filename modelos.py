"""Modelos, entrenamiento y métricas para comparar el encoder desde cero con backbones preentrenados."""
import time

import numpy as np
import timm
from timm.models.efficientnet import EfficientNetFeatures
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from modelo_datos import ConvGRUCell


class ModeloMultiescala(nn.Module):
    """Modelo de la notebook original, entrenado desde cero.

    Ramas 1x1/3x3/5x5 por día, reducción x4 con convoluciones con stride o con MaxPool,
    ConvGRU sobre los 14 días y decoder convolucional sin conexiones de salto.
    """

    def __init__(self, pooling=False, canales=16, salidas=1):
        super().__init__()
        self.ramas, self.encoder = encoder_multiescala(canales, pooling)
        self.gru = ConvGRUCell(16, 16)
        self.decoder = decoder_multiescala(salidas)

    def forward(self, x):
        h = None
        for dia in x.unbind(1):
            h = self.gru(self.encoder(torch.cat([r(dia) for r in self.ramas], dim=1)), h)
        h = F.interpolate(h, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return self.decoder(h)


def encoder_multiescala(canales, pooling):
    ramas = nn.ModuleList([nn.Sequential(nn.Conv2d(canales, 8, k, padding=k // 2), nn.ReLU()) for k in (1, 3, 5)])
    if pooling:
        encoder = nn.Sequential(nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, ceil_mode=True),
                                nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, ceil_mode=True))
    else:
        encoder = nn.Sequential(nn.Conv2d(24, 24, 3, stride=2, padding=1), nn.ReLU(),
                                nn.Conv2d(24, 16, 3, stride=2, padding=1), nn.ReLU())
    return ramas, encoder


def decoder_multiescala(salidas):
    return nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 16, 1), nn.ReLU(),
                         nn.Conv2d(16, salidas, 1))


class ModeloTransformerEspaciotemporal(nn.Module):
    """CNN compartida por día y atención conjunta sobre tokens de tiempo y espacio."""

    def __init__(self, canales=16, salidas=1, historial=14, grilla_tokens=(9, 6),
                 dimension=32, cabezas=4, capas=2, dropout=0.1):
        super().__init__()
        if historial < 1 or len(grilla_tokens) != 2 or min(grilla_tokens) < 1:
            raise ValueError('El historial y la grilla de tokens deben ser positivos.')
        if dimension < 1 or cabezas < 1 or dimension % cabezas or capas < 1:
            raise ValueError('La dimensión debe ser divisible por las cabezas y debe haber al menos una capa.')
        self.historial = historial
        self.grilla_tokens = tuple(grilla_tokens)
        self.ramas, self.encoder = encoder_multiescala(canales, pooling=True)
        self.proyeccion = nn.Conv2d(16, dimension, 1)
        self.pos_tiempo = nn.Parameter(torch.empty(1, historial, 1, dimension))
        self.pos_espacio = nn.Parameter(torch.empty(1, 1, grilla_tokens[0] * grilla_tokens[1], dimension))
        nn.init.normal_(self.pos_tiempo, std=0.02)
        nn.init.normal_(self.pos_espacio, std=0.02)
        capa = nn.TransformerEncoderLayer(dimension, cabezas, dim_feedforward=4 * dimension,
                                          dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(capa, num_layers=capas)
        self.salida = nn.Conv2d(dimension, 16, 1)
        self.decoder = decoder_multiescala(salidas)

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != self.historial:
            raise ValueError(f'Se esperan entradas [lote, {self.historial}, canales, lat, lon].')
        lote, tiempo, canales, alto, ancho = x.shape
        dias = x.reshape(lote * tiempo, canales, alto, ancho)
        rasgos = self.encoder(torch.cat([rama(dias) for rama in self.ramas], dim=1))
        reducido = F.adaptive_avg_pool2d(self.proyeccion(rasgos), self.grilla_tokens)
        tokens = reducido.flatten(2).transpose(1, 2).reshape(lote, tiempo, -1, reducido.shape[1])
        tokens = (tokens + self.pos_tiempo + self.pos_espacio).flatten(1, 2)
        tokens = self.transformer(tokens).reshape(lote, tiempo, -1, reducido.shape[1])
        ultimo = tokens[:, -1].transpose(1, 2).reshape(lote, reducido.shape[1], *self.grilla_tokens)
        rasgos_salida = F.interpolate(self.salida(ultimo), size=(alto, ancho), mode='bilinear', align_corners=False)
        return self.decoder(rasgos_salida)


class BloqueDecoder(nn.Module):
    """Sube al tamaño de la conexión de salto, concatena y aplica dos convoluciones 3x3.

    GroupNorm en lugar de BatchNorm: el decoder ve lotes de 2 a 4 semanas, muy pocos para estimar
    estadísticas de lote estables.
    """

    def __init__(self, entrada, salto, salida):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(entrada + salto, salida, 3, padding=1, bias=False), nn.GroupNorm(8, salida), nn.ReLU(inplace=True),
            nn.Conv2d(salida, salida, 3, padding=1, bias=False), nn.GroupNorm(8, salida), nn.ReLU(inplace=True),
        )

    def forward(self, x, salto):
        x = F.interpolate(x, size=salto.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat((x, salto), dim=1))


class ModeloPreentrenado(nn.Module):
    """Encoder timm por día (pesos ImageNet opcionales) + ConvGRU en el nivel más profundo + decoder U-Net.

    - timm adapta la primera convolución a 16 bandas repitiendo los filtros RGB y escalándolos por 3/16.
    - La entrada se reescala por `escala` y se rellena con ceros (la media de entrenamiento) hasta un
      múltiplo de la reducción total del encoder.
    - `niveles` indica cuántas etapas del backbone se usan: con 4 se descarta la última, la más
      específica de ImageNet, y el nivel más profundo queda con reducción 16.
    - Las conexiones de salto llevan el detalle espacial del último día; la ConvGRU resume los 14 días.
    - La salida vuelve a la grilla CPC promediando celdas (interpolación 'area').
    """

    def __init__(self, backbone='resnet18', preentrenado=True, niveles=4, escala=2, ocultos=64,
                 canales_decoder=(128, 64, 32, 16), congelar=False, canales=16, salidas=1):
        super().__init__()
        if not 2 <= niveles <= 5 or len(canales_decoder) < niveles - 1:
            raise ValueError('niveles debe estar entre 2 y 5, con un canal de decoder por cada salto')
        self.encoder = timm.create_model(backbone, pretrained=preentrenado, features_only=True,
                                         in_chans=canales, out_indices=tuple(range(niveles)))
        if isinstance(self.encoder, EfficientNetFeatures):
            # timm construye y ejecuta todos los bloques de EfficientNet aunque se pidan menos niveles:
            # se descartan los posteriores al último nivel usado (la etapa 0 es la salida del stem).
            ultima_etapa = max(f['stage'] for f in self.encoder.feature_info.get_dicts())
            self.encoder.blocks = self.encoder.blocks[:ultima_etapa]
        canales_encoder = self.encoder.feature_info.channels()
        self.reduccion = self.encoder.feature_info.reduction()[-1]
        self.escala, self.congelar = escala, congelar
        if congelar:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
        self.proyeccion = nn.Conv2d(canales_encoder[-1], ocultos, 1)
        self.gru = ConvGRUCell(ocultos, ocultos)
        bloques, entrada = [], ocultos
        for salto, salida in zip(reversed(canales_encoder[:-1]), canales_decoder):
            bloques.append(BloqueDecoder(entrada, salto, salida))
            entrada = salida
        self.decoder = nn.ModuleList(bloques)
        self.cabeza = nn.Conv2d(entrada, salidas, 1)

    def train(self, modo=True):
        super().train(modo)
        if self.congelar:
            self.encoder.eval()  # extractor fijo: BatchNorm conserva las estadísticas de ImageNet
        return self

    def forward(self, x):
        b, t, _, alto, ancho = x.shape
        z = x.flatten(0, 1)  # los 14 días pasan juntos por el encoder, con los mismos pesos
        if self.escala != 1:
            z = F.interpolate(z, scale_factor=self.escala, mode='bilinear', align_corners=False)
        alto_e, ancho_e = z.shape[-2:]
        z = F.pad(z, (0, -ancho_e % self.reduccion, 0, -alto_e % self.reduccion))
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.congelar):
            rasgos = self.encoder(z)  # lista de mapas con reducción 2, 4, 8, ...
        fondo = self.proyeccion(rasgos[-1]).unflatten(0, (b, t))
        h = None
        for dia in range(t):
            h = self.gru(fondo[:, dia], h)
        saltos = [r.unflatten(0, (b, t))[:, -1] for r in rasgos[:-1]]
        for bloque, salto in zip(self.decoder, reversed(saltos)):
            h = bloque(h, salto)
        logits = F.interpolate(self.cabeza(h), size=z.shape[-2:], mode='bilinear', align_corners=False)
        return F.interpolate(logits[..., :alto_e, :ancho_e], size=(alto, ancho), mode='area')


def crear_modelo(config):
    """Construye un modelo a partir de un diccionario con 'tipo' ('multiescala' o 'preentrenado') y sus argumentos."""
    config = dict(config)
    tipo = config.pop('tipo')
    if tipo == 'multiescala':
        return ModeloMultiescala(**config)
    if tipo == 'preentrenado':
        return ModeloPreentrenado(**config)
    if tipo == 'transformer_espaciotemporal':
        return ModeloTransformerEspaciotemporal(**config)
    raise ValueError(f'Tipo de modelo desconocido: {tipo}')


def contar_parametros(modelo):
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total, entrenables


def metricas(logits, y, m, umbral=0.5):
    """Métricas sobre píxeles válidos; las mismas que la notebook original."""
    p = logits.sigmoid()
    pv, yv = p[m], y[m]
    pred = pv >= umbral
    real = yv.bool()
    tp = int((pred & real).sum()); fp = int((pred & ~real).sum())
    fn = int((~pred & real).sum()); tn = int((~pred & ~real).sum())
    div = lambda a, b: a / b if b else float('nan')
    return {'BCE': F.binary_cross_entropy_with_logits(logits[m], yv).item(), 'Brier': ((pv - yv) ** 2).mean().item(),
            'precision': div(tp, tp + fp), 'recall': div(tp, tp + fn), 'F1': div(2 * tp, 2 * tp + fp + fn),
            'IoU': div(tp, tp + fp + fn), 'accuracy': div(tp + tn, tp + tn + fp + fn),
            'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn}


def evaluar(modelo, loader, device):
    modelo.eval()
    logits, ys, masks = [], [], []
    with torch.no_grad():
        for x, y, m in loader:
            logits.append(modelo(x.to(device)).cpu()); ys.append(y); masks.append(m)
    return torch.cat(logits), torch.cat(ys), torch.cat(masks)


def crear_optimizador(modelo, tasa, tasa_encoder=None, peso_decaimiento=1e-4):
    ids_encoder = {id(p) for p in modelo.encoder.parameters()} if isinstance(modelo, ModeloPreentrenado) else set()
    entrenables = [p for p in modelo.parameters() if p.requires_grad]
    grupos = [{'params': [p for p in entrenables if id(p) not in ids_encoder], 'lr': tasa}]
    del_encoder = [p for p in entrenables if id(p) in ids_encoder]
    if del_encoder:
        grupos.append({'params': del_encoder, 'lr': tasa_encoder or tasa})
    return torch.optim.AdamW(grupos, weight_decay=peso_decaimiento)


def entrenar(modelo, datos_train, datos_val, device, epocas, batch, tasa, tasa_encoder=None, paciencia=None,
             semilla=42, peso_decaimiento=1e-4, nombre=''):
    """Entrena con BCE enmascarada y conserva el estado con menor BCE de validación.

    Si el modelo tiene un encoder preentrenado entrenable, este usa `tasa_encoder` (más baja) para no
    destruir los filtros de ImageNet en las primeras épocas; el resto usa `tasa`.
    """
    modelo.to(device)
    optim = crear_optimizador(modelo, tasa, tasa_encoder, peso_decaimiento)
    entrenables = [p for p in modelo.parameters() if p.requires_grad]
    trainloader = DataLoader(datos_train, batch_size=batch, shuffle=True,
                             generator=torch.Generator().manual_seed(semilla))
    valloader = DataLoader(datos_val, batch_size=batch, shuffle=False)
    mejor, mejor_epoca, estado, historia = float('inf'), 0, None, []
    inicio = time.perf_counter()
    for epoca in range(1, epocas + 1):
        modelo.train()
        total = n = 0
        for x, y, m in trainloader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            if not m.any():
                continue
            optim.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(modelo(x)[m], y[m])
            loss.backward()
            nn.utils.clip_grad_norm_(entrenables, 1.0)
            optim.step()
            total += loss.item() * int(m.sum()); n += int(m.sum())
        bce_val = metricas(*evaluar(modelo, valloader, device))['BCE']
        historia.append((total / max(n, 1), bce_val))
        print(f'{nombre} época {epoca}/{epocas}: train BCE={total / max(n, 1):.4f}, val BCE={bce_val:.4f}', flush=True)
        if bce_val < mejor:
            mejor, mejor_epoca = bce_val, epoca
            estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        elif paciencia and epoca - mejor_epoca >= paciencia:
            print(f'{nombre}: parada temprana, sin mejora desde la época {mejor_epoca}', flush=True)
            break
    modelo.load_state_dict(estado)
    return {'historia': historia, 'mejor_epoca': mejor_epoca, 'segundos': time.perf_counter() - inicio}


def sincronizar(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()


@torch.no_grad()
def medir_latencia(modelo, x, device, repeticiones=20, calentamiento=3):
    """Mediana en milisegundos de una predicción completa (14 días -> mapa semanal) en `device`."""
    modelo.eval().to(device)
    x = x.to(device)
    for _ in range(calentamiento):
        modelo(x)
    sincronizar(device)
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        modelo(x)
        sincronizar(device)
        tiempos.append(time.perf_counter() - inicio)
    return 1000 * float(np.median(tiempos))
