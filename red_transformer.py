"""Ejemplo sencillo de una red Transformer para clasificar secuencias.

Instala PyTorch si aún no lo tienes:
    pip install torch

Después ejecuta:
    python red_transformer.py

La tarea de ejemplo es detectar si una secuencia contiene el token 1.
"""

import math
import random

import torch
from torch import nn


def crear_datos(cantidad_por_clase=250, largo_secuencia=6, tam_vocabulario=16):
    """Crea secuencias de ejemplo y sus etiquetas: 0 o 1."""
    secuencias = []
    etiquetas = []

    for etiqueta in (0, 1):
        for _ in range(cantidad_por_clase):
            # Los tokens del 2 en adelante son palabras comunes del ejemplo.
            secuencia = [
                random.randint(2, tam_vocabulario - 1)
                for _ in range(largo_secuencia)
            ]

            if etiqueta == 1:
                # Insertamos el token especial 1 en una posición al azar.
                posicion = random.randrange(largo_secuencia)
                secuencia[posicion] = 1

            secuencias.append(secuencia)
            etiquetas.append(etiqueta)

    # Mezclamos ejemplos positivos y negativos para evitar aprender el orden.
    ejemplos = list(zip(secuencias, etiquetas))
    random.shuffle(ejemplos)
    secuencias, etiquetas = zip(*ejemplos)

    return (
        torch.tensor(secuencias, dtype=torch.long),
        torch.tensor(etiquetas, dtype=torch.long),
    )


class CodificacionPosicional(nn.Module):
    """Añade a cada token información sobre su posición en la secuencia."""

    def __init__(self, dimension, largo_maximo):
        super().__init__()

        posiciones = torch.arange(largo_maximo, dtype=torch.float32).unsqueeze(1)
        escala = torch.exp(
            torch.arange(0, dimension, 2, dtype=torch.float32)
            * (-math.log(10000.0) / dimension)
        )

        codificacion = torch.zeros(largo_maximo, dimension)
        codificacion[:, 0::2] = torch.sin(posiciones * escala)
        codificacion[:, 1::2] = torch.cos(posiciones * escala)

        # buffer guarda esta matriz junto al modelo, pero no la entrena.
        self.register_buffer("codificacion", codificacion.unsqueeze(0))

    def forward(self, representaciones):
        largo = representaciones.size(1)
        return representaciones + self.codificacion[:, :largo, :]


class ClasificadorTransformer(nn.Module):
    """Convierte una secuencia de tokens en una de dos clases."""

    def __init__(self, tam_vocabulario, dimension=32, cabezas=4, capas=2):
        super().__init__()

        # La capa de embedding transforma cada número de token en un vector.
        self.embedding = nn.Embedding(tam_vocabulario, dimension)
        self.posiciones = CodificacionPosicional(dimension, largo_maximo=6)

        # La atención permite que cada token consulte a los demás tokens.
        capa = nn.TransformerEncoderLayer(
            d_model=dimension,
            nhead=cabezas,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(capa, num_layers=capas)

        # Dos valores de salida: puntuación para clase 0 y para clase 1.
        self.clasificador = nn.Linear(dimension, 2)

    def forward(self, secuencias):
        # Convertimos los tokens en vectores y añadimos su posición.
        vectores = self.embedding(secuencias) * math.sqrt(self.embedding.embedding_dim)
        vectores = self.posiciones(vectores)

        # El codificador Transformer actualiza cada vector con autoatención.
        vectores = self.transformer(vectores)

        # Promediamos los vectores para representar toda la secuencia.
        resumen = vectores.mean(dim=1)
        return self.clasificador(resumen)


def entrenar_modelo():
    """Entrena el modelo y muestra predicciones de ejemplo."""
    random.seed(7)
    torch.manual_seed(7)

    tam_vocabulario = 16
    secuencias, etiquetas = crear_datos(tam_vocabulario=tam_vocabulario)
    modelo = ClasificadorTransformer(tam_vocabulario=tam_vocabulario)

    # CrossEntropy combina la comparación de predicciones con la función softmax.
    funcion_perdida = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(modelo.parameters(), lr=0.003)

    epocas = 15
    tam_lote = 32

    for epoca in range(epocas):
        modelo.train()
        orden = torch.randperm(len(secuencias))
        perdida_total = 0.0

        # Entrenamos con pequeños lotes de ejemplos.
        for inicio in range(0, len(secuencias), tam_lote):
            indices = orden[inicio : inicio + tam_lote]
            lote_secuencias = secuencias[indices]
            lote_etiquetas = etiquetas[indices]

            optimizador.zero_grad()
            puntuaciones = modelo(lote_secuencias)
            perdida = funcion_perdida(puntuaciones, lote_etiquetas)
            perdida.backward()
            optimizador.step()

            perdida_total += perdida.item() * len(indices)

        promedio = perdida_total / len(secuencias)
        print(f"Época {epoca + 1:02}/{epocas} | pérdida: {promedio:.4f}")

    # Probamos una secuencia con el token 1 y otra que no lo contiene.
    ejemplos_nuevos = torch.tensor(
        [
            [4, 7, 1, 3, 9, 2],  # Debe pertenecer a la clase 1.
            [4, 7, 5, 3, 9, 2],  # Debe pertenecer a la clase 0.
        ],
        dtype=torch.long,
    )

    modelo.eval()
    with torch.no_grad():
        puntuaciones = modelo(ejemplos_nuevos)
        probabilidades = torch.softmax(puntuaciones, dim=1)
        predicciones = torch.argmax(probabilidades, dim=1)

    print("\nPredicciones (1 = contiene el token 1):")
    for secuencia, prediccion, probabilidad in zip(
        ejemplos_nuevos, predicciones, probabilidades
    ):
        print(
            f"  {secuencia.tolist()} -> clase {prediccion.item()} "
            f"(confianza: {probabilidad[prediccion].item():.1%})"
        )


if __name__ == "__main__":
    entrenar_modelo()
