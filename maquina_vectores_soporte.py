"""Máquina de vectores de soporte (SVM) lineal para dos clases.

Ejecuta el ejemplo con:
    python maquina_vectores_soporte.py

La SVM aprende una línea que separa ejemplos etiquetados como -1 y +1.
Solo utiliza la biblioteca estándar de Python.
"""

import random


class MaquinaVectoresSoporte:
    """Clasificador lineal entrenado con descenso de subgradiente estocástico."""

    def __init__(self, tasa_aprendizaje=0.01, regularizacion=0.01,
                 epocas=1000, semilla=42):
        # La tasa controla el tamaño de cada ajuste de los pesos.
        self.tasa_aprendizaje = tasa_aprendizaje
        # La regularización evita que los pesos crezcan demasiado.
        self.regularizacion = regularizacion
        self.epocas = epocas
        self.semilla = semilla
        self.pesos = None
        self.sesgo = 0.0

    def entrenar(self, datos, etiquetas):
        """Ajusta la línea divisoria usando datos con etiquetas -1 o +1."""
        if not datos:
            raise ValueError("La lista de datos no puede estar vacía.")
        if len(datos) != len(etiquetas):
            raise ValueError("Debe haber una etiqueta por cada dato.")

        dimensiones = len(datos[0])
        if dimensiones == 0 or any(len(punto) != dimensiones for punto in datos):
            raise ValueError("Todos los datos deben tener las mismas dimensiones.")
        if any(etiqueta not in (-1, 1) for etiqueta in etiquetas):
            raise ValueError("Las etiquetas deben ser -1 o +1.")
        if len(set(etiquetas)) < 2:
            raise ValueError("Se necesitan ejemplos de las dos clases: -1 y +1.")

        # Empezamos con una línea sin inclinación: todos los pesos en cero.
        self.pesos = [0.0] * dimensiones
        self.sesgo = 0.0
        generador = random.Random(self.semilla)
        indices = list(range(len(datos)))

        # Cada época recorre los ejemplos en orden aleatorio.
        for _ in range(self.epocas):
            generador.shuffle(indices)

            for indice in indices:
                punto = datos[indice]
                etiqueta = etiquetas[indice]
                margen = etiqueta * (self._puntaje(punto))

                # Siempre aplicamos la penalización para mantener pesos pequeños.
                for dimension in range(dimensiones):
                    self.pesos[dimension] -= (
                        self.tasa_aprendizaje
                        * 2
                        * self.regularizacion
                        * self.pesos[dimension]
                    )

                # Si el ejemplo está muy cerca o del lado incorrecto,
                # lo usamos para empujar la línea hacia una mejor separación.
                if margen < 1:
                    for dimension in range(dimensiones):
                        self.pesos[dimension] += (
                            self.tasa_aprendizaje * etiqueta * punto[dimension]
                        )
                    self.sesgo += self.tasa_aprendizaje * etiqueta

        return self

    def _puntaje(self, punto):
        """Calcula de qué lado de la línea cae un punto."""
        return sum(
            peso * valor for peso, valor in zip(self.pesos, punto)
        ) + self.sesgo

    def predecir(self, punto):
        """Devuelve -1 o +1 según el lado de la línea donde cae el punto."""
        if self.pesos is None:
            raise RuntimeError("Primero debes entrenar la máquina.")
        return 1 if self._puntaje(punto) >= 0 else -1


if __name__ == "__main__":
    # Ejemplos de dos grupos sencillos separados por una línea.
    datos_entrenamiento = [
        (-2.0, -1.0),
        (-1.5, -2.0),
        (-2.0, -2.0),
        (-1.0, -1.0),
        (1.0, 1.0),
        (1.5, 2.0),
        (2.0, 1.0),
        (2.0, 2.0),
    ]
    etiquetas_entrenamiento = [-1, -1, -1, -1, 1, 1, 1, 1]

    maquina = MaquinaVectoresSoporte()
    maquina.entrenar(datos_entrenamiento, etiquetas_entrenamiento)

    datos_nuevos = [(-1.8, -1.5), (1.8, 1.5), (-1.0, 1.0)]

    print("Clasificación con una SVM lineal")
    print(f"Pesos de la línea: {maquina.pesos}")
    print(f"Sesgo: {maquina.sesgo:.4f}")
    print("\nPredicciones (-1 o +1):")

    for punto in datos_nuevos:
        clase = maquina.predecir(punto)
        nombre = "Clase positiva" if clase == 1 else "Clase negativa"
        print(f"  {punto} -> {clase} ({nombre})")
