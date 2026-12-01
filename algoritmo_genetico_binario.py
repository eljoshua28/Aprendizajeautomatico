"""Algoritmo genético binario: busca una cadena compuesta por unos.

Ejecuta el ejemplo con:
    python algoritmo_genetico_binario.py

El algoritmo usa selección por torneo, cruce de un punto y mutación de bits.
"""
from dataclasses import dataclass
import math
import random
from typing import Callable


@dataclass
class ResultadoAG:
    """Resumen de la mejor solución que encontró el algoritmo."""
    mejor_individuo: list[int]
    mejor_fitness: float
    historial: list[float]
    generaciones: int


def algoritmo_genetico_binario(
    fitness: Callable[[list[int]], float],
    longitud: int,
    *,
    tamano_poblacion: int = 80,
    generaciones: int = 100,
    probabilidad_cruce: float = 0.8,
    probabilidad_mutacion: float = 0.01,
    elitismo: int = 1,
    tamano_torneo: int = 3,
    semilla: int | None = None,
) -> ResultadoAG:
    """Maximiza ``fitness`` usando individuos formados solo por 0 y 1.

    ``fitness`` recibe una lista, por ejemplo ``[1, 0, 1, 1]``, y devuelve
    qué tan buena es esa solución. Un valor mayor se considera mejor.
    """
    if longitud < 1:
        raise ValueError("La longitud del individuo debe ser al menos 1.")
    if tamano_poblacion < 2:
        raise ValueError("La población debe tener al menos 2 individuos.")
    if generaciones < 1:
        raise ValueError("Debe haber al menos 1 generación.")
    if not 0 <= probabilidad_cruce <= 1 or not 0 <= probabilidad_mutacion <= 1:
        raise ValueError("Las probabilidades deben estar entre 0 y 1.")
    if not 0 <= elitismo < tamano_poblacion:
        raise ValueError("El elitismo debe estar entre 0 y población - 1.")
    if tamano_torneo < 1:
        raise ValueError("El tamaño del torneo debe ser al menos 1.")

    azar = random.Random(semilla)

    def evaluar(individuo: list[int]) -> float:
        valor = float(fitness(individuo))
        if not math.isfinite(valor):
            raise ValueError("La función fitness debe devolver un número finito.")
        return valor

    # Crea una lista aleatoria de individuos, cada uno con longitud fija.
    poblacion = [
        [azar.randint(0, 1) for _ in range(longitud)]
        for _ in range(tamano_poblacion)
    ]
    mejor_individuo = poblacion[0].copy()
    mejor_fitness = -math.inf
    historial: list[float] = []

    for numero_generacion in range(generaciones + 1):
        puntuaciones = [evaluar(individuo) for individuo in poblacion]

        # Conserva la mejor solución encontrada hasta esta generación.
        indice_mejor = max(range(tamano_poblacion), key=lambda i: puntuaciones[i])
        if puntuaciones[indice_mejor] > mejor_fitness:
            mejor_fitness = puntuaciones[indice_mejor]
            mejor_individuo = poblacion[indice_mejor].copy()
        historial.append(mejor_fitness)

        # La última generación ya fue evaluada; no hace falta crear otra.
        if numero_generacion == generaciones:
            break

        # Elitismo copia sin cambios a los mejores individuos de la generación.
        orden = sorted(range(tamano_poblacion), key=lambda i: puntuaciones[i], reverse=True)
        siguiente_generacion = [poblacion[i].copy() for i in orden[:elitismo]]

        while len(siguiente_generacion) < tamano_poblacion:
            # El torneo elige al azar y devuelve al participante con mayor fitness.
            padre1 = elegir_por_torneo(poblacion, puntuaciones, tamano_torneo, azar)
            padre2 = elegir_por_torneo(poblacion, puntuaciones, tamano_torneo, azar)

            # El cruce de un punto combina las partes de los dos padres.
            hijo1, hijo2 = padre1.copy(), padre2.copy()
            if longitud > 1 and azar.random() < probabilidad_cruce:
                punto = azar.randint(1, longitud - 1)
                hijo1 = padre1[:punto] + padre2[punto:]
                hijo2 = padre2[:punto] + padre1[punto:]

            # La mutación invierte algunos bits para probar nuevas soluciones.
            for hijo in (hijo1, hijo2):
                for posicion in range(longitud):
                    if azar.random() < probabilidad_mutacion:
                        hijo[posicion] = 1 - hijo[posicion]
                siguiente_generacion.append(hijo)
                if len(siguiente_generacion) == tamano_poblacion:
                    break

        poblacion = siguiente_generacion

    return ResultadoAG(mejor_individuo, mejor_fitness, historial, generaciones)


def elegir_por_torneo(
    poblacion: list[list[int]],
    puntuaciones: list[float],
    tamano_torneo: int,
    azar: random.Random,
) -> list[int]:
    """Elige al azar varios candidatos y devuelve el mejor de ellos."""
    participantes = [azar.randrange(len(poblacion)) for _ in range(tamano_torneo)]
    ganador = max(participantes, key=lambda i: puntuaciones[i])
    return poblacion[ganador]


def contar_unos(individuo: list[int]) -> int:
    """Ejemplo de fitness: premia cada bit que vale 1."""
    return sum(individuo)


def main() -> None:
    resultado = algoritmo_genetico_binario(
        contar_unos,
        longitud=40,
        tamano_poblacion=80,
        generaciones=100,
        probabilidad_cruce=0.8,
        probabilidad_mutacion=0.01,
        semilla=None,  # Usa una secuencia aleatoria nueva en cada ejecución.
    )
    cadena = "".join(map(str, resultado.mejor_individuo))
    print("Mejor individuo:", cadena)
    print("Cantidad de unos:", int(resultado.mejor_fitness), "de", len(cadena))
    print("Generaciones:   ", resultado.generaciones)


if __name__ == "__main__":
    main()
