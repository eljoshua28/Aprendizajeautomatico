"""K-means sencillo para agrupar puntos según su cercanía.

Ejecuta el ejemplo con:
    python algoritmo_k_means.py

Solo usa la biblioteca estándar de Python.
"""

import random


def distancia_cuadrada(punto_a, punto_b):
    """Calcula la distancia al cuadrado entre dos puntos."""
    return sum((a - b) ** 2 for a, b in zip(punto_a, punto_b))


def asignar_puntos(puntos, centros):
    """Asigna cada punto al centro más cercano."""
    asignaciones = []

    for punto in puntos:
        # El índice del centro más cercano indica el grupo del punto.
        grupo = min(
            range(len(centros)),
            key=lambda indice: distancia_cuadrada(punto, centros[indice]),
        )
        asignaciones.append(grupo)

    return asignaciones


def calcular_nuevos_centros(puntos, asignaciones, centros, k):
    """Mueve cada centro al promedio de los puntos de su grupo."""
    nuevos_centros = []
    dimensiones = len(puntos[0])

    for grupo in range(k):
        miembros = [
            punto
            for punto, asignacion in zip(puntos, asignaciones)
            if asignacion == grupo
        ]

        if not miembros:
            # Si un grupo queda vacío, conservamos su centro para evitar
            # dividir entre cero. El algoritmo puede seguir iterando.
            nuevos_centros.append(centros[grupo])
            continue

        promedio = tuple(
            sum(punto[dimension] for punto in miembros) / len(miembros)
            for dimension in range(dimensiones)
        )
        nuevos_centros.append(promedio)

    return nuevos_centros


def k_means(puntos, k, max_iteraciones=100, tolerancia=0.000001, semilla=None):
    """Agrupa los puntos en k grupos y devuelve centros y asignaciones.

    Args:
        puntos: lista de puntos; cada punto es una tupla de números.
        k: cantidad de grupos que se quieren encontrar.
        max_iteraciones: límite para que el algoritmo no itere sin fin.
        tolerancia: movimiento mínimo de los centros para seguir iterando.
        semilla: número opcional para repetir la misma inicialización.
    """
    if not puntos:
        raise ValueError("La lista de puntos no puede estar vacía.")
    if not 1 <= k <= len(puntos):
        raise ValueError("k debe ser al menos 1 y no superar la cantidad de puntos.")

    dimensiones = len(puntos[0])
    if dimensiones == 0 or any(len(punto) != dimensiones for punto in puntos):
        raise ValueError("Todos los puntos deben tener las mismas dimensiones.")

    # Elegimos k puntos al azar como centros iniciales.
    generador = random.Random(semilla)
    centros = [tuple(punto) for punto in generador.sample(puntos, k)]

    for iteracion in range(1, max_iteraciones + 1):
        asignaciones = asignar_puntos(puntos, centros)
        nuevos_centros = calcular_nuevos_centros(
            puntos, asignaciones, centros, k
        )

        # Si todos los centros casi no se movieron, los grupos ya se estabilizaron.
        movimiento_maximo = max(
            distancia_cuadrada(antes, despues)
            for antes, despues in zip(centros, nuevos_centros)
        )
        centros = nuevos_centros

        if movimiento_maximo <= tolerancia**2:
            break

    # Volvemos a asignar usando los centros finales.
    asignaciones = asignar_puntos(puntos, centros)
    grupos = [
        [punto for punto, asignacion in zip(puntos, asignaciones) if asignacion == grupo]
        for grupo in range(k)
    ]

    return centros, grupos, iteracion


if __name__ == "__main__":
    # Hay dos conjuntos de puntos cercanos: uno alrededor de (1, 1)
    # y otro alrededor de (8, 8). K-means intentará descubrirlos.
    datos = [
        (1.0, 1.0),
        (1.5, 2.0),
        (2.0, 1.5),
        (2.5, 2.0),
        (7.0, 7.5),
        (8.0, 8.0),
        (8.5, 7.0),
        (9.0, 8.5),
    ]

    cantidad_de_grupos = 2
    centros, grupos, iteraciones = k_means(
        datos,
        k=cantidad_de_grupos,
        semilla=42,
    )

    print(f"Grupos encontrados: {cantidad_de_grupos}")
    print(f"Iteraciones: {iteraciones}")

    for indice, (centro, grupo) in enumerate(zip(centros, grupos), start=1):
        print(f"\nGrupo {indice}")
        print(f"  Centro: {centro}")
        print(f"  Puntos: {grupo}")
