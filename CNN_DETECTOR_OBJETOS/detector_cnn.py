
import cv2
import numpy as np
from pathlib import Path

# 1. Categorias que reconoce la CNN
CLASES = [
    "Fondo", "Avion", "Bicicleta", "Pajaro",
    "Barco", "Botella", "Autobus", "Automovil",
    "Gato", "Silla", "Vaca", "Mesa",
    "Perro", "Caballo", "Motocicleta", "Persona",
    "Planta", "Oveja", "Sofa", "Tren", "Television"
]

# 2. Cargar la red neuronal preentrenada
ruta = Path(__file__).resolve().parent

red = cv2.dnn.readNetFromCaffe(
    str(ruta / "deploy.prototxt"),
    str(ruta / "mobilenet_iter_73000.caffemodel")
)

# 3. Acciones segun el objeto detectado
acciones = {
    "Persona": "Bienvenido a clase!",
    "Botella": "Recuerda hidratarte!",
    "Silla": "Puedes tomar asiento!",
    "Perro": "Mascota detectada!",
    "Gato": "Hola, gatito!",
    "Television": "Pantalla detectada!"
}

# 4. Abrir la camara
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("Error: no se pudo abrir la camara")
    exit()

print("CNN iniciada correctamente")
print("Presiona Q para salir")

# 5. Procesar video en tiempo real
while True:

    ret, frame = camara.read()

    if not ret:
        break

    alto, ancho = frame.shape[:2]

    # 6. Preparar la imagen para la CNN
    blob = cv2.dnn.blobFromImage(
        frame,
        scalefactor=0.007843,
        size=(300, 300),
        mean=(127.5, 127.5, 127.5)
    )

    # 7. Ejecutar la red neuronal
    red.setInput(blob)
    detecciones = red.forward()

    mensajes = []

    # 8. Analizar las detecciones
    for i in range(detecciones.shape[2]):

        confianza = detecciones[0, 0, i, 2]

        # Mostrar detecciones superiores al 50%
        if confianza > 0.50:

            indice = int(detecciones[0, 0, i, 1])

            if indice <= 0 or indice >= len(CLASES):
                continue

            objeto = CLASES[indice]

            caja = detecciones[0, 0, i, 3:7] * np.array(
                [ancho, alto, ancho, alto]
            )

            x1, y1, x2, y2 = caja.astype("int")

            etiqueta = f"{objeto}: {confianza * 100:.1f}%"

            # 9. Dibujar rectangulo y etiqueta
            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame, etiqueta,
                (max(0, x1), max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            # 10. Ejecutar una accion
            if objeto in acciones:
                mensaje = acciones[objeto]

                if mensaje not in mensajes:
                    mensajes.append(mensaje)

    # Mostrar mensajes en pantalla
    for i, mensaje in enumerate(mensajes):
        cv2.putText(
            frame, mensaje,
            (10, 30 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 255), 2
        )

    cv2.imshow("Detector de objetos - CNN", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 11. Liberar recursos
camara.release()
cv2.destroyAllWindows()
