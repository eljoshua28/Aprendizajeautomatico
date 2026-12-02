
import cv2
from ultralytics import YOLO

# 1. Cargar la CNN preentrenada
modelo = YOLO("yolov8n.pt")

# 2. Objetos y mensajes personalizados
acciones = {
    "person": ("Persona", "Bienvenido a clase!"),
    "cell phone": ("Celular", "Prohibido usar el celular!"),
    "bottle": ("Botella", "Recuerda hidratarte!"),
    "laptop": ("Computadora", "Hora de programar!"),
    "cup": ("Taza", "Hora del cafe!"),
    "book": ("Libro", "Es momento de estudiar!"),
    "chair": ("Silla", "Puedes tomar asiento!"),
    "dog": ("Perro", "Mascota detectada!"),
    "cat": ("Gato", "Hola, gatito!"),
    "mouse": ("Raton", "Accesorio detectado!"),
    "keyboard": ("Teclado", "Listo para programar!"),
    "remote": ("Control remoto", "Control detectado!")
}

# 3. Colores personalizados (BGR)
colores = {
    "person": (0, 255, 0),
    "cell phone": (0, 0, 255),
    "bottle": (255, 180, 0),
    "laptop": (255, 0, 255),
    "cup": (0, 165, 255),
    "book": (255, 255, 0)
}

# 4. Abrir la camara
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("Error al abrir la camara")
    exit()

print("Detector YOLOv8 iniciado")
print("Presiona Q para salir")

# 5. Capturar video en tiempo real
while True:

    ret, frame = camara.read()

    if not ret:
        break

    # 6. Ejecutar la CNN
    resultados = modelo.predict(
        frame,
        conf=0.55,
        imgsz=416,
        verbose=False
    )

    mensajes = []

    # 7. Recorrer los objetos detectados
    for resultado in resultados:

        for caja in resultado.boxes:

            clase = int(caja.cls.item())
            confianza = float(caja.conf.item())
            nombre = modelo.names[clase]

            # Obtener coordenadas del objeto
            x1, y1, x2, y2 = map(
                int, caja.xyxy[0].tolist()
            )

            # Obtener nombre y mensaje
            if nombre in acciones:
                objeto, mensaje = acciones[nombre]

                if mensaje not in mensajes:
                    mensajes.append(mensaje)
            else:
                objeto = nombre

            color = colores.get(nombre, (255, 255, 255))

            # 8. Dibujar rectangulo
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Mostrar nombre y confianza
            etiqueta = f"{objeto}: {confianza * 100:.1f}%"

            cv2.putText(
                frame,
                etiqueta,
                (max(0, x1), max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # 9. Mostrar mensajes personalizados
    for i, mensaje in enumerate(mensajes):

        cv2.putText(
            frame,
            mensaje,
            (10, 30 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    # 10. Mostrar resultado
    cv2.imshow("Detector inteligente - YOLOv8", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 11. Liberar recursos
camara.release()
cv2.destroyAllWindows()












