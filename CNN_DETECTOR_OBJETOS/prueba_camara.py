
import cv2

# Abrir la cámara de la computadora
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo abrir la cámara")
    exit()

while True:
    ret, frame = camara.read()

    if not ret:
        print("No se pudo capturar la imagen")
        break

    # Mostrar la imagen de la cámara
    cv2.imshow("Prueba de camara", frame)

    # Presionar Q para cerrar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camara.release()
cv2.destroyAllWindows()
