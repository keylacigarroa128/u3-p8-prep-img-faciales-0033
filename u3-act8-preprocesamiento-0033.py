## Keyla Paola Nc = 0033 | Fecha 30/nov/2026
import cv2
import numpy as np
import os
import math

# Crear carpeta de resultados
os.makedirs("resultados", exist_ok=True)

# 1. Cargar imagen
img = cv2.imread("tomholland.jpg")

if img is None:
    print("Error: No se pudo cargar tomholland.jpg")
    exit()

cv2.imshow("Imagen original", img)
cv2.imwrite("resultados/01_original.jpg", img)

# 2. Convertir a escala de grises
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imshow("Escala de grises", gray)
cv2.imwrite("resultados/02_grises.jpg", gray)

# 3. Detectar rostro y ojos
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

if len(faces) == 0:

    print("No se detectaron rostros.")

    rotated = img.copy()
    face_boxes = rotated.copy()
    crop = rotated.copy()

else:

    # Tomar el primer rostro detectado
    (x, y, w, h) = faces[0]

    # Dibujar rectangulo del rostro
    face_img = img.copy()

    cv2.rectangle(
        face_img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.imshow("Rostro detectado", face_img)
    cv2.imwrite("resultados/03_rostro.jpg", face_img)

    # Detectar ojos dentro del rostro
    roi_gray = gray[y:y+h, x:x+w]

    eyes = eye_cascade.detectMultiScale(
        roi_gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    # Dibujar cuadros en los ojos
    eyes_img = img.copy()

    for (ex, ey, ew, eh) in eyes:

        cv2.rectangle(
            eyes_img,
            (x + ex, y + ey),
            (x + ex + ew, y + ey + eh),
            (255, 0, 0),
            2
        )

    cv2.imshow("Deteccion de ojos", eyes_img)
    cv2.imwrite("resultados/04_ojos.jpg", eyes_img)

    # 4. Imagen con rostro y ojos detectados
    # Crear copia de la imagen original
    face_eyes_img = img.copy()

    # Dibujar rectangulo verde en el rostro
    cv2.rectangle(
        face_eyes_img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    # Dibujar rectangulos blancos en los ojos
    for (ex, ey, ew, eh) in eyes:

        cv2.rectangle(
            face_eyes_img,
            (x + ex, y + ey),
            (x + ex + ew, y + ey + eh),
            (255, 255, 255),
            2
        )

    cv2.imshow(
        "Rostro y ojos detectados",
        face_eyes_img
    )

    cv2.imwrite(
        "resultados/05_rostro_y_ojos.jpg",
        face_eyes_img
    )

    # 5. Enderezar imagen usando los ojos
    if len(eyes) >= 2:

        # Ordenar ojos de izquierda a derecha
        eyes = sorted(eyes, key=lambda e: e[0])

        eye1 = eyes[0]
        eye2 = eyes[1]

        # Obtener centros de los ojos
        x1 = eye1[0] + eye1[2] / 2
        y1 = eye1[1] + eye1[3] / 2

        x2 = eye2[0] + eye2[2] / 2
        y2 = eye2[1] + eye2[3] / 2

        # Calcular angulo de inclinacion
        angle = math.degrees(
            math.atan2(y2 - y1, x2 - x1)
        )

        rows, cols = img.shape[:2]

        # Crear matriz de rotacion
        M = cv2.getRotationMatrix2D(
            (cols / 2, rows / 2),
            angle,
            1
        )

        # Rotar imagen
        rotated = cv2.warpAffine(
            img,
            M,
            (cols, rows)
        )

    else:

        print("No se encontraron suficientes ojos.")
        print("Se conserva la imagen original.")

        rotated = img.copy()

    # Mostrar imagen enderezada sin cuadros
    cv2.imshow("Imagen enderezada", rotated)
    cv2.imwrite("resultados/06_enderezada.jpg", rotated)

    # 6. Detectar nuevamente el rostro en imagen enderezada
    rotated_gray = cv2.cvtColor(
        rotated,
        cv2.COLOR_BGR2GRAY
    )

    rotated_faces = face_cascade.detectMultiScale(
        rotated_gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    # Crear copia para dibujar los dos cuadros
    face_boxes = rotated.copy()

    if len(rotated_faces) > 0:

        # Obtener coordenadas del rostro
        (rx, ry, rw, rh) = rotated_faces[0]

        # CUADRO 1: Rectangulo exterior
        cv2.rectangle(
            face_boxes,
            (rx, ry),
            (rx + rw, ry + rh),
            (0, 255, 0),
            2
        )

        # Calcular margenes del segundo cuadro
        margin_x = int(rw * 0.10)
        margin_y = int(rh * 0.10)

        # CUADRO 2: Rectangulo interior
        cv2.rectangle(
            face_boxes,
            (rx + margin_x, ry + margin_y),
            (rx + rw - margin_x, ry + rh - margin_y),
            (0, 255, 0),
            2
        )

    else:

        print("No se detecto el rostro despues de enderezar.")

    # Mostrar imagen con dos cuadros verdes
    cv2.imshow(
        "Imagen enderezada con dos cuadros",
        face_boxes
    )

    cv2.imwrite(
        "resultados/07_enderezada_dos_cuadros.jpg",
        face_boxes
    )

    # 7. Recortar rostro con margen
    if len(rotated_faces) > 0:

        padding = 10

        x_start = max(0, rx - padding)
        y_start = max(0, ry - padding)

        x_end = min(rotated.shape[1], rx + rw + padding)
        y_end = min(rotated.shape[0], ry + rh + padding)

        # Recortar desde la imagen sin cuadros
        crop = rotated[y_start:y_end, x_start:x_end]

    else:

        print("No se pudo recortar el rostro.")
        crop = rotated.copy()

    cv2.imshow("Rostro recortado", crop)
    cv2.imwrite("resultados/08_recortada.jpg", crop)

    # 8. Redimensionar imagen
    resized = cv2.resize(
        crop,
        (300, 300),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow("Imagen redimensionada", resized)
    cv2.imwrite("resultados/09_redimensionada.jpg", resized)

    # 9. Normalizar imagen
    normalized = cv2.normalize(
        resized,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    cv2.imshow("Imagen normalizada", normalized)
    cv2.imwrite("resultados/10_normalizada.jpg", normalized)

    # 10. Aplicar filtro verde
    green = img.copy()

    green[:, :, 0] = 0  # Eliminar azul
    green[:, :, 2] = 0  # Eliminar rojo

    cv2.imshow("Imagen con filtro verde", green)
    cv2.imwrite("resultados/11_canal_verde.jpg", green)

    # 11. Aplicar filtro rojo
    red = img.copy()

    red[:, :, 0] = 0  # Eliminar azul
    red[:, :, 1] = 0  # Eliminar verde

    cv2.imshow("Imagen con filtro rojo", red)
    cv2.imwrite("resultados/12_canal_rojo.jpg", red)

    # 12. Aplicar filtro azul
    blue = img.copy()

    blue[:, :, 1] = 0  # Eliminar verde
    blue[:, :, 2] = 0  # Eliminar rojo

    cv2.imshow("Imagen con filtro azul", blue)
    cv2.imwrite("resultados/13_canal_azul.jpg", blue)


# Mantener ventanas abiertas hasta presionar una tecla
cv2.waitKey(0)

# Cerrar todas las ventanas
cv2.destroyAllWindows()

print("Procesamiento terminado.")
print("Revisa la carpeta resultados.")

print("-----Keyla Paola Nc = 0033------")
