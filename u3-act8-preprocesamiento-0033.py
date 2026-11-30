## Keyla Paola Nc = 0033 | Fecha 30/nov/2026
# ============================================================
# PREPROCESAMIENTO DE IMAGEN CON OPENCV
# ============================================================
import cv2
import numpy as np
import os
print("-----Keyla Paola Nc = 0033-----")

# 1. Cargar la imagen a color
img = cv2.imread('caballo.jpg', cv2.IMREAD_COLOR)

# Verificar que la imagen cargó correctamente
if img is None:
    print("Error: No se encontró 'caballo.jpg' en la carpeta actual.")
else:
    # 2. Apagar los canales Azul (0) y Rojo (2) para dejar solo el Verde (1)
    img[:, :, 0] = 0
    img[:, :, 2] = 0

    # 3. Mostrar la imagen
    cv2.imshow('Imagen Verde - Caballo', img)
    
    # Esperar a que presiones cualquier tecla para cerrar la ventana
    cv2.waitKey(0)
    cv2.destroyAllWindows()
# 1. CONFIGURACION INICIAL
ruta = os.path.dirname(os.path.abspath(__file__))

ruta_imagen = os.path.join(ruta, "caballo.jpg")

carpeta_resultados = os.path.join(ruta, "resultados")

os.makedirs(carpeta_resultados, exist_ok=True)

# 2. CARGAR IMAGEN
img = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)

if img is None:
    print("Error: No se pudo cargar caballo.jpg")

else:
    print("Imagen cargada correctamente")

    # 3. GUARDAR IMAGEN ORIGINAL
    cv2.imwrite(
        os.path.join(carpeta_resultados, "01_original.jpg"), img
    )

    # 4. CONVERTIR A ESCALA DE GRISES
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    cv2.imwrite(
        os.path.join(carpeta_resultados, "02_grises.jpg"), gris
    )

    # 5. REDIMENSIONAR IMAGEN
    img_resize = cv2.resize(
        img,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    cv2.imwrite(
        os.path.join(carpeta_resultados, "03_redimensionada.jpg"),
        img_resize
    )

    # 6. NORMALIZAR IMAGEN
    imagen_normalizada = cv2.normalize(
        img_resize,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    cv2.imwrite(
        os.path.join(carpeta_resultados, "04_normalizada.jpg"),
        imagen_normalizada
    )

    # 7. DETECTAR BORDES
    bordes = cv2.Canny(gris, 100, 200)

    cv2.imwrite(
        os.path.join(carpeta_resultados, "05_bordes.jpg"),
        bordes
    )

    # 8. APLICAR DESENFOQUE GAUSSIANO
    desenfoque = cv2.GaussianBlur(
        img,
        (5, 5),
        0
    )

    cv2.imwrite(
        os.path.join(carpeta_resultados, "06_desenfoque.jpg"),
        desenfoque
    )

    # 9. MOSTRAR RESULTADOS
    cv2.imshow("Imagen Original - caballo", img)
    cv2.imshow("Imagen en Grises", gris)
    cv2.imshow("Imagen Redimensionada", img_resize)
    cv2.imshow("Imagen Normalizada", imagen_normalizada)
    cv2.imshow("Deteccion de Bordes", bordes)
    cv2.imshow("Desenfoque Gaussiano", desenfoque)

    print("Preprocesamiento terminado correctamente.")
    print("Resultados guardados en la carpeta resultados.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
print("-----Keyla Paola Nc = 0033------")
