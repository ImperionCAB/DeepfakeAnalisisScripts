import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern


def extract_lbp_and_histogram(image_path, radius=1, n_points=8):
    """
    Carga una imagen, calcula su mapa LBP y su histograma de frecuencias.

    Parámetros:
    - image_path: Ruta a la imagen que queremos analizar.
    - radius: Radio del círculo para calcular LBP (afecta la escala de la textura).
    - n_points: Número de puntos a considerar en el círculo (suele ser 8 * radio).
    """

    # 1. Cargar la imagen y convertirla a escala de grises
    # El LBP analiza texturas y contrastes de intensidad, por lo que el color no es necesario.
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("No se pudo cargar la imagen. Verifica la ruta.")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Para mostrarla correctamente
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Calcular el Patrón Binario Local (LBP)
    # Utilizamos el método 'uniform' que es menos sensible a la rotación y reduce la dimensionalidad.
    lbp_map = local_binary_pattern(gray_image, n_points, radius, method="uniform")

    # 3. Calcular el histograma del mapa LBP
    # El histograma es lo que realmente alimentarías a un modelo de Machine Learning (ej. SVM)
    n_bins = int(lbp_map.max() + 1)
    hist, _ = np.histogram(lbp_map.ravel(), bins=n_bins, range=(0, n_bins))

    # Normalizar el histograma para que las variaciones de tamaño de imagen no afecten
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)

    # 4. Visualización
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    # Mostrar imagen original
    ax1.imshow(image_rgb)
    ax1.set_title("Imagen Original")
    ax1.axis("off")

    # Mostrar el mapa LBP
    # Usamos el colormap 'gray' para ver las texturas resaltadas
    ax2.imshow(lbp_map, cmap="plasma")
    ax2.set_title(f"Mapa LBP (R={radius}, P={n_points})")
    ax2.axis("off")

    # Mostrar el Histograma
    ax3.bar(np.arange(n_bins), hist, color='blue', alpha=0.7)
    ax3.set_title("Histograma LBP (Características)")
    ax3.set_xlabel("Patrones Uniformes")
    ax3.set_ylabel("Frecuencia (Normalizada)")

    plt.tight_layout()
    plt.savefig('resultado_lbp_map.png', bbox_inches='tight')
    print("Imagen guardada como resultado_lbp_map.png")


    return lbp_map, hist


# === EJECUCIÓN ===
if __name__ == "__main__":
    # Sustituye 'tu_imagen.jpg' por la ruta de la imagen que quieres analizar
    ruta_imagen = sys.argv[1]

    try:
        # Se recomiendan valores (radius=1, n_points=8) o (radius=3, n_points=24)
        mapa, histograma = extract_lbp_and_histogram(ruta_imagen, radius=1, n_points=8)
        print("¡Procesamiento LBP completado!")
        print(f"La longitud del vector de características (histograma) es: {len(histograma)}")
    except Exception as e:
        print(f"Error: {e}")