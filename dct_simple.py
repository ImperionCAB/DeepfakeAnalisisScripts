import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys


def analyze_dct(image_path):
    """
    Realiza un análisis DCT sobre una imagen para visualizar y calcular
    la distribución de sus frecuencias.
    """
    print(f"Analizando: {image_path}...")

    # 1. Cargar la imagen en escala de grises
    # La DCT se aplica típicamente sobre un solo canal (luminancia/escala de grises)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: No se pudo cargar la imagen. Verifica la ruta.")
        return

    # 2. Convertir a float32 (Requerido por la función cv2.dct)
    # Normalizamos los valores entre 0 y 1 para mayor estabilidad
    img_float = np.float32(img) / 255.0

    # 3. Aplicar la Transformada Discreta de Coseno (DCT)
    dct_result = cv2.dct(img_float)

    # 4. Calcular el espectro de magnitud en escala logarítmica (para visualización)
    # Sumamos un valor pequeño (1e-5) para evitar el logaritmo de cero
    dct_log = np.log(np.abs(dct_result) + 1e-5)

    # 5. Extraer características: Energía de Altas vs Bajas Frecuencias
    h, w = dct_result.shape

    # Crear una máscara para separar las bajas frecuencias
    # Las bajas frecuencias se agrupan en la esquina superior izquierda
    mask = np.zeros((h, w), dtype=bool)
    mask[:h // 4, :w // 4] = True  # Consideramos el 25% superior izquierdo como "bajas frecuencias"

    # Calcular la suma absoluta de los coeficientes (energía)
    low_freq_energy = np.sum(np.abs(dct_result[mask]))
    high_freq_energy = np.sum(np.abs(dct_result[~mask]))
    total_energy = low_freq_energy + high_freq_energy

    # Calcular la proporción de altas frecuencias
    high_freq_ratio = high_freq_energy / total_energy

    print("-" * 30)
    print(f"Energía Total: {total_energy:.2f}")
    print(f"Proporción de Altas Frecuencias: {high_freq_ratio:.4f}")

    # --- EXPECTATIVA VS REALIDAD ---
    # Las imágenes reales suelen tener un decaimiento natural y suave hacia las altas frecuencias.
    # Los deepfakes (especialmente GANs) pueden mostrar caídas abruptas o picos anómalos.
    # IMPORTANTE: Este umbral es estrictamente educativo.
    umbral_arbitrario = 0.05
    if high_freq_ratio < umbral_arbitrario:
        print(">> ADVERTENCIA: Baja energía en altas frecuencias. (Posible anomalía generativa)")
    else:
        print(">> Resultado preliminar: Distribución de frecuencias dentro de parámetros normales.")
    print("-" * 30)

    # 6. Visualización
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Imagen Original')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    # Usamos un mapa de calor (viridis) para resaltar la distribución de los coeficientes DCT
    plt.imshow(dct_log, cmap='viridis')
    plt.title('Espectro DCT (Dominio de Frecuencia)')
    plt.colorbar(label='Magnitud Logarítmica')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig('resultado_dct.png', bbox_inches='tight')
    print("Imagen guardada como resultado_dct.png")


# ==========================================
# Ejecución del script
# ==========================================
if __name__ == "__main__":
    analyze_dct(sys.argv[1])