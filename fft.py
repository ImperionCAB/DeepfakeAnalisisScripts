from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import sys

def fft_analysis(image_path):
    img = Image.open(image_path).convert("L")  # escala de grises
    img_array = np.array(img, dtype=np.float32)

    # Transformada de Fourier
    fft = np.fft.fft2(img_array)
    fft_shifted = np.fft.fftshift(fft)
    magnitude = np.log(np.abs(fft_shifted) + 1)

    # Visualización
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(magnitude, cmap="hot")
    plt.title("Espectro FFT")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.hist(magnitude.flatten(), bins=50, color="steelblue")
    plt.title("Distribución de frecuencias")

    plt.tight_layout()
    plt.savefig("resultado_fft.png")
    plt.savefig('resultado_fft.png', bbox_inches='tight')
    print("Imagen guardada como resultado_fft.png")

    return magnitude

fft_analysis(sys.argv[1])
