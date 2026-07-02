"""
Análisis de Reflejos Oculares (Catchlights) para Detección de Deepfakes
Compatible con MediaPipe v0.10.x (Tasks API)
Requiere: pip install mediapipe opencv-python numpy matplotlib
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import matplotlib.pyplot as plt
import sys
import os
import urllib.request


# ─────────────────────────────────────────────
# DESCARGA DEL MODELO (Tasks API)
# ─────────────────────────────────────────────
def obtener_modelo_mediapipe():
    model_path = 'face_landmarker.task'
    if not os.path.exists(model_path):
        print(f"[*] Descargando modelo de MediaPipe ({model_path})...")
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        try:
            urllib.request.urlretrieve(url, model_path)
            print("[*] Descarga completada.")
        except Exception as e:
            print(f"[ERROR] Falló la descarga: {e}")
            sys.exit(1)
    return model_path


# ─────────────────────────────────────────────
# FUNCIONES AUXILIARES
# ─────────────────────────────────────────────
def obtener_bounding_box(landmarks, indices, w, h, padding=5):
    """Extrae el recuadro que envuelve un grupo de landmarks (ej. un ojo)."""
    puntos = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in indices])
    x_min, y_min = np.min(puntos, axis=0).astype(int)
    x_max, y_max = np.max(puntos, axis=0).astype(int)

    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(w, x_max + padding)
    y_max = min(h, y_max + padding)

    return x_min, y_min, x_max, y_max


def aislar_reflejos(imagen_gris):
    """Aísla los brillos más intensos del ojo (Catchlights)."""
    # Buscar el percentil 95 de brillo
    umbral_dinamico = np.percentile(imagen_gris, 95)

    # Si el ojo es muy oscuro general, forzamos un mínimo para evitar detectar piel/esclerótica
    umbral = max(umbral_dinamico, 180)

    _, mascara_reflejo = cv2.threshold(imagen_gris, umbral, 255, cv2.THRESH_BINARY)
    return mascara_reflejo


# ─────────────────────────────────────────────
# FUNCIÓN PRINCIPAL
# ─────────────────────────────────────────────
def analizar_ojos(image_path):
    if not os.path.exists(image_path):
        print(f"[ERROR] Archivo no encontrado: {image_path}")
        sys.exit(1)

    print(f"\n{'=' * 55}")
    print(f"  ANÁLISIS DE REFLEJOS OCULARES (Catchlights)")
    print(f"  Imagen: {os.path.basename(image_path)}")
    print(f"{'=' * 55}")

    # 1. Cargar Imagen
    imagen_bgr = cv2.imread(image_path)
    imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
    imagen_gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)
    h, w = imagen_rgb.shape[:2]

    # 2. Configurar MediaPipe Tasks
    model_path = obtener_modelo_mediapipe()
    base_options = python.BaseOptions(model_asset_path=model_path)
    opciones = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )

    detector = vision.FaceLandmarker.create_from_options(opciones)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imagen_rgb)
    resultados = detector.detect(mp_image)

    if not resultados.face_landmarks:
        print("[ERROR] No se detectó ninguna cara.")
        sys.exit(1)

    landmarks = resultados.face_landmarks[0]

    # Índices exactos de los ojos en MediaPipe
    OJOS_IZQ = [33, 7, 163, 144, 145, 153, 154, 155, 133, 159]
    OJOS_DER = [362, 382, 381, 380, 374, 373, 390, 249, 263, 386]

    # 3. Recortar los ojos
    x1_i, y1_i, x2_i, y2_i = obtener_bounding_box(landmarks, OJOS_IZQ, w, h)
    x1_d, y1_d, x2_d, y2_d = obtener_bounding_box(landmarks, OJOS_DER, w, h)

    ojo_izq_color = imagen_rgb[y1_i:y2_i, x1_i:x2_i]
    ojo_der_color = imagen_rgb[y1_d:y2_d, x1_d:x2_d]
    ojo_izq_gris = imagen_gris[y1_i:y2_i, x1_i:x2_i]
    ojo_der_gris = imagen_gris[y1_d:y2_d, x1_d:x2_d]

    # Verificar que los ojos tengan un tamaño mínimo
    if ojo_izq_color.shape[0] < 10 or ojo_izq_color.shape[1] < 10:
        print("[ADVERTENCIA] Resolución demasiado baja para analizar reflejos con precisión.")

    # 4. Homogeneizar tamaños (Redimensionar derecho para que encaje con el izquierdo)
    dim_objetivo = (ojo_izq_gris.shape[1], ojo_izq_gris.shape[0])
    ojo_der_gris_res = cv2.resize(ojo_der_gris, dim_objetivo)
    ojo_der_color_res = cv2.resize(ojo_der_color, dim_objetivo)

    # 5. Extraer Reflejos
    reflejo_izq = aislar_reflejos(ojo_izq_gris)
    reflejo_der = aislar_reflejos(ojo_der_gris_res)

    # 6. Comparación de Coherencia
    # Calculamos la correlación de píxeles (qué tan parecidos son los patrones de luz)
    # Valores de -1 a 1. Mientras más cerca de 1, más coherente.
    if np.sum(reflejo_izq) == 0 and np.sum(reflejo_der) == 0:
        coherencia = 1.0  # Ojos completamente oscuros, sin reflejos anómalos
        estado_luz = "Sin reflejos detectables"
    else:
        estado_luz = "Reflejos detectados"
        resultado_corr = cv2.matchTemplate(reflejo_izq, reflejo_der, cv2.TM_CCOEFF_NORMED)
        coherencia = resultado_corr[0][0]

    # Convertir a un score de riesgo de Deepfake
    score_riesgo = 0.0
    razones = []

    if coherencia < 0.2:
        score_riesgo += 60
        razones.append(f"Incoherencia severa en reflejos (Similitud: {coherencia:.2f})")
    elif coherencia < 0.5:
        score_riesgo += 35
        razones.append(f"Asimetría lumínica en la córnea (Similitud: {coherencia:.2f})")

    # Penalizar si un ojo tiene luz y el otro es negro mate (muy común en GANs)
    pix_luz_izq = cv2.countNonZero(reflejo_izq)
    pix_luz_der = cv2.countNonZero(reflejo_der)
    ratio_luz = abs(pix_luz_izq - pix_luz_der) / (max(pix_luz_izq, pix_luz_der) + 1e-6)

    if ratio_luz > 0.8 and max(pix_luz_izq, pix_luz_der) > 5:
        score_riesgo += 30
        razones.append(f"Un ojo carece del brillo que el otro tiene (Desbalance: {ratio_luz:.2f})")

    score_riesgo = min(score_riesgo, 100.0)

    # 7. Visualización
    fig = plt.figure(figsize=(12, 8))
    fig.patch.set_facecolor("#1a1a2e")
    color_texto = "white"
    color_alerta = "#e74c3c" if score_riesgo > 50 else "#f39c12" if score_riesgo > 25 else "#2ecc71"

    fig.suptitle(f"Análisis Forense Ocular | Prob. de Manipulación: {score_riesgo}%",
                 fontsize=15, color=color_texto, fontweight="bold")

    # Fila 1: Ojos Originales
    ax1 = plt.subplot(2, 2, 1)
    ax1.imshow(ojo_izq_color)
    ax1.set_title("Ojo Izquierdo", color=color_texto)
    ax1.axis('off')

    ax2 = plt.subplot(2, 2, 2)
    ax2.imshow(ojo_der_color_res)
    ax2.set_title("Ojo Derecho (Alineado)", color=color_texto)
    ax2.axis('off')

    # Fila 2: Mapas de Reflejo
    ax3 = plt.subplot(2, 2, 3)
    ax3.imshow(reflejo_izq, cmap='magma')
    ax3.set_title("Mapa de Reflejo (Izq)", color=color_texto)
    ax3.axis('off')

    ax4 = plt.subplot(2, 2, 4)
    ax4.imshow(reflejo_der, cmap='magma')
    ax4.set_title("Mapa de Reflejo (Der)", color=color_texto)
    ax4.axis('off')

    # Info al pie de la figura
    info_text = f"Estado: {estado_luz} | Coherencia Estructural: {coherencia:.2f} (Ideal > 0.5)"
    plt.figtext(0.5, 0.05, info_text, ha="center", fontsize=11, color="#aaa", backgroundcolor="#1a1a2e")

    plt.tight_layout(rect=[0, 0.08, 1, 0.95])

    nombre_salida = "resultado_ojos.png"
    plt.savefig(nombre_salida, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())

    # Resumen en consola
    print(f"\n  ▶ Probabilidad de Deepfake (Base Ocular): {score_riesgo}%")
    print(f"  Índice de Coherencia: {coherencia:.3f}")
    print(f"  Desbalance de brillo: {ratio_luz:.3f}")
    if razones:
        print("\n  Indicadores de sospecha detectados:")
        for r in razones:
            print(f"    - {r}")
    print(f"\n  Resultado visual guardado en: {nombre_salida}")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python analisis_ojos.py <ruta_imagen>")
        sys.exit(1)

    analizar_ojos(sys.argv[1])