#!/usr/bin/env python3
"""
Script de prueba para verificar que el reconocimiento facial funciona
"""

import cv2
import sys


def test_camera():
    """Prueba básica de la cámara"""
    print("Probando acceso a la cámara...")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: No se pudo acceder a la cámara")
        return False

    print("Cámara accesible")

    # Capturar un frame de prueba
    ret, frame = cap.read()

    if ret:
        print("Captura de video funcional")
        print(f"Resolución: {frame.shape[1]}x{frame.shape[0]}")
    else:
        print("Error capturando video")
        cap.release()
        return False

    cap.release()
    return True


def test_face_detection():
    """Prueba la detección de rostros"""
    print("\nProbando detección de rostros...")

    # Cargar clasificador
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    if face_cascade.empty():
        print("Error: No se pudo cargar el clasificador de rostros")
        return False

    print("✅ Clasificador de rostros cargado")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: No se pudo acceder a la cámara")
        return False

    print("Presiona 'q' para salir de la prueba")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convertir a escala de grises
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detectar rostros
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        # Dibujar rectángulos
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, "Rostro detectado", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # Mostrar información
        cv2.putText(frame, f"Rostros: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Presiona 'q' para salir", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow('Prueba de Detección', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Prueba de detección completada")
    return True


def main():
    print("="*50)
    print("    PRUEBA DEL SISTEMA DE RECONOCIMIENTO FACIAL")
    print("="*50)

    # Probar cámara
    if not test_camera():
        print("\n Falló la prueba de cámara")
        sys.exit(1)

    # Probar detección
    if not test_face_detection():
        print("\n Falló la prueba de detección")
        sys.exit(1)

    print("\n ¡Todas las pruebas pasaron exitosamente!")
    print("El sistema está listo para usar.")


if __name__ == "__main__":
    main()
