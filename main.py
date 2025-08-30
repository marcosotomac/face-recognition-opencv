#!/usr/bin/env python3
"""
Programa de Reconocimiento Facial con OpenCV
Incluye detección y reconocimiento de rostros en tiempo real
"""

import cv2
import face_recognition
import numpy as np
import os
from pathlib import Path


class FaceRecognizer:
    def __init__(self):
        # Cargar el clasificador de rostros de OpenCV
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # Listas para almacenar encodings y nombres de rostros conocidos
        self.known_face_encodings = []
        self.known_face_names = []

        # Crear carpeta para imágenes conocidas si no existe
        self.known_faces_dir = Path("known_faces")
        self.known_faces_dir.mkdir(exist_ok=True)

        # Cargar rostros conocidos
        self.load_known_faces()

    def load_known_faces(self):
        """Carga las imágenes de rostros conocidos desde la carpeta known_faces"""
        print("Cargando rostros conocidos...")

        # Extensiones de imagen soportadas
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

        for image_path in self.known_faces_dir.iterdir():
            if image_path.suffix.lower() in image_extensions:
                # Cargar imagen
                image = face_recognition.load_image_file(str(image_path))

                # Obtener encoding del rostro
                encodings = face_recognition.face_encodings(image)

                if encodings:
                    # Usar el primer rostro encontrado
                    face_encoding = encodings[0]

                    # Usar el nombre del archivo (sin extensión) como nombre de la persona
                    name = image_path.stem

                    self.known_face_encodings.append(face_encoding)
                    self.known_face_names.append(name)

                    print(f"✓ Cargado: {name}")
                else:
                    print(f"✗ No se encontró rostro en: {image_path.name}")

        print(
            f"Total de rostros conocidos cargados: {len(self.known_face_names)}")

    def detect_faces_opencv(self, frame):
        """Detecta rostros usando OpenCV (más rápido para detección simple)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return faces

    def recognize_faces(self, frame):
        """Reconoce rostros usando face_recognition (más preciso)"""
        # Convertir BGR a RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Encontrar todas las ubicaciones y encodings de rostros en el frame
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(
            rgb_frame, face_locations)

        face_names = []

        for face_encoding in face_encodings:
            # Ver si el rostro coincide con alguno conocido
            matches = face_recognition.compare_faces(
                self.known_face_encodings, face_encoding)
            name = "Desconocido"

            # Usar la distancia más pequeña para el rostro conocido
            face_distances = face_recognition.face_distance(
                self.known_face_encodings, face_encoding)

            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]

            face_names.append(name)

        return face_locations, face_names

    def run_detection_mode(self):
        """Modo de detección simple con OpenCV"""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: No se pudo acceder a la cámara")
            return

        print("Iniciando detección de rostros...")
        print("Presiona 'q' para salir, 's' para capturar rostro")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Detectar rostros
            faces = self.detect_faces_opencv(frame)

            # Dibujar rectángulos alrededor de los rostros
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, "Rostro detectado", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # Mostrar información en pantalla
            cv2.putText(frame, f"Rostros detectados: {len(faces)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Presiona 'q' para salir, 's' para capturar", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imshow('Detección de Rostros', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s') and len(faces) > 0:
                # Capturar rostro para entrenamiento
                self.capture_face(frame, faces[0])

        cap.release()
        cv2.destroyAllWindows()

    def run_recognition_mode(self):
        """Modo de reconocimiento con face_recognition"""
        if not self.known_face_names:
            print("No hay rostros conocidos cargados.")
            print("Agrega imágenes a la carpeta 'known_faces' primero.")
            return

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: No se pudo acceder a la cámara")
            return

        print("Iniciando reconocimiento facial...")
        print("Presiona 'q' para salir")

        # Procesar cada frame
        process_this_frame = True

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Procesar solo cada segundo frame para mejorar rendimiento
            if process_this_frame:
                face_locations, face_names = self.recognize_faces(frame)

            process_this_frame = not process_this_frame

            # Dibujar resultados
            for (top, right, bottom, left), name in zip(face_locations, face_names):
                # Dibujar rectángulo alrededor del rostro
                color = (0, 255, 0) if name != "Desconocido" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

                # Dibujar etiqueta con el nombre
                cv2.rectangle(frame, (left, bottom - 35),
                              (right, bottom), color, cv2.FILLED)
                font = cv2.FONT_HERSHEY_DUPLEX
                cv2.putText(frame, name, (left + 6, bottom - 6),
                            font, 0.6, (255, 255, 255), 1)

            # Mostrar información
            cv2.putText(frame, f"Rostros conocidos: {len(self.known_face_names)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Presiona 'q' para salir", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imshow('Reconocimiento Facial', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def capture_face(self, frame, face_coords):
        """Captura un rostro para añadir a los rostros conocidos"""
        x, y, w, h = face_coords
        face_img = frame[y:y+h, x:x+w]

        # Pedir nombre para el rostro
        print("\n" + "="*50)
        name = input("Introduce el nombre para este rostro: ").strip()

        if name:
            filename = f"{name.replace(' ', '_')}.jpg"
            filepath = self.known_faces_dir / filename

            cv2.imwrite(str(filepath), face_img)
            print(f"Rostro guardado como: {filename}")

            # Recargar rostros conocidos
            self.known_face_encodings.clear()
            self.known_face_names.clear()
            self.load_known_faces()
        else:
            print("Nombre no válido, rostro no guardado.")

    def show_menu(self):
        """Muestra el menú principal"""
        print("\n" + "="*60)
        print("    PROGRAMA DE RECONOCIMIENTO FACIAL")
        print("="*60)
        print("1. Detección de rostros (OpenCV)")
        print("2. Reconocimiento facial (face_recognition)")
        print("3. Ver rostros conocidos")
        print("4. Salir")
        print("="*60)

        choice = input("Selecciona una opción (1-4): ").strip()
        return choice


def main():
    """Función principal"""
    recognizer = FaceRecognizer()

    while True:
        choice = recognizer.show_menu()

        if choice == '1':
            recognizer.run_detection_mode()
        elif choice == '2':
            recognizer.run_recognition_mode()
        elif choice == '3':
            print(f"\nRostros conocidos ({len(recognizer.known_face_names)}):")
            for i, name in enumerate(recognizer.known_face_names, 1):
                print(f"{i}. {name}")
            if not recognizer.known_face_names:
                print("No hay rostros conocidos.")
                print(
                    "Tip: Agrega imágenes a la carpeta 'known_faces' o usa el modo de detección para capturar rostros.")
        elif choice == '4':
            print("¡Hasta luego!")
            break
        else:
            print("Opción no válida. Por favor, selecciona 1-4.")


if __name__ == "__main__":
    main()
