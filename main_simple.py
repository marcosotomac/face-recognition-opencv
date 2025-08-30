#!/usr/bin/env python3
"""
Programa de Reconocimiento Facial simplificado con OpenCV
Version alternativa que usa solo OpenCV para máxima compatibilidad
"""

import cv2
import numpy as np
import os
from pathlib import Path
import pickle


class SimpleFaceRecognizer:
    def __init__(self):
        # Cargar el clasificador de rostros de OpenCV
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # Inicializar el reconocedor LBPH (Local Binary Patterns Histograms)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()

        # Crear carpetas necesarias
        self.known_faces_dir = Path("known_faces")
        self.known_faces_dir.mkdir(exist_ok=True)

        self.training_data_dir = Path("training_data")
        self.training_data_dir.mkdir(exist_ok=True)

        # Variables para almacenar datos de entrenamiento
        self.faces = []
        self.labels = []
        self.label_names = {}
        self.next_label = 0

        # Cargar modelo existente si existe
        self.model_path = "face_model.yml"
        self.labels_path = "labels.pkl"

        self.load_model()

    def save_model(self):
        """Guarda el modelo entrenado y las etiquetas"""
        if self.faces:
            self.recognizer.train(self.faces, np.array(self.labels))
            self.recognizer.save(self.model_path)

            with open(self.labels_path, 'wb') as f:
                pickle.dump(self.label_names, f)

            print(f"✓ Modelo guardado con {len(self.faces)} rostros")

    def load_model(self):
        """Carga el modelo y etiquetas si existen"""
        if os.path.exists(self.model_path) and os.path.exists(self.labels_path):
            try:
                self.recognizer.read(self.model_path)

                with open(self.labels_path, 'rb') as f:
                    self.label_names = pickle.load(f)

                if self.label_names:
                    self.next_label = max(self.label_names.keys()) + 1

                print(
                    f"✓ Modelo cargado con {len(self.label_names)} personas conocidas")
                return True
            except Exception as e:
                print(f"Error cargando modelo: {e}")
        return False

    def detect_faces(self, frame):
        """Detecta rostros en el frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )
        return faces, gray

    def preprocess_face(self, face_img, size=(100, 100)):
        """Preprocesa la imagen del rostro para entrenamiento"""
        # Redimensionar
        face_resized = cv2.resize(face_img, size)

        # Normalizar histograma para mejorar contraste
        face_normalized = cv2.equalizeHist(face_resized)

        return face_normalized

    def add_person(self, name, face_samples):
        """Añade una nueva persona al modelo"""
        if name in [self.label_names.get(k) for k in self.label_names]:
            print(f"La persona '{name}' ya existe")
            return False

        label = self.next_label
        self.label_names[label] = name
        self.next_label += 1

        for face_img in face_samples:
            processed_face = self.preprocess_face(face_img)
            self.faces.append(processed_face)
            self.labels.append(label)

        print(f"✓ Añadida persona: {name} con {len(face_samples)} muestras")
        return True

    def recognize_face(self, face_img):
        """Reconoce un rostro"""
        if not os.path.exists(self.model_path):
            return "Sin entrenar", 0

        processed_face = self.preprocess_face(face_img)

        try:
            label, confidence = self.recognizer.predict(processed_face)

            # Umbral de confianza (más bajo = más confiado)
            if confidence < 50:  # Ajustar según necesidades
                name = self.label_names.get(label, "Desconocido")
                return name, confidence
            else:
                return "Desconocido", confidence
        except:
            return "Error", 0

    def collect_face_samples(self, name, num_samples=30):
        """Recolecta muestras de rostros para una persona"""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: No se pudo acceder a la cámara")
            return []

        print(f"\nRecolectando muestras para: {name}")
        print(f"Se capturarán {num_samples} muestras automáticamente")
        print("Mueve ligeramente la cabeza para obtener diferentes ángulos")
        print("Presiona 'q' para cancelar")

        samples = []
        count = 0

        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            faces, gray = self.detect_faces(frame)

            for (x, y, w, h) in faces:
                # Dibujar rectángulo
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                # Extraer rostro
                face_img = gray[y:y+h, x:x+w]

                # Capturar muestra cada 10 frames para dar tiempo al movimiento
                if len(samples) % 3 == 0:
                    samples.append(face_img.copy())
                    count += 1

                # Mostrar progreso
                cv2.putText(frame, f"Muestra: {count}/{num_samples}", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Mostrar progreso general
            cv2.putText(frame, f"Recolectando muestras: {count}/{num_samples}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Presiona 'q' para cancelar", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            cv2.imshow('Recolectando Muestras', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        print(f"✓ Recolectadas {len(samples)} muestras para {name}")
        return samples

    def train_new_person(self):
        """Entrena una nueva persona"""
        name = input("Introduce el nombre de la nueva persona: ").strip()

        if not name:
            print("Nombre no válido")
            return

        # Recolectar muestras
        samples = self.collect_face_samples(name)

        if len(samples) >= 10:  # Mínimo 10 muestras
            # Añadir persona
            if self.add_person(name, samples):
                # Guardar modelo
                self.save_model()
                print(f"✓ {name} ha sido añadido al sistema")
            else:
                print(f"Error añadiendo {name}")
        else:
            print(
                f"Insuficientes muestras recolectadas ({len(samples)}). Mínimo: 10")

    def run_detection_mode(self):
        """Modo de detección simple"""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: No se pudo acceder a la cámara")
            return

        print("Iniciando detección de rostros...")
        print("Presiona 'q' para salir")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces, gray = self.detect_faces(frame)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, "Rostro detectado", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            cv2.putText(frame, f"Rostros detectados: {len(faces)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Presiona 'q' para salir", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imshow('Detección de Rostros', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def run_recognition_mode(self):
        """Modo de reconocimiento"""
        if not os.path.exists(self.model_path):
            print("No hay modelo entrenado.")
            print("Primero entrena algunas personas usando la opción 3.")
            return

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: No se pudo acceder a la cámara")
            return

        print("Iniciando reconocimiento facial...")
        print("Presiona 'q' para salir")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces, gray = self.detect_faces(frame)

            for (x, y, w, h) in faces:
                # Extraer rostro
                face_img = gray[y:y+h, x:x+w]

                # Reconocer
                name, confidence = self.recognize_face(face_img)

                # Seleccionar color según reconocimiento
                if name != "Desconocido" and name != "Sin entrenar":
                    color = (0, 255, 0)  # Verde para conocido
                    text = f"{name} ({confidence:.1f})"
                else:
                    color = (0, 0, 255)  # Rojo para desconocido
                    text = name

                # Dibujar rectángulo y texto
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, text, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Información en pantalla
            cv2.putText(frame, f"Personas conocidas: {len(self.label_names)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Presiona 'q' para salir", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imshow('Reconocimiento Facial', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def show_known_people(self):
        """Muestra las personas conocidas"""
        if not self.label_names:
            print("No hay personas conocidas registradas.")
        else:
            print(f"\nPersonas conocidas ({len(self.label_names)}):")
            for label, name in self.label_names.items():
                print(f"  {label}: {name}")

    def show_menu(self):
        """Muestra el menú principal"""
        print("\n" + "="*60)
        print("    RECONOCIMIENTO FACIAL - OpenCV")
        print("="*60)
        print("1. Detección de rostros")
        print("2. Reconocimiento facial")
        print("3. Entrenar nueva persona")
        print("4. Ver personas conocidas")
        print("5. Salir")
        print("="*60)

        choice = input("Selecciona una opción (1-5): ").strip()
        return choice


def main():
    """Función principal"""
    recognizer = SimpleFaceRecognizer()

    while True:
        choice = recognizer.show_menu()

        if choice == '1':
            recognizer.run_detection_mode()
        elif choice == '2':
            recognizer.run_recognition_mode()
        elif choice == '3':
            recognizer.train_new_person()
        elif choice == '4':
            recognizer.show_known_people()
        elif choice == '5':
            print("¡Hasta luego!")
            break
        else:
            print("Opción no válida. Por favor, selecciona 1-5.")


if __name__ == "__main__":
    main()
