#!/usr/bin/env python3
"""
Script de inicio del Sistema de Reconocimiento Facial
"""

import subprocess
import sys
import os


def run_program(script_name):
    """Ejecuta un programa Python"""
    python_path = "/Users/marcosotomaceda/Desktop/face-recognition/.venv/bin/python"

    try:
        subprocess.run([python_path, script_name], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error ejecutando {script_name}: {e}")
    except KeyboardInterrupt:
        print("\nPrograma interrumpido por el usuario")


def main():
    print("="*60)
    print("    SISTEMA DE RECONOCIMIENTO FACIAL")
    print("="*60)
    print("1. Probar sistema (test_system.py)")
    print("2. Reconocimiento facial simple (main_simple.py) - RECOMENDADO")
    print("3. Reconocimiento facial avanzado (main.py)")
    print("4. Ver instrucciones")
    print("5. Salir")
    print("="*60)

    choice = input("Selecciona una opción (1-5): ").strip()

    if choice == '1':
        print("\nEjecutando pruebas del sistema...")
        run_program("test_system.py")
    elif choice == '2':
        print("\nIniciando reconocimiento facial simple...")
        run_program("main_simple.py")
    elif choice == '3':
        print("\nIniciando reconocimiento facial avanzado...")
        run_program("main.py")
    elif choice == '4':
        print("\nINSTRUCCIONES:")
        print("="*50)
        print("1. Primero ejecuta las PRUEBAS para verificar que todo funciona")
        print("2. Usa la versión SIMPLE para máxima compatibilidad")
        print("3. En la versión simple:")
        print("   - Opción 1: Solo detecta rostros")
        print("   - Opción 2: Reconoce rostros (necesita entrenar primero)")
        print("   - Opción 3: Entrena nuevas personas (¡importante!)")
        print("4. Para entrenar: selecciona opción 3, introduce nombre, mira a la cámara")
        print("5. El sistema capturará automáticamente 30 muestras")
        print("6. Después ya puedes usar el reconocimiento (opción 2)")
        print("="*50)
        input("Presiona Enter para continuar...")
        main()  # Volver al menú
    elif choice == '5':
        print("\n👋 ¡Hasta luego!")
        sys.exit(0)
    else:
        print("\nOpción no válida. Intenta de nuevo.")
        main()


if __name__ == "__main__":
    # Verificar que estamos en el directorio correcto
    if not os.path.exists("main_simple.py"):
        print("Error: Ejecuta este script desde el directorio del proyecto")
        sys.exit(1)

    main()
