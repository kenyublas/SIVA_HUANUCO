import cv2
import os
from ultralytics import YOLO

# 1. Cargar el modelo
model = YOLO('best.pt')

# --- CORRECCIÓN DE NOMBRES ---
# Forzamos que la clase 0 se llame 'bajaj'
model.names[0] = 'bajaj' 
print(f"Clases corregidas: {model.names}")

# 2. Configurar carpetas
input_folder = 'imagenes_test' 
output_folder = 'resultados_siva'
os.makedirs(output_folder, exist_ok=True)

# 3. Procesar cada imagen
print("--- Iniciando Test por Lote (Batch Test) ---")

# Sacamos la lista de archivos de la carpeta
imagenes = [f for f in os.listdir(input_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]

if not imagenes:
    print(f"⚠️ ¡Ojo! No hay fotos en la carpeta '{input_folder}'")

for nombre_img in imagenes:
    path_img = os.path.join(input_folder, nombre_img)
    
    # Inferencia con la RTX 3060 (device=0)
    results = model.predict(source=path_img, conf=0.5, device=0, imgsz=1280)
    
    # Dibujar resultados con los nuevos nombres
    res_plotted = results[0].plot()
    
    # Guardar en la carpeta de resultados
    path_salida = os.path.join(output_folder, f'detectado_{nombre_img}')
    cv2.imwrite(path_salida, res_plotted)
    
    print(f"✅ Procesada: {nombre_img}")

print(f"\n--- ¡Listo! Revisa la carpeta '{output_folder}' ---")