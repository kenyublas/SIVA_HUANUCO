import cv2
from ultralytics import YOLO
import torch

# 1. Configuración de Hardware (RTX 3060 12GB)
device = 0 if torch.cuda.is_available() else 'cpu'
print(f"--- SIVA: DETECCIÓN DE TRÁNSITO --- GPU: {torch.cuda.is_available()}")

# 2. Carga y corrección del modelo
model = YOLO('best.pt')
model.names[0] = 'bajaj'  # Corregimos el error de "strong" a "bajaj"

def procesar_video_final():
    video_path = 'video_huanuco.mp4'
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error: No se encontró el video original.")
        return

    # Ajustes de salida (Full HD para redes sociales/presentación)
    w, h, fps = (int(cap.get(x)) for x in (3, 4, 5))
    out = cv2.VideoWriter('SIVA_Huanuco_Final.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    print("--- Procesando video... Presiona 'q' para finalizar ---")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # INFERENCIA PRO:
        # conf=0.5: Para evitar cuadros fantasmas en la pista mojada
        # imgsz=1280: Para que la IA "vea" mejor las bajajs lejanas
        results = model(frame, conf=0.5, device=device, imgsz=1280, verbose=False)

        # Dibujar resultados (Usamos line_width=2 para que se vea elegante)
        annotated_frame = results[0].plot(line_width=2, font_size=1)

        # Mostrar y Guardar
        cv2.imshow("SIVA Huánuco - Monitor V1.0", annotated_frame)
        out.write(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("--- ¡ÉXITO! Video guardado como: SIVA_Huanuco_Final.mp4 ---")

if __name__ == "__main__":
    procesar_video_final()