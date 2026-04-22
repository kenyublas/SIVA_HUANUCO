import cv2
from ultralytics import YOLO

# 1. Cargamos tu modelo
model = YOLO('best.pt')

# 2. Ejecutamos la predicción en la foto de la Bajaj
# Bajamos el conf a 0.15 solo para ver TODO lo que el modelo sospecha
results = model.predict(
    source='bajaj_prueba.png', 
    conf=0.15, 
    device=0, 
    imgsz=640, 
    save=True
)

# 3. Mostramos el resultado en pantalla
res_plotted = results[0].plot()
cv2.imshow("Prueba de Concepto - SIVA", res_plotted)
cv2.waitKey(0)
cv2.destroyAllWindows()