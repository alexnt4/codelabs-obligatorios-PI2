import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel
from ultralytics import YOLO
import time

# --- Fix para PyTorch 2.6 ---
# PyTorch 2.6 ahora carga checkpoints con "weights_only=True" por defecto.
# Usamos safe_globals para permitir que YOLO cargue sus clases internas.
safe_classes = [
    DetectionModel,
    nn.Sequential,
    nn.Module,
]

with torch.serialization.safe_globals(safe_classes):
    model = YOLO("yolov8n.pt")


# --- Detección en una imagen ---
image_path = "perros.webp"  # cámbialo por tu imagen

t2 = time.time()
results = model(image_path)
t3 = time.time()

print(f"Tiempo de inferencia: {t3 - t2:.4f}s\n")

# Mostrar resultados
for r in results:
    print("Clases:", r.names)
    print("Cajas detectadas:")
    print(r.boxes)

# Guardar imagen con anotaciones
results[0].save(filename="resultado_yolo.jpg")
print("\nImagen guardada como resultado_yolo.jpg")
