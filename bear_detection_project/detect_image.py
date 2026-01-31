from ultralytics import YOLO
import cv2
import os

# Загружаем предобученную модель YOLOv8
model = YOLO("yolov8n.pt")

# Пути к файлам
input_image = "images/bear.jpg"
output_dir = "output"

# Создаём папку output, если её нет
os.makedirs(output_dir, exist_ok=True)

# Запуск детекции
results = model(input_image)

# Сохраняем результат
annotated_frame = results[0].plot()
output_path = os.path.join(output_dir, "result.jpg")
cv2.imwrite(output_path, annotated_frame)

print(" Детекция завершена!")
print(f"Результат сохранён в: {output_path}")
