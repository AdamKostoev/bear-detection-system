from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import cv2
import json
from datetime import datetime
from openpyxl import Workbook
from flask import send_file
import os


app = Flask(__name__)

# Папки
UPLOAD_FOLDER = "images"
OUTPUT_FOLDER = "static/results"
HISTORY_FILE = "history.json"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Загрузка модели
model = YOLO("yolov8n.pt")

# Инициализация истории
if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump([], f)

@app.route("/", methods=["GET", "POST"])
def index():
    result_image = None
    detections_count = 0

    if request.method == "POST":
        file = request.files["image"]
        if file:
            input_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(input_path)

            results = model(input_path)

            bear_class_id = 21  # класс bear в COCO
            detections_count = 0

            for cls in results[0].boxes.cls:
                if int(cls) == bear_class_id:
                    detections_count += 1


            annotated = results[0].plot()
            output_path = os.path.join(OUTPUT_FOLDER, file.filename)
            cv2.imwrite(output_path, annotated)

            result_image = f"results/{file.filename}"


            # Сохраняем историю
            try:
                with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                    history = json.load(f)
            except json.JSONDecodeError:
                history = []

            history.append({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "file": file.filename,
                "detections": detections_count
            })

            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
            total_requests = len(history)
            total_bears = sum(item["detections"] for item in history)

    return render_template(
        "index.html",
        result_image=result_image,
        detections=detections_count,
        total_requests=total_requests,
        total_bears=total_bears
)

@app.route("/download_report")
def download_report():
    HISTORY_FILE = "history.json"

    if not os.path.exists(HISTORY_FILE):
        return "История пуста", 404

    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        history = json.load(f)

    wb = Workbook()
    ws = wb.active
    ws.title = "Bear Detection Report"

    # Заголовки
    ws.append(["Дата и время", "Имя файла", "Количество медведей"])

    # Данные
    for item in history:
        ws.append([
            item.get("time", ""),
            item.get("file", ""),
            item.get("detections", 0)
        ])

    report_path = "bear_detection_report.xlsx"
    wb.save(report_path)

    return send_file(report_path, as_attachment=True)




if __name__ == "__main__":
    app.run(debug=True)
