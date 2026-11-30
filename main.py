import cv2
import csv
import os
import time
from datetime import datetime
from ultralytics import YOLO
from deepface import DeepFace

DATABASE_PATH = "database"
LOG_PATH = "logs/events.csv"
MODEL_NAME = "ArcFace"          
DETECTOR_BACKEND = "opencv"     
THRESHOLD = 0.68                
YOLO_CONF = 0.4                 

os.makedirs("logs", exist_ok=True)
if not os.path.exists(LOG_PATH):
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "name", "status"])

def log_event(name, status):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name, status])

def recognize_face(face_img):
    """Возвращает (имя, статус). Если не распознан — ('—', 'unknown')."""
    try:
        results = DeepFace.find(
            img_path=face_img,
            db_path=DATABASE_PATH,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
            silent=True,
        )
        if results and len(results[0]) > 0:
            best = results[0].iloc[0]
            distance = best["distance"]
            identity_path = best["identity"]
            if distance <= THRESHOLD:
                name = os.path.basename(os.path.dirname(identity_path))
                return name, "known"
        return "—", "unknown"
    except Exception:
        return "—", "unknown"

def main():
    yolo = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Не удалось открыть камеру")
        return

    print("Система запущена. Нажми 'q' для выхода.")

    last_log_time = {}  
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo(frame, classes=[0], conf=YOLO_CONF, verbose=False)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_crop = frame[y1:y2, x1:x2]

            if person_crop.size == 0:
                continue

            name, status = recognize_face(person_crop)

            color = (0, 255, 0) if status == "known" else (0, 0, 255)
            label = f"{name} ({status})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            key = f"{name}_{status}"
            now = time.time()
            if now - last_log_time.get(key, 0) > 5:
                log_event(name, status)
                last_log_time[key] = now

        cv2.imshow("Svoy-Chuzhoy", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()























