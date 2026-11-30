from ultralytics import YOLO

model = YOLO("yolo11n.yaml")

results = model.train(
    data="dataset.yaml",  
    epochs=50,            
    imgsz=640,            
    pretrained=False      
)

print("Обучение завершено!")





