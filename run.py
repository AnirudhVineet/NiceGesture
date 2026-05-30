from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n-cls.pt")

    model.train(
        data="Gestures",
        epochs=20,
        imgsz=224, 
        workers=0,  
        device="cuda"
    )
