from multiprocessing import freeze_support
from ultralytics import YOLO

if __name__ == "__main__":
    freeze_support()

    model = YOLO("yolov8n.pt")

    model.train(
        data=r"E:\EMC\balanced_dataset\data.yaml",
        epochs=30,       # بدل 40
        imgsz=416,       # أسرع بكثير من 640
        batch=16,        # جربي 16، إذا كرش رجعي 8
        workers=0,
        cache=True,
        patience=5,
        amp=True,        # تسريع GPU
        device=0,
        name="damage_fast"
    )