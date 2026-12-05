from pathlib import Path
from ultralytics import YOLO

DATA_YAML = Path(r"C:\Users\Dua\Downloads\ppe_monitoring\datasets\ppe-5class-clean.v1i.yolov8\data.yaml")
PROJECT_DIR = Path(r"C:\Users\Dua\Downloads\ppe_monitoring\runs")

model = YOLO("yolov8n.pt")
results = model.train(
    data=str(DATA_YAML),
    epochs=50,
    imgsz=640,
    batch=8,
    project=str(PROJECT_DIR),
    name="ppe_5class_v1",
)
print("Best weights saved to:", Path(results.save_dir) / "weights" / "best.pt")