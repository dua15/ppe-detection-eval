from pathlib import Path
from ultralytics import YOLO

IMG_DIR = Path(r"C:\Users\Dua\Downloads\ppe_monitoring\dataset_100\images\raw")
LBL_DIR = Path(r"C:\Users\Dua\Downloads\ppe_monitoring\dataset_100\labels\raw")
LBL_DIR.mkdir(parents=True, exist_ok=True)

pose_model = YOLO("yolov8n-pose.pt")

images = sorted(IMG_DIR.glob("*.jpg"))
for img_path in images:
    lines = []
    pose_res = pose_model.predict(str(img_path), conf=0.35, verbose=False)[0]
    for box in pose_res.boxes:
        x, y, w, h = box.xywhn[0].tolist()
        lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

    (LBL_DIR / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

(LBL_DIR / "classes.txt").write_text("person\nhelmet\nno_helmet\nvest\nno_vest\n", encoding="utf-8")
print(f"Auto-labeled {len(images)} images with 'person' boxes into {LBL_DIR}")