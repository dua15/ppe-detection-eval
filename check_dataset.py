from pathlib import Path
import yaml

root = Path(r"C:\Users\Dua\Downloads")
folders = [
    "PPE Detection.v1i.yolov8",
    "construction-ppe",
    "aic304-ppe-local.v1i.yolov8",
    "archive (2)",
]

for name in folders:
    p = root / name
    print("=" * 60)
    print("Dataset:", name, "| Exists:", p.exists())
    if not p.exists():
        continue

    for yf in p.rglob("data.yaml"):
        data = yaml.safe_load(yf.read_text(encoding="utf-8"))
        print(f"data.yaml ({yf.relative_to(p)}): names={data.get('names')}")

    imgs = [
        f for f in p.rglob("*")
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]
    label_txts = [
        f for f in p.rglob("*.txt")
        if "labels" in {part.lower() for part in f.parts}
        and not f.name.upper().startswith("README")
    ]
    xmls = list(p.rglob("*.xml"))
    jsons = list(p.rglob("*.json"))
    print(f"Images: {len(imgs)} | Label .txt: {len(label_txts)} | .xml: {len(xmls)} | .json: {len(jsons)}")

    class_counts = {}
    bad_lines = 0
    for txt in label_txts:
        for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                cid = int(float(parts[0]))
                class_counts[cid] = class_counts.get(cid, 0) + 1
            except ValueError:
                bad_lines += 1

    print("YOLO class ID counts:", dict(sorted(class_counts.items())), "| Non-numeric lines:", bad_lines)
    for jf in jsons[:5]:
        print("JSON file:", jf.relative_to(p), "| Size (bytes):", jf.stat().st_size)