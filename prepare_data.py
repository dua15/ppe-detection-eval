from collections import Counter
import json
from pathlib import Path
import random
import shutil
import yaml

random.seed(42)

# Adjust these paths if your zip files are inside ppe_monitoring\datasets\
BASE_DIR = Path(__file__).resolve().parent
HHW_ZIP = Path(r"C:\Users\Dua\Downloads\hard hat workers.zip")
RF_ZIP = Path(r"C:\Users\Dua\Downloads\construction-ppe.zip")
OUT_DIR = BASE_DIR / "ppe_data"
TMP_DIR = BASE_DIR / "_tmp_extract"

CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
ALIAS_TO_ID = {
    "person": 0,
    "worker": 0,
    "workers": 0,
    "helmet": 1,
    "hard-hat": 1,
    "hardhat": 1,
    "hard_hat": 1,
    "no_helmet": 2,
    "no-helmet": 2,
    "head": 2,
    "vest": 3,
    "safety vest": 3,
    "safety_vest": 3,
    "no_vest": 4,
    "no-vest": 4,
}

assert HHW_ZIP.exists(), f"Missing {HHW_ZIP}"
assert RF_ZIP.exists(), f"Missing {RF_ZIP}"

shutil.rmtree(TMP_DIR, ignore_errors=True)
shutil.rmtree(OUT_DIR, ignore_errors=True)
(TMP_DIR / "hhw").mkdir(parents=True, exist_ok=True)
(TMP_DIR / "rf").mkdir(parents=True, exist_ok=True)

shutil.unpack_archive(str(HHW_ZIP), str(TMP_DIR / "hhw"))
shutil.unpack_archive(str(RF_ZIP), str(TMP_DIR / "rf"))

for split in ["train", "val", "test"]:
  (OUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
  (OUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

# 1. Roboflow dataset
rf_yaml = next((TMP_DIR / "rf").rglob("data.yaml"))
rf_cfg = yaml.safe_load(rf_yaml.read_text(encoding="utf-8"))
rf_names = rf_cfg.get("names", [])
rf_id_to_name = (
    {i: n for i, n in enumerate(rf_names)}
    if isinstance(rf_names, list)
    else {int(k): v for k, v in rf_names.items()}
)
rf_remap = {
    oid: ALIAS_TO_ID[n.strip().lower().replace("-", "_").replace(" ", "_")]
    for oid, n in rf_id_to_name.items()
    if n.strip().lower().replace("-", "_").replace(" ", "_") in ALIAS_TO_ID
}

rf_imgs = sorted({
    p
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp")
    for p in rf_yaml.parent.rglob(ext)
})
random.shuffle(rf_imgs)
n_rf = len(rf_imgs)
n_test = max(1, int(0.15 * n_rf)) if n_rf >= 3 else 0
n_val = max(1, int(0.15 * n_rf)) if n_rf - n_test >= 2 else 0

for idx, img_p in enumerate(rf_imgs):
  split = (
      "test"
      if idx < n_test
      else ("val" if idx < n_test + n_val else "train")
  )
  stem = f"rf_{img_p.stem}"
  shutil.copy2(img_p, OUT_DIR / split / "images" / f"{stem}{img_p.suffix}")
  lbl_matches = [
      p for p in rf_yaml.parent.rglob(f"{img_p.stem}.txt") if "labels" in p.parts
  ]
  lines = []
  if lbl_matches:
    for ln in lbl_matches[0].read_text(encoding="utf-8").splitlines():
      pts = ln.strip().split()
      if len(pts) >= 5 and int(float(pts[0])) in rf_remap:
        lines.append(f"{rf_remap[int(float(pts[0]))]} {' '.join(pts[1:5])}")
  (OUT_DIR / split / "labels" / f"{stem}.txt").write_text(
      "\n".join(lines), encoding="utf-8"
  )

# 2. Kaggle Hard Hat dataset (YOLO or COCO)
hhw_yamls = list((TMP_DIR / "hhw").rglob("data.yaml"))
hhw_cocos = list((TMP_DIR / "hhw").rglob("_annotations.coco.json"))

if hhw_yamls:
  hy = hhw_yamls[0]
  hcfg = yaml.safe_load(hy.read_text(encoding="utf-8"))
  hnames = hcfg.get("names", [])
  hid_to_name = (
      {i: n for i, n in enumerate(hnames)}
      if isinstance(hnames, list)
      else {int(k): v for k, v in hnames.items()}
  )
  hremap = {
      oid: ALIAS_TO_ID[n.strip().lower().replace("-", "_").replace(" ", "_")]
      for oid, n in hid_to_name.items()
      if n.strip().lower().replace("-", "_").replace(" ", "_") in ALIAS_TO_ID
  }
  h_imgs = sorted({
      p
      for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp")
      for p in hy.parent.rglob(ext)
  })
  random.shuffle(h_imgs)
  cut_test = int(0.15 * len(h_imgs))
  cut_val = cut_test + int(0.15 * len(h_imgs))
  for i, img_p in enumerate(h_imgs):
    split = "test" if i < cut_test else ("val" if i < cut_val else "train")
    stem = f"hhw_{img_p.stem}"
    shutil.copy2(img_p, OUT_DIR / split / "images" / f"{stem}{img_p.suffix}")
    lbls = [
        p for p in hy.parent.rglob(f"{img_p.stem}.txt") if "labels" in p.parts
    ]
    lines = []
    if lbls:
      for ln in lbls[0].read_text(encoding="utf-8").splitlines():
        pts = ln.strip().split()
        if len(pts) >= 5 and int(float(pts[0])) in hremap:
          lines.append(f"{hremap[int(float(pts[0]))]} {' '.join(pts[1:5])}")
    (OUT_DIR / split / "labels" / f"{stem}.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

elif hhw_cocos:
  c_root = hhw_cocos[0].parent.parent
  for src_sp, dst_sp in [("train", "train"), ("test", "test")]:
    ann_p = c_root / src_sp / "_annotations.coco.json"
    if not ann_p.exists():
      continue
    d = json.loads(ann_p.read_text(encoding="utf-8"))
    cmap = {
        c["id"]: ALIAS_TO_ID[c["name"].strip().lower()]
        for c in d["categories"]
        if c["name"].strip().lower() in ALIAS_TO_ID
    }
    imgs = {im["id"]: im for im in d["images"]}
    by_im = {k: [] for k in imgs}
    for a in d["annotations"]:
      if a["image_id"] in by_im and a["category_id"] in cmap:
        by_im[a["image_id"]].append(a)
    for im_id, im in imgs.items():
      matches = list((c_root / src_sp).rglob(Path(im["file_name"]).name))
      if not matches:
        continue
      src_i = matches[0]
      stem = f"hhw_{src_sp}_{src_i.stem}"
      shutil.copy2(src_i, OUT_DIR / dst_sp / "images" / f"{stem}{src_i.suffix}")
      w, h = im["width"], im["height"]
      lines = []
      for a in by_im[im_id]:
        cid = cmap[a["category_id"]]
        bx, by, bw, bh = a["bbox"]
        cx, cy = (bx + bw / 2) / w, (by + bh / 2) / h
        nw, nh = bw / w, bh / h
        if nw > 0 and nh > 0:
          lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
      (OUT_DIR / dst_sp / "labels" / f"{stem}.txt").write_text(
          "\n".join(lines), encoding="utf-8"
      )

  htr = sorted((OUT_DIR / "train" / "images").glob("hhw_train_*"))
  random.shuffle(htr)
  for img_p in htr[: max(1, int(0.15 * len(htr)))]:
    shutil.move(str(img_p), str(OUT_DIR / "val" / "images" / img_p.name))
    lp = OUT_DIR / "train" / "labels" / f"{img_p.stem}.txt"
    if lp.exists():
      shutil.move(str(lp), str(OUT_DIR / "val" / "labels" / lp.name))

# 3. Oversample no_vest (class 4) in train up to ~1,500 boxes
tr_imgs = OUT_DIR / "train" / "images"
tr_lbls = OUT_DIR / "train" / "labels"
nv_files = []
curr_nv = 0
for lf in sorted(tr_lbls.glob("*.txt")):
  cids = [
      int(float(ln.split()[0]))
      for ln in lf.read_text(encoding="utf-8").splitlines()
      if len(ln.strip().split()) >= 5
  ]
  nv_cnt = cids.count(4)
  curr_nv += nv_cnt
  if nv_cnt > 0:
    img_m = list(tr_imgs.glob(f"{lf.stem}.*"))
    if img_m:
      nv_files.append((lf, img_m[0], nv_cnt))

copy_idx = 0
ptr = 0
while nv_files and curr_nv < 1500:
  lf, img_p, nv_cnt = nv_files[ptr % len(nv_files)]
  copy_idx += 1
  new_stem = f"{lf.stem}_bal{copy_idx}"
  shutil.copy2(img_p, tr_imgs / f"{new_stem}{img_p.suffix}")
  shutil.copy2(lf, tr_lbls / f"{new_stem}.txt")
  curr_nv += nv_cnt
  ptr += 1

(OUT_DIR / "data.yaml").write_text(
    yaml.safe_dump(
        {
            "path": str(OUT_DIR),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "names": {i: n for i, n in enumerate(CLASSES)},
        },
        sort_keys=False,
    ),
    encoding="utf-8",
)

shutil.rmtree(TMP_DIR, ignore_errors=True)
print(f"Done! Dataset saved to {OUT_DIR} (added {copy_idx} balanced copies).")