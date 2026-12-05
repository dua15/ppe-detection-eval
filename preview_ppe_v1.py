from pathlib import Path
from PIL import Image, ImageDraw

ppe = Path(r'C:\Users\Dua\Downloads\PPE Detection.v1i.yolov8')
out = Path(r'C:\Users\Dua\Downloads\ppe_v1_preview')
out.mkdir(parents=True, exist_ok=True)

imgs = {f.stem: f for f in ppe.rglob('*') if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}}
lbls = [f for f in ppe.rglob('*.txt') if 'labels' in {p.lower() for p in f.parts} and not f.name.upper().startswith('README')]
print('Images found:', len(imgs), '| Label files found:', len(lbls))

cols = {0: 'red', 1: 'lime', 2: 'cyan', 3: 'yellow'}
saved = 0
for lf in sorted(lbls):
    lines = [ln.strip() for ln in lf.read_text(encoding='utf-8', errors='ignore').splitlines() if ln.strip()]
    if not lines or lf.stem not in imgs:
        continue
    im = Image.open(imgs[lf.stem]).convert('RGB')
    w, h = im.size
    dr = ImageDraw.Draw(im)
    for ln in lines:
        p = ln.split()
        cid = int(float(p[0]))
        cx, cy, bw, bh = map(float, p[1:5])
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        c = cols.get(cid, 'white')
        dr.rectangle([x1, y1, x2, y2], outline=c, width=3)
        dr.text((x1 + 4, max(0, y1 - 14)), f'ID {cid}', fill=c)
    im.save(out / f'{saved}_{imgs[lf.stem].name}')
    saved += 1
    if saved >= 6:
        break
print('Saved:', saved, 'to', out)
