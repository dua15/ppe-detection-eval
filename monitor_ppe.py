from collections import Counter, defaultdict, deque
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

WEIGHTS_PATH = Path(
    r"C:\Users\Dua\Downloads\ppe_monitoring\runs\ppe_5class_v1-4\weights\best.pt"
)
VIDEO_PATH = Path(
    r"C:\Users\Dua\OneDrive\Desktop\ppe_monitoring\videos\Video Project.mp4"
)
OUT_DIR = Path(
    r"C:\Users\Dua\OneDrive\Desktop\ppe_monitoring\outputs\runs\detect"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not VIDEO_PATH.exists():
    fallback = Path(
        r"C:\Users\Dua\Downloads\ppe_monitoring\videos\ad3c2dcf-a798-48b6-bd04-d5e33b52f455.mp4"
    )
    if fallback.exists():
        VIDEO_PATH = fallback

assert WEIGHTS_PATH.exists(), f"Missing weights: {WEIGHTS_PATH}"
assert VIDEO_PATH.exists(), f"Missing video: {VIDEO_PATH}"

CONF_THRESH = 0.45
IOU_THRESH = 0.45
MIN_IOP = 0.22

# Task 1 settings (in seconds and normalized polygon points 0.0..1.0)
VIOLATION_TIME_SEC = 1.0      # Worker must have violation inside polygon for at least 1.0s
SMOOTH_WINDOW_SEC = 0.6      # Look back over 0.6s to smooth out single-frame flickers
SMOOTH_RATIO = 0.6           # Needs violation in at least 60% of recent frames in window

# Polygon corners around the danger area (x, y from 0.0 to 1.0)
DANGER_POLYGON_NORM = [
    (0.22, 0.32),
    (0.38, 0.30),
    (0.40, 0.65),
    (0.22, 0.65),
]

PPE_CLASSES = {"helmet", "no helmet", "vest", "no vest"}
VIOLATION_CLASSES = {"no helmet", "no vest"}


def normalize_label(label: str) -> str:
    return label.lower().strip().replace("_", " ")


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection_area(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def region_box(person_box, ppe_name):
    px1, py1, px2, py2 = person_box
    pw = max(1.0, px2 - px1)
    ph = max(1.0, py2 - py1)
    pad_x = 0.12 * pw

    if ppe_name in ("helmet", "no helmet"):
        return (px1 - pad_x, py1 - 0.10 * ph, px2 + pad_x, py1 + 0.42 * ph)
    return (px1 - pad_x, py1 + 0.12 * ph, px2 + pad_x, py1 + 0.85 * ph)


def association_score(person_box, ppe_box, ppe_name):
    target = region_box(person_box, ppe_name)
    p_area = box_area(ppe_box)
    if p_area <= 0:
        return 0.0

    iop = intersection_area(target, ppe_box) / p_area
    if iop < MIN_IOP:
        return 0.0

    tcx, tcy = (target[0] + target[2]) / 2.0, (target[1] + target[3]) / 2.0
    pcx, pcy = (ppe_box[0] + ppe_box[2]) / 2.0, (ppe_box[1] + ppe_box[3]) / 2.0
    diag = max(
        1.0, ((target[2] - target[0]) ** 2 + (target[3] - target[1]) ** 2) ** 0.5
    )
    dist = ((tcx - pcx) ** 2 + (tcy - pcy) ** 2) ** 0.5
    proximity = max(0.0, 1.0 - (dist / diag))

    return 0.75 * iop + 0.25 * proximity


def draw_thin_tag(frame, text, x, y, bg_color, fg_color=(255, 255, 255), scale=0.45):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    top_y = max(2, y - th - 4)
    bot_y = min(frame.shape[0] - 2, top_y + th + baseline + 4)
    left_x = max(2, x)
    right_x = min(frame.shape[1] - 2, left_x + tw + 6)
    cv2.rectangle(frame, (left_x, top_y), (right_x, bot_y), bg_color, -1)
    cv2.putText(
        frame,
        text,
        (left_x + 3, bot_y - baseline - 2),
        font,
        scale,
        fg_color,
        thickness,
        cv2.LINE_AA,
    )


def main():
    model = YOLO(str(WEIGHTS_PATH))
    norm_names = {k: normalize_label(v) for k, v in model.names.items()}
    person_ids = [k for k, v in norm_names.items() if v == "person"]
    assert person_ids, f"'person' class not found in model.names: {model.names}"
    person_id = person_ids[0]

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    assert cap.isOpened(), f"Could not open video: {VIDEO_PATH}"

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = OUT_DIR / f"monitored_poly_{VIDEO_PATH.stem}.mp4"
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )

    poly_pts = np.array(
        [[int(x * w), int(y * h)] for x, y in DANGER_POLYGON_NORM],
        dtype=np.int32,
    )
    poly_top_x, poly_top_y = int(poly_pts[:, 0].min()), int(poly_pts[:, 1].min())

    window_len = max(1, int(round(SMOOTH_WINDOW_SEC * fps)))
    dt = 1.0 / fps

    # Per-worker, per-violation tracking state
    history = defaultdict(lambda: deque(maxlen=window_len))
    duration_sec = Counter()
    sent_alerts = set()      # Stores (worker_id, violation_name) once alerted
    alerts_log = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        video_sec = frame_idx / fps

        # Draw polygon danger zone
        cv2.polylines(frame, [poly_pts], isClosed=True, color=(0, 180, 255), thickness=1)
        draw_thin_tag(
            frame,
            "DANGER POLYGON",
            poly_top_x,
            max(16, poly_top_y - 4),
            (0, 140, 220),
        )

        track_res = model.track(
            frame,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            classes=[person_id],
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]

        det_res = model.predict(
            frame,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            verbose=False,
        )[0]

        persons = []
        if track_res.boxes is not None and len(track_res.boxes) > 0:
            pxyxy = track_res.boxes.xyxy.cpu().numpy()
            pids = (
                track_res.boxes.id.cpu().numpy().astype(int)
                if track_res.boxes.id is not None
                else [-1] * len(pxyxy)
            )
            pconfs = track_res.boxes.conf.cpu().numpy()
            for idx, (box, tid, pconf) in enumerate(zip(pxyxy, pids, pconfs)):
                persons.append({
                    "idx": idx,
                    "box": box,
                    "id": int(tid),
                    "conf": float(pconf),
                    "assigned_ppe": [],
                    "violations": set(),
                })

        ppe_items = []
        if det_res.boxes is not None and len(det_res.boxes) > 0:
            bxyxy = det_res.boxes.xyxy.cpu().numpy()
            bcls = det_res.boxes.cls.cpu().numpy().astype(int)
            bconfs = det_res.boxes.conf.cpu().numpy()
            for box, cid, bconf in zip(bxyxy, bcls, bconfs):
                cname = norm_names[cid]
                if cname in PPE_CLASSES:
                    ppe_items.append({
                        "box": box,
                        "name": cname,
                        "conf": float(bconf),
                    })

        candidates = []
        for p_idx, p in enumerate(persons):
            for m_idx, m in enumerate(ppe_items):
                score = association_score(p["box"], m["box"], m["name"])
                if score > 0:
                    candidates.append((score, p_idx, m_idx))

        candidates.sort(reverse=True, key=lambda x: x[0])
        used_slots = set()
        used_ppe = set()

        for score, p_idx, m_idx in candidates:
            if m_idx in used_ppe:
                continue
            ppe_name = ppe_items[m_idx]["name"]
            slot = "head" if ppe_name in ("helmet", "no helmet") else "torso"
            if (p_idx, slot) in used_slots:
                continue

            used_slots.add((p_idx, slot))
            used_ppe.add(m_idx)
            persons[p_idx]["assigned_ppe"].append(ppe_name)
            if ppe_name in VIOLATION_CLASSES:
                persons[p_idx]["violations"].add(ppe_name)

        for p in persons:
            x1, y1, x2, y2 = map(int, p["box"])
            tid = p["id"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            in_poly = cv2.pointPolygonTest(poly_pts, (cx, cy), False) >= 0

            worker_alerted = False
            if tid != -1:
                for vname in VIOLATION_CLASSES:
                    active_now = in_poly and (vname in p["violations"])
                    hist = history[(tid, vname)]
                    hist.append(1 if active_now else 0)

                    smooth_active = (sum(hist) / len(hist)) >= SMOOTH_RATIO
                    if smooth_active:
                        duration_sec[(tid, vname)] += dt
                    else:
                        duration_sec[(tid, vname)] = max(0.0, duration_sec[(tid, vname)] - dt)

                    alert_key = (tid, vname)
                    if duration_sec[alert_key] >= VIOLATION_TIME_SEC and alert_key not in sent_alerts:
                        sent_alerts.add(alert_key)
                        msg = f"ALERT @ {video_sec:.1f}s -> Worker #{tid} | {vname} in polygon"
                        alerts_log.append(msg)
                        print(msg)

                    if alert_key in sent_alerts or smooth_active:
                        worker_alerted = True

            box_color = (60, 60, 210) if worker_alerted else (195, 195, 25)
            id_part = f"#{tid} " if tid != -1 else ""
            zone_part = " POLY" if in_poly else ""
            alert_part = " ALERT" if worker_alerted else ""
            person_tag = f"{id_part}person {p['conf']:.2f}{zone_part}{alert_part}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)
            draw_thin_tag(frame, person_tag, x1, y1, box_color, fg_color=(15, 15, 15))

        for m in ppe_items:
            mx1, my1, mx2, my2 = map(int, m["box"])
            mname = m["name"]
            if mname == "no vest":
                mcolor = (225, 225, 225)
                fg = (15, 15, 15)
            elif mname == "no helmet":
                mcolor = (180, 90, 25)
                fg = (255, 255, 255)
            else:
                mcolor = (195, 145, 35)
                fg = (15, 15, 15)

            cv2.rectangle(frame, (mx1, my1), (mx2, my2), mcolor, 1)
            draw_thin_tag(frame, f"{mname} {m['conf']:.2f}", mx1, my1, mcolor, fg_color=fg)

        draw_thin_tag(
            frame,
            f"Alerts Sent: {len(sent_alerts)}",
            12,
            72,
            (30, 30, 30),
            fg_color=(90, 90, 255),
            scale=0.55,
        )
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"Done! Saved output video to {out_path}")
    print(f"Total unique alerts (1 per worker per violation): {len(sent_alerts)}")


if __name__ == "__main__":
    main()