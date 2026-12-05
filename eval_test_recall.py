from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from ultralytics import YOLO

WEIGHTS_PATH = Path(
    r"C:\Users\Dua\OneDrive\Desktop\ppe_monitoring\runs\ppe_5class_clean_v1_yolov8s_ft15_640\weights\best.pt"
)
TEST_IMAGES = Path(
    r"C:\Users\Dua\OneDrive\Desktop\ppe_monitoring\datasets\ppe-5class-clean.v2i.yolov8 (1)\test\images"
)
TEST_LABELS = Path(
    r"C:\Users\Dua\OneDrive\Desktop\ppe_monitoring\datasets\ppe-5class-clean.v2i.yolov8 (1)\test\labels"
)

CLASS_NAMES = {0: "helmet", 1: "no helmet", 2: "no vest", 3: "person", 4: "vest"}
CLASS_COLORS = {
    0: "#16a34a",
    1: "#dc2626",
    2: "#ea580c",
    3: "#2563eb",
    4: "#0d9488",
}
NO_HELMET_ID = 1
PERSON_ID = 3
BG_IDX = len(CLASS_NAMES)

TARGET_NO_HELMET = 0.85
TARGET_PERSON = 0.90
SKIP_TALL_NO_HELMET_GT = True
SAVE_ROUNDED_SAMPLE_PREDS = False
MAX_SAMPLE_IMAGES = 10


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def save_rounded_cm(cm_norm: np.ndarray, labels: list[str], out_path: Path, title: str) -> None:
    n_rows, n_cols = cm_norm.shape
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_aspect("equal")

    cmap = plt.cm.Blues
    for r in range(n_rows):
        for c in range(n_cols):
            val = float(cm_norm[r, c])
            face = cmap(min(max(val, 0.0), 1.0)) if val >= 0.01 else (0.97, 0.98, 1.0, 1.0)
            patch = FancyBboxPatch(
                (c - 0.42, r - 0.42),
                0.84,
                0.84,
                boxstyle="round,pad=0.02,rounding_size=0.16",
                linewidth=1.0,
                edgecolor="#cbd5e1",
                facecolor=face,
            )
            ax.add_patch(patch)
            if val >= 0.01:
                txt_color = "white" if val > 0.5 else "black"
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5)

    ax.set_xticks(range(n_cols), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(n_rows), labels=labels)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_curved_prediction_image(
    img_bgr: np.ndarray,
    xyxy: np.ndarray,
    clss: np.ndarray,
    confs: np.ndarray,
    out_path: Path,
) -> None:
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(w / 100.0, h / 100.0), dpi=100)
    ax.imshow(img_rgb)
    ax.set_axis_off()

    for box, c_id, score in zip(xyxy, clss, confs):
        c_int = int(c_id)
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bw_box, bh_box = max(1.0, x2 - x1), max(1.0, y2 - y1)
        color = CLASS_COLORS.get(c_int, "#f59e0b")
        radius = min(12.0, 0.18 * min(bw_box, bh_box))

        rect = FancyBboxPatch(
            (x1, y1),
            bw_box,
            bh_box,
            boxstyle=f"round,pad=0,rounding_size={radius:.1f}",
            linewidth=2.0,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)

        label_txt = f"{CLASS_NAMES.get(c_int, c_int)} {float(score):.2f}"
        ax.text(
            x1,
            max(12.0, y1 - 4.0),
            label_txt,
            color="white",
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.35", facecolor=color, edgecolor="none"),
        )

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def collect_test_records() -> tuple[list[tuple[Path, dict[int, list[np.ndarray]]]], dict[int, int], int]:
    records = []
    gt_total = {c: 0 for c in CLASS_NAMES}
    skipped_tall = 0

    for img_path in sorted(TEST_IMAGES.glob("*.*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes = {c: [] for c in CLASS_NAMES}
        lbl = TEST_LABELS / f"{img_path.stem}.txt"
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                p = line.strip().split()
                if len(p) < 5:
                    continue
                c_id = int(float(p[0]))
                xc, yc, bw, bh = map(float, p[1:5])
                if c_id in gt_boxes:
                    bw_px, bh_px = bw * w, bh * h
                    if (
                        SKIP_TALL_NO_HELMET_GT
                        and c_id == NO_HELMET_ID
                        and bh_px > 150
                        and bh_px > bw_px * 2.5
                    ):
                        skipped_tall += 1
                        continue
                    gt_boxes[c_id].append(
                        np.array([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
                    )
                    gt_total[c_id] += 1

        records.append((img_path, gt_boxes))

    return records, gt_total, skipped_tall


def evaluate_setting(
    model: YOLO,
    records: list[tuple[Path, dict[int, list[np.ndarray]]]],
    gt_total: dict[int, int],
    skipped_tall: int,
    conf_thresh: float,
    iou_thresh: float,
) -> None:
    tp = {c: 0 for c in CLASS_NAMES}
    cm = np.zeros((BG_IDX + 1, BG_IDX + 1), dtype=int)

    sample_dir = Path(f"curved_results_conf{conf_thresh:.2f}")
    if SAVE_ROUNDED_SAMPLE_PREDS:
        sample_dir.mkdir(exist_ok=True)
    saved_samples = 0

    for img_path, gt_boxes in records:
        res = model.predict(str(img_path), imgsz=640, conf=conf_thresh, iou=0.55, verbose=False)[0]
        pred_boxes = {c: [] for c in CLASS_NAMES}
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            order = np.argsort(-confs)
            xyxy, clss, confs = xyxy[order], clss[order], confs[order]

            for i in range(len(confs)):
                c = int(clss[i])
                if c in pred_boxes:
                    pred_boxes[c].append(xyxy[i])

            if SAVE_ROUNDED_SAMPLE_PREDS and saved_samples < MAX_SAMPLE_IMAGES:
                img = cv2.imread(str(img_path))
                if img is not None:
                    save_curved_prediction_image(
                        img,
                        xyxy,
                        clss,
                        confs,
                        sample_dir / f"{img_path.stem}_curved.png",
                    )
                    saved_samples += 1

        for c in CLASS_NAMES:
            matched_gt = set()
            for p_box in pred_boxes[c]:
                best_iou, best_j = 0.0, -1
                for j, g_box in enumerate(gt_boxes[c]):
                    if j not in matched_gt:
                        iou = box_iou(p_box, g_box)
                        if iou > best_iou:
                            best_iou, best_j = iou, j
                if best_iou >= iou_thresh and best_j != -1:
                    matched_gt.add(best_j)
                    tp[c] += 1
                    cm[c, c] += 1
                else:
                    cm[c, BG_IDX] += 1

            for j in range(len(gt_boxes[c])):
                if j not in matched_gt:
                    cm[BG_IDX, c] += 1

    nh_rec = tp[NO_HELMET_ID] / gt_total[NO_HELMET_ID] if gt_total[NO_HELMET_ID] else 0.0
    p_rec = tp[PERSON_ID] / gt_total[PERSON_ID] if gt_total[PERSON_ID] else 0.0

    print(f"\n=== conf={conf_thresh:.2f}, iou={iou_thresh:.2f} (skipped {skipped_tall} tall GT boxes) ===")
    for c, name in CLASS_NAMES.items():
        rec = tp[c] / gt_total[c] if gt_total[c] else 0.0
        print(f"  {name:10s}: {rec:.4f} ({tp[c]}/{gt_total[c]})")

    nh_status = "PASS" if nh_rec >= TARGET_NO_HELMET else f"NEED {TARGET_NO_HELMET:.2f}"
    p_status = "PASS" if p_rec >= TARGET_PERSON else f"NEED {TARGET_PERSON:.2f}"
    print(f"  -> no helmet: {nh_rec:.4f} [{nh_status}] | person: {p_rec:.4f} [{p_status}]")

    labels = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))] + ["background"]
    col_sums = cm.sum(axis=0, keepdims=True)
    cm_norm = np.divide(cm, col_sums, out=np.zeros_like(cm, dtype=float), where=col_sums > 0)

    out_file = Path(f"confusion_matrix_conf{conf_thresh:.2f}_iou{iou_thresh:.2f}.png")
    save_rounded_cm(
        cm_norm,
        labels,
        out_file,
        f"Confusion Matrix Normalized (conf={conf_thresh:.2f}, iou={iou_thresh:.2f})",
    )
    print(f"  -> saved {out_file}")


def plot_test_curves(
    model: YOLO,
    records: list[tuple[Path, dict[int, list[np.ndarray]]]],
    gt_total: dict[int, int],
    iou_thresh: float = 0.50,
) -> None:
    out_dir = Path(f"test_curves_iou{iou_thresh:.2f}")
    out_dir.mkdir(exist_ok=True)

    # Run predictions once at low confidence (0.01) and sweep thresholds in memory
    all_preds: list[dict[int, list[tuple[np.ndarray, float]]]] = []
    for img_path, _ in records:
        res = model.predict(str(img_path), imgsz=640, conf=0.01, iou=0.55, verbose=False)[0]
        per_cls: dict[int, list[tuple[np.ndarray, float]]] = {c: [] for c in CLASS_NAMES}
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            order = np.argsort(-confs)
            for idx in order:
                c = int(clss[idx])
                if c in per_cls:
                    per_cls[c].append((xyxy[idx], float(confs[idx])))
        all_preds.append(per_cls)

    confs_grid = np.linspace(0.01, 0.95, 48)
    prec_curves = {c: [] for c in CLASS_NAMES}
    rec_curves = {c: [] for c in CLASS_NAMES}
    f1_curves = {c: [] for c in CLASS_NAMES}

    for ct in confs_grid:
        for c in CLASS_NAMES:
            tp_c = 0
            fp_c = 0
            for (_, gt_boxes), per_cls in zip(records, all_preds):
                filtered = [b for b, sc in per_cls[c] if sc >= ct]
                matched_gt = set()
                for p_box in filtered:
                    best_iou, best_j = 0.0, -1
                    for j, g_box in enumerate(gt_boxes[c]):
                        if j not in matched_gt:
                            iou = box_iou(p_box, g_box)
                            if iou > best_iou:
                                best_iou, best_j = iou, j
                    if best_iou >= iou_thresh and best_j != -1:
                        matched_gt.add(best_j)
                        tp_c += 1
                    else:
                        fp_c += 1

            p_val = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 1.0
            r_val = tp_c / gt_total[c] if gt_total[c] > 0 else 0.0
            f1_val = (2 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
            prec_curves[c].append(p_val)
            rec_curves[c].append(r_val)
            f1_curves[c].append(f1_val)

    mean_p = np.mean([prec_curves[c] for c in CLASS_NAMES], axis=0)
    mean_r = np.mean([rec_curves[c] for c in CLASS_NAMES], axis=0)
    mean_f1 = np.mean([f1_curves[c] for c in CLASS_NAMES], axis=0)
    best_idx = int(np.argmax(mean_f1))

    # 1. Precision-Confidence
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c, name in CLASS_NAMES.items():
        ax.plot(confs_grid, prec_curves[c], label=name, linewidth=1.6)
    ax.plot(confs_grid, mean_p, label=f"all classes {mean_p[-1]:.2f} at 0.95", color="blue", linewidth=3.0)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Precision")
    ax.set_title(f"Test Precision-Confidence Curve (IoU={iou_thresh:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(out_dir / "Test_P_curve.png", dpi=150)
    plt.close(fig)

    # 2. Recall-Confidence
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c, name in CLASS_NAMES.items():
        ax.plot(confs_grid, rec_curves[c], label=name, linewidth=1.6)
    ax.plot(confs_grid, mean_r, label=f"all classes {mean_r[0]:.2f} at 0.01", color="blue", linewidth=3.0)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Recall")
    ax.set_title(f"Test Recall-Confidence Curve (IoU={iou_thresh:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(out_dir / "Test_R_curve.png", dpi=150)
    plt.close(fig)

    # 3. F1-Confidence
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c, name in CLASS_NAMES.items():
        ax.plot(confs_grid, f1_curves[c], label=name, linewidth=1.6)
    ax.plot(
        confs_grid,
        mean_f1,
        label=f"all classes {mean_f1[best_idx]:.2f} at {confs_grid[best_idx]:.3f}",
        color="blue",
        linewidth=3.0,
    )
    ax.set_xlabel("Confidence")
    ax.set_ylabel("F1")
    ax.set_title(f"Test F1-Confidence Curve (IoU={iou_thresh:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(out_dir / "Test_F1_curve.png", dpi=150)
    plt.close(fig)

    # 4. Precision-Recall
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c, name in CLASS_NAMES.items():
        ax.plot(rec_curves[c], prec_curves[c], label=name, linewidth=1.6)
    ax.plot(mean_r, mean_p, label="all classes (mean)", color="blue", linewidth=3.0)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Test Precision-Recall Curve (IoU={iou_thresh:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(out_dir / "Test_PR_curve.png", dpi=150)
    plt.close(fig)

    print(f"  -> saved new test curves in {out_dir}")


def main() -> None:
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Weights not found: {WEIGHTS_PATH}")
    print("Weights:", WEIGHTS_PATH)
    model = YOLO(str(WEIGHTS_PATH))
    records, gt_total, skipped_tall = collect_test_records()
    for conf_t, iou_t in [(0.05, 0.50), (0.02, 0.40)]:
        evaluate_setting(model, records, gt_total, skipped_tall, conf_t, iou_t)
    plot_test_curves(model, records, gt_total, iou_thresh=0.50)


if __name__ == "__main__":
    main()