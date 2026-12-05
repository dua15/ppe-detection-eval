from pathlib import Path
import cv2

VIDEO_PATH = Path(r"C:\Users\Dua\OneDrive\Desktop\ppe_monitoring\videos\Video Project.mp4")
OUT_DIR = Path(r"C:\Users\Dua\Downloads\ppe_monitoring\dataset_100\images\raw")
TARGET_FRAMES = 100

OUT_DIR.mkdir(parents=True, exist_ok=True)
assert VIDEO_PATH.exists(), f"Missing video: {VIDEO_PATH}"

cap = cv2.VideoCapture(str(VIDEO_PATH))
assert cap.isOpened(), f"Could not open video: {VIDEO_PATH}"

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = max(1, total_frames // TARGET_FRAMES)

saved = 0
frame_idx = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    if frame_idx % step == 0 and saved < TARGET_FRAMES:
        filename = OUT_DIR / f"frame_{saved:04d}_idx{frame_idx:06d}.jpg"
        cv2.imwrite(str(filename), frame)
        saved += 1

    frame_idx += 1

cap.release()
print(f"Total video frames: {total_frames} | Step: {step} | Saved: {saved} frames to {OUT_DIR}")