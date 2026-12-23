import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence

from tracker import Tracker


def load_asset(path):
    frames = []

    with Image.open(path) as img:
        for frame in ImageSequence.Iterator(img):
            duration_ms = max(int(frame.info.get("duration", 80)), 20)
            rgba = np.array(frame.convert("RGBA"))
            bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
            frames.append((bgra, duration_ms))

    return frames


def overlay_bgra(canvas, sprite, center_x, center_y, target_w):
    if target_w < 2:
        return

    sprite_h, sprite_w = sprite.shape[:2]
    if sprite_h < 1 or sprite_w < 1:
        return

    target_h = max(
        1,
        int(round(sprite_h * target_w / sprite_w)),
    )
    resized = cv2.resize(
        sprite,
        (target_w, target_h),
        interpolation=cv2.INTER_AREA,
    )

    canvas_h, canvas_w = canvas.shape[:2]
    sprite_h, sprite_w = resized.shape[:2]

    x1 = int(center_x - target_w / 2)
    y1 = int(center_y - target_h / 2)
    x2 = x1 + sprite_w
    y2 = y1 + sprite_h

    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(canvas_w, x2)
    cy2 = min(canvas_h, y2)

    if cx1 >= cx2 or cy1 >= cy2:
        return

    sx1 = cx1 - x1
    sy1 = cy1 - y1
    sx2 = sx1 + (cx2 - cx1)
    sy2 = sy1 + (cy2 - cy1)

    roi_sprite = resized[sy1:sy2, sx1:sx2]
    roi_canvas = canvas[cy1:cy2, cx1:cx2]
    alpha = roi_sprite[:, :, 3:4].astype(np.float32) / 255.0

    canvas[cy1:cy2, cx1:cx2] = (
        alpha * roi_sprite[:, :, :3]
        + (1.0 - alpha) * roi_canvas
    ).astype(np.uint8)


class AssetStore:
    def __init__(self, assets_dir="assets"):
        self.assets = {}
        asset_dir = Path(assets_dir)
        extensions = {".png", ".jpg", ".jpeg", ".gif"}

        if asset_dir.exists():
            for path in sorted(asset_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in extensions:
                    self.assets[path.stem] = load_asset(path)

    def get_frame(self, name, elapsed_sec):
        frames = self.assets[name]
        total_duration_ms = sum(duration for _, duration in frames)
        elapsed_ms = int(max(elapsed_sec, 0) * 1000)
        position_ms = elapsed_ms % total_duration_ms

        cumulative_ms = 0
        for sprite, duration_ms in frames:
            cumulative_ms += duration_ms
            if position_ms < cumulative_ms:
                return sprite

        return frames[-1][0]


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    store = AssetStore("assets")
    if not store.assets:
        raise RuntimeError("No supported meme assets found")

    meme_name = next(iter(store.assets))
    tracker = Tracker()
    start_time = time.perf_counter()
    smooth_x = None
    smooth_y = None
    smooth_width = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            timestamp_ms = max(
                int(time.perf_counter() * 1000),
                tracker.last_ts + 1,
            )
            result = tracker.process(frame, timestamp_ms)
            face_landmarks = result["face_landmarks"]

            if face_landmarks:
                lm_left = face_landmarks[234]
                lm_right = face_landmarks[454]
                face_w = abs(lm_right.x - lm_left.x) * width
                target_w = int(face_w * 1.4)

                forehead = face_landmarks[10]
                curr_x = int(forehead.x * width)
                curr_y = int(forehead.y * height - 0.5 * face_w)
                curr_width = target_w

                if smooth_x is None:
                    smooth_x = curr_x
                    smooth_y = curr_y
                    smooth_width = curr_width
                else:
                    smooth_x = 0.7 * smooth_x + 0.3 * curr_x
                    smooth_y = 0.7 * smooth_y + 0.3 * curr_y
                    smooth_width = 0.7 * smooth_width + 0.3 * curr_width

                elapsed_sec = time.perf_counter() - start_time
                sprite = store.get_frame(meme_name, elapsed_sec)
                overlay_bgra(
                    frame,
                    sprite,
                    int(smooth_x),
                    int(smooth_y),
                    int(smooth_width),
                )

            cv2.putText(
                frame,
                meme_name,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("icanreact", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
