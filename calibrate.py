import json
import time
from collections import defaultdict
from statistics import median

import cv2

from tracker import Tracker


def load_baseline(path="baseline.json"):
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return {}


def save_baseline(baseline, path="baseline.json"):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(baseline, file, indent=2, sort_keys=True)


def run_calibration(
    cap,
    tracker,
    duration_sec=7.0,
    path="baseline.json",
):
    samples = defaultdict(list)
    face_frame_count = 0
    start_time = time.perf_counter()

    try:
        while True:
            elapsed = time.perf_counter() - start_time
            if elapsed >= duration_sec:
                break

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
            blendshapes = result["blendshapes"]

            if result["face_landmarks"] is not None and blendshapes:
                face_frame_count += 1
                for key, value in blendshapes.items():
                    samples[key].append(value)
                status = "Hold a neutral face"
                status_color = (0, 255, 0)
            else:
                status = "Face not detected!"
                status_color = (0, 0, 255)

            remaining = max(duration_sec - elapsed, 0.0)
            cv2.putText(
                frame,
                f"Hold neutral face... {remaining:.1f}s",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                status,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2,
            )

            progress = min(elapsed / duration_sec, 1.0)
            bar_x1 = 10
            bar_y1 = height - 30
            bar_x2 = width - 10
            bar_y2 = height - 15
            cv2.rectangle(
                frame,
                (bar_x1, bar_y1),
                (bar_x2, bar_y2),
                (100, 100, 100),
                -1,
            )
            cv2.rectangle(
                frame,
                (bar_x1, bar_y1),
                (
                    bar_x1 + int(progress * (bar_x2 - bar_x1)),
                    bar_y2,
                ),
                (0, 255, 0),
                -1,
            )

            cv2.imshow("icanreact-calibration", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cv2.destroyWindow("icanreact-calibration")
                return {}
    except Exception:
        cv2.destroyWindow("icanreact-calibration")
        raise

    cv2.destroyWindow("icanreact-calibration")

    if face_frame_count < 15:
        raise RuntimeError(
            f"Collected only {face_frame_count} face frames; "
            "at least 15 are required"
        )

    baseline = {
        key: median(values)
        for key, values in samples.items()
        if values
    }
    save_baseline(baseline, path)
    return baseline


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    tracker = Tracker()
    try:
        baseline = run_calibration(
            cap,
            tracker,
            duration_sec=7.0,
            path="baseline.json",
        )
        if baseline:
            print(f"Saved {len(baseline)} blendshapes")
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
