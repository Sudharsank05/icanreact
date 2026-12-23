import time

import cv2


def run_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    fps = 0.0
    prev_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            elapsed = now - prev_time
            prev_time = now
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps = 0.9 * fps + 0.1 * instant_fps

            height, width = frame.shape[:2]
            cv2.putText(
                frame,
                f"{height} x {width}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv2.imshow("icanreact", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__": 
    run_camera() 
