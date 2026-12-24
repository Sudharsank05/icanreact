import argparse
import time

import cv2

from calibrate import load_baseline, run_calibration
from overlay import AssetStore, overlay_bgra
from reactions import ReactionStabilizer, detect_raw
from tracker import Tracker

REACTIONS = [
    "hands_over_face",  # 1
    "heart_hands",      # 2
    "timeout",          # 3
    "crashing_out",     # 4
    "dance",            # 5
    "nose_pinch",       # 6
    "flirty",           # 7
    "hand_up",          # 8
    "spin",             # 9
    "talking_to_wall",  # 0
    "gasp",             # -
    "tongue_out",       # =
    "mouth",            # [
    "disgust",          # ]
    "side_eye",         # \
]

REACTION_HOTKEYS = "1234567890-=[]\\"

REACTION_TO_ASSET = {
    "hands_over_face": "cover_nose",
    "heart_hands": "heart",
    "timeout": "time_out",
    "crashing_out": "crashing_out",
    "dance": "dance",
    "nose_pinch": "nose_closed",
    "flirty": "flirty",
    "hand_up": "hand_up",
    "spin": "spin",
    "talking_to_wall": "talking_to_wall",
    "gasp": "open_mouth",
    "tongue_out": "tongue_out",
    "mouth": "mouth",
    "disgust": "disgusted",
    "side_eye": "suspicious",
}


def open_virtual_cam(width, height, fps=30):
    import pyvirtualcam

    try:
        cam = pyvirtualcam.Camera(
            width=width,
            height=height,
            fps=fps,
            fmt=pyvirtualcam.PixelFormat.RGB,
        )
        print(f"Virtual camera active: {cam.device} ({cam.width}x{cam.height})")
        return cam
    except RuntimeError as exc:
        print(
            f"Virtual camera unavailable ({exc}). "
            "On macOS, install and open OBS Studio once, "
            "or run with --no-vcam."
        )
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-vcam", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--baseline", default="baseline.json")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")
    print(f"Using input camera index: {args.camera}")

    store = AssetStore(args.assets)
    tracker = Tracker()
    stabilizer = ReactionStabilizer(on_frames=3, min_hold_sec=0.8)
    baseline = load_baseline(args.baseline)

    for reaction in REACTIONS:
        stem = REACTION_TO_ASSET.get(reaction, reaction)
        if stem not in store.assets:
            print(f"[warn] missing asset '{stem}' for '{reaction}'")

    vcam = None
    show_hud = True
    fps = 0.0
    prev_time = time.perf_counter()

    smooth_x = smooth_y = smooth_w = None
    last_shown = None
    reaction_start = prev_time
    override_reaction = None
    override_until = 0.0

    try:
        if args.calibrate:
            new_baseline = run_calibration(
                cap, tracker, duration_sec=7.0, path=args.baseline
            )
            if new_baseline:
                baseline = new_baseline
            prev_time = time.perf_counter()

        while True:
            ret, frame = cap.read()
            if not ret:
                print(
                    f"[error] Camera {args.camera} stopped sending frames. "
                    "If that index is OBS Virtual Camera, run with --camera 1 "
                    "(or --no-vcam)."
                )
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            now = time.perf_counter()

            # Lazy-init vcam from real frame size (macOS CAP_PROP can lie)
            if not args.no_vcam and vcam is None:
                vcam = open_virtual_cam(width, height, fps=30)
                if vcam is None:
                    args.no_vcam = True

            # 1. Track + classify + stabilize
            result = tracker.process(frame, int(now * 1000))
            raw = detect_raw(result, baseline)
            active = stabilizer.update(raw, now)

            # 2. Manual hotkey override (keys 1-8)
            shown = override_reaction if now < override_until else active

            # Reset GIF playhead whenever reaction changes
            if shown != last_shown:
                reaction_start = now
                last_shown = shown

            # 3. Head-anchored meme overlay (drawn onto CLEAN frame)
            face_landmarks = result["face_landmarks"]
            if face_landmarks:
                face_w = (
                    abs(face_landmarks[454].x - face_landmarks[234].x)
                    * width
                )
                curr_x = face_landmarks[10].x * width
                curr_y = face_landmarks[10].y * height - 0.5 * face_w
                curr_w = face_w * 1.4

                if smooth_x is None:
                    smooth_x, smooth_y, smooth_w = curr_x, curr_y, curr_w
                else:
                    smooth_x = 0.7 * smooth_x + 0.3 * curr_x
                    smooth_y = 0.7 * smooth_y + 0.3 * curr_y
                    smooth_w = 0.7 * smooth_w + 0.3 * curr_w

                if shown is not None:
                    stem = REACTION_TO_ASSET.get(shown, shown)
                    if stem in store.assets:
                        sprite = store.get_frame(stem, now - reaction_start)
                        overlay_bgra(
                            frame,
                            sprite,
                            int(smooth_x),
                            int(smooth_y),
                            int(smooth_w),
                        )

            # 4. Send clean RGB frame (NO debug HUD) to Zoom/Meet
            if vcam is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if rgb.shape[1] != vcam.width or rgb.shape[0] != vcam.height:
                    rgb = cv2.resize(rgb, (vcam.width, vcam.height))
                vcam.send(rgb)
                vcam.sleep_until_next_frame()

            # 5. Update FPS
            elapsed = now - prev_time
            prev_time = now
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps = (
                    instant_fps
                    if fps == 0.0
                    else 0.9 * fps + 0.1 * instant_fps
                )

            # 6. Preview window (with optional HUD)
            preview = frame.copy() if show_hud else frame
            if show_hud:
                lines = [
                    f"FPS: {fps:.1f} | Calibrated: {bool(baseline)}",
                    f"raw: {raw} | active: {shown}",
                    "keys: 1-9,0,-,=,[,],\\ meme | c calibrate | d HUD | q quit",
                ]
                for i, text in enumerate(lines):
                    cv2.putText(
                        preview,
                        text,
                        (10, 30 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

            cv2.imshow("icanreact", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                show_hud = not show_hud
            elif key == ord("c"):
                new_baseline = run_calibration(
                    cap, tracker, duration_sec=7.0, path=args.baseline
                )
                if new_baseline:
                    baseline = new_baseline
                prev_time = time.perf_counter()
            elif key < 128 and chr(key) in REACTION_HOTKEYS:
                idx = REACTION_HOTKEYS.index(chr(key))
                if idx < len(REACTIONS):
                    override_reaction = REACTIONS[idx]
                    override_until = now + 2.0
    finally:
        if vcam is not None:
            vcam.close()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()