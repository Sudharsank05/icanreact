import math
import time
from collections import deque

import cv2

_MOTION_HISTORY = deque(maxlen=40)
_LAST_FACE = {"nose": None, "face_w": None, "chin_y": None, "ts": 0.0}
_HAND_GRACE_SEC = 0.6
_SPIN_WINDOW_SEC = 0.8


def reset_state():
    _MOTION_HISTORY.clear()
    _LAST_FACE["nose"] = None
    _LAST_FACE["face_w"] = None
    _LAST_FACE["chin_y"] = None
    _LAST_FACE["ts"] = 0.0


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def score(blendshapes, baseline, key):
    if baseline is None:
        baseline = {}
    return blendshapes.get(key, 0.0) - baseline.get(key, 0.0)


def _is_finger_extended(hand, tip_idx, pip_idx):
    return hand[tip_idx].y < hand[pip_idx].y


def _head_turn_ratio(face_landmarks):
    left_cheek = face_landmarks[234]
    right_cheek = face_landmarks[454]
    nose = face_landmarks[1]
    face_w = abs(right_cheek.x - left_cheek.x)
    if face_w < 0.01:
        return 0.0
    mid_x = 0.5 * (left_cheek.x + right_cheek.x)
    return (nose.x - mid_x) / face_w


def _update_motion_and_check_spin(now, nose, face_w):
    _MOTION_HISTORY.append((now, nose.x, nose.y))
    cutoff = now - _SPIN_WINDOW_SEC
    while _MOTION_HISTORY and _MOTION_HISTORY[0][0] < cutoff:
        _MOTION_HISTORY.popleft()

    if len(_MOTION_HISTORY) < 8:
        return False

    xs = [point[1] for point in _MOTION_HISTORY]
    ys = [point[2] for point in _MOTION_HISTORY]
    span_x = (max(xs) - min(xs)) / face_w
    span_y = (max(ys) - min(ys)) / face_w

    path_len = 0.0
    for prev, curr in zip(_MOTION_HISTORY, list(_MOTION_HISTORY)[1:]):
        path_len += math.hypot(curr[1] - prev[1], curr[2] - prev[2])
    path_len /= face_w

    return span_x > 0.55 and span_y > 0.28 and path_len > 2.2


def detect_raw(result, baseline=None):
    face_landmarks = result["face_landmarks"]
    hands = result["hands"]
    blendshapes = result["blendshapes"]
    now = time.perf_counter()

    jaw_open = score(blendshapes, baseline, "jawOpen")
    eye_wide_left = score(blendshapes, baseline, "eyeWideLeft")
    eye_wide_right = score(blendshapes, baseline, "eyeWideRight")
    brow_inner_up = score(blendshapes, baseline, "browInnerUp")
    smile_sum = (
        score(blendshapes, baseline, "mouthSmileLeft")
        + score(blendshapes, baseline, "mouthSmileRight")
    )

    nose = None
    face_w = None
    chin_y = None

    if face_landmarks:
        raw_face_w = abs(
            face_landmarks[454].x - face_landmarks[234].x
        )
        if raw_face_w >= 0.01:
            nose = face_landmarks[1]
            face_w = raw_face_w
            chin_y = face_landmarks[152].y
            _LAST_FACE["nose"] = nose
            _LAST_FACE["face_w"] = face_w
            _LAST_FACE["chin_y"] = chin_y
            _LAST_FACE["ts"] = now

    # Keep hands_over_face working briefly if hands hide the face
    if (
        (nose is None or face_w is None)
        and _LAST_FACE["nose"] is not None
        and now - _LAST_FACE["ts"] <= _HAND_GRACE_SEC
    ):
        nose = _LAST_FACE["nose"]
        face_w = _LAST_FACE["face_w"]
        chin_y = _LAST_FACE["chin_y"]

    if nose is None or face_w is None:
        return None

    # --- 1. Two-hand gestures (highest priority) ---
    if len(hands) == 2:
        palm0 = hands[0][9]
        palm1 = hands[1][9]
        wrist0 = hands[0][0]
        wrist1 = hands[1][0]
        hands_gap = dist(palm0, palm1)

        # Hands cupped together over nose/mouth -> cover_nose.jpeg
        if (
            dist(wrist0, nose) < 1.15 * face_w
            and dist(wrist1, nose) < 1.15 * face_w
            and hands_gap < 1.1 * face_w
        ):
            return "hands_over_face"

        # Hands wide on sides/top of head -> crashing_out vs dance
        if (
            chin_y is not None
            and palm0.y < chin_y
            and palm1.y < chin_y
            and hands_gap >= 1.1 * face_w
        ):
            if jaw_open > 0.32:
                return "crashing_out"
            return "dance"

        thumb0 = hands[0][4]
        thumb1 = hands[1][4]
        index0 = hands[0][8]
        index1 = hands[1][8]

        if (
            dist(thumb0, thumb1) < 0.35 * face_w
            and dist(index0, index1) < 0.35 * face_w
        ):
            return "heart_hands"

        fingertips = (8, 12, 16, 20)

        def one_hand_near_other(hand_a, hand_b):
            palm_targets = (hand_b[0], hand_b[9])
            close_count = 0

            for fingertip_index in fingertips:
                fingertip = hand_a[fingertip_index]
                if any(
                    dist(fingertip, palm) < 0.35 * face_w
                    for palm in palm_targets
                ):
                    close_count += 1

            return close_count >= 2

        if (
            one_hand_near_other(hands[0], hands[1])
            or one_hand_near_other(hands[1], hands[0])
        ):
            return "timeout"

    # --- 2. One-hand gestures ---
    if len(hands) == 1:
        hand = hands[0]
        thumb = hand[4]
        index = hand[8]

        # Thumb + index pinched near nose -> nose_closed.gif
        if (
            dist(thumb, index) < 0.35 * face_w
            and dist(thumb, nose) < 0.7 * face_w
            and dist(index, nose) < 0.7 * face_w
        ):
            return "nose_pinch"

        # Finger near mouth while smiling -> flirty.jpeg
        if face_landmarks and smile_sum > 0.25:
            mouth_top = face_landmarks[13]
            mouth_bot = face_landmarks[14]
            mouth_dist = math.hypot(
                index.x - 0.5 * (mouth_top.x + mouth_bot.x),
                index.y - 0.5 * (mouth_top.y + mouth_bot.y),
            )
            if mouth_dist < 0.45 * face_w:
                return "flirty"

        wrist = hand[0]
        fingertip_pip_pairs = (
            (8, 6),
            (12, 10),
            (16, 14),
            (20, 18),
        )
        fingers_extended = sum(
            _is_finger_extended(hand, tip, pip)
            for tip, pip in fingertip_pip_pairs
        )

        if chin_y is not None and wrist.y < chin_y and fingers_extended >= 3:
            return "hand_up"

    # Everything below needs live face landmarks
    if not face_landmarks:
        return None

    # --- 3. Head motion & orientation ---
    if _update_motion_and_check_spin(now, nose, face_w):
        return "spin"

    if abs(_head_turn_ratio(face_landmarks)) > 0.32:
        return "talking_to_wall"

    # --- 4. Facial expressions ---
    # Hands-free flirty fallback: wink + smile
    blink_diff = abs(
        score(blendshapes, baseline, "eyeBlinkLeft")
        - score(blendshapes, baseline, "eyeBlinkRight")
    )
    if blink_diff > 0.35 and smile_sum > 0.25:
        return "flirty"

    # Shocked gasp -> open_mouth.jpeg
    if (
        jaw_open > 0.45
        and (
            eye_wide_left + eye_wide_right > 0.35
            or brow_inner_up > 0.3
        )
    ):
        return "gasp"

    # Tongue out -> tongue_out.jpeg
    mouth_lower_down = (
        score(blendshapes, baseline, "mouthLowerDownLeft")
        + score(blendshapes, baseline, "mouthLowerDownRight")
    )
    if jaw_open > 0.28 and (mouth_lower_down > 0.35 or jaw_open > 0.55):
        return "tongue_out"

    # Mortified / cringe -> mouth.png
    mouth_frown = (
        score(blendshapes, baseline, "mouthFrownLeft")
        + score(blendshapes, baseline, "mouthFrownRight")
    )
    mouth_stretch = (
        score(blendshapes, baseline, "mouthStretchLeft")
        + score(blendshapes, baseline, "mouthStretchRight")
    )
    if mouth_frown > 0.35 or (brow_inner_up > 0.35 and mouth_stretch > 0.3):
        return "mouth"

    # Disgust -> disgusted.jpeg
    nose_sneer_left = score(blendshapes, baseline, "noseSneerLeft")
    nose_sneer_right = score(blendshapes, baseline, "noseSneerRight")
    if nose_sneer_left + nose_sneer_right > 0.4:
        return "disgust"

    # Side-eye -> suspicious.jpeg
    eye_out_left = score(blendshapes, baseline, "eyeLookOutLeft")
    eye_in_right = score(blendshapes, baseline, "eyeLookInRight")
    eye_out_right = score(blendshapes, baseline, "eyeLookOutRight")
    eye_in_left = score(blendshapes, baseline, "eyeLookInLeft")

    if (
        eye_out_left + eye_in_right > 0.65
        or eye_out_right + eye_in_left > 0.65
    ):
        return "side_eye"

    return None


class ReactionStabilizer:
    def __init__(self, on_frames=3, min_hold_sec=0.8):
        self.on_frames = on_frames
        self.min_hold_sec = min_hold_sec
        self.pending = None
        self.pending_count = 0
        self.active = None
        self.active_since = 0.0

    def update(self, raw_reaction, now):
        if raw_reaction == self.pending:
            self.pending_count += 1
        else:
            self.pending = raw_reaction
            self.pending_count = 1

        if raw_reaction is not None:
            if (
                raw_reaction != self.active
                and self.pending_count >= self.on_frames
            ):
                self.active = raw_reaction
                self.active_since = now
            return self.active

        if self.pending_count >= self.on_frames:
            if (
                self.active is not None
                and now - self.active_since >= self.min_hold_sec
            ):
                self.active = None
                self.active_since = now

        return self.active


if __name__ == "__main__":
    from tracker import Tracker

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    tracker = Tracker()
    stabilizer = ReactionStabilizer()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            timestamp_ms = max(
                int(time.perf_counter() * 1000),
                tracker.last_ts + 1,
            )
            result = tracker.process(frame, timestamp_ms)

            raw = detect_raw(result)
            stable = stabilizer.update(
                raw,
                time.perf_counter(),
            )

            cv2.putText(
                frame,
                f"raw: {raw}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"stable: {stable}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            top_blendshapes = sorted(
                result["blendshapes"].items(),
                key=lambda item: item[1],
                reverse=True,
            )[:5]

            y = 90
            for name, value in top_blendshapes:
                cv2.putText(
                    frame,
                    f"{name}: {value:.2f}",
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
                y += 25

            cv2.imshow("icanreact", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
