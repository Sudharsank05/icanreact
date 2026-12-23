import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class Tracker:
    def __init__(
        self,
        face_model="models/face_landmarker.task",
        hand_model="models/hand_landmarker.task",
    ):
        self.last_ts = -1

        face_options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=face_model),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(face_options)

        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=hand_model),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)


    def process(self, frame_bgr, timestamp_ms):
        timestamp_ms = max(int(timestamp_ms), self.last_ts + 1)
        self.last_ts = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        face_result = self.face_landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )
        hand_result = self.hand_landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        face_landmarks = None
        if face_result.face_landmarks:
            face_landmarks = face_result.face_landmarks[0]

        blendshapes = {}
        if face_result.face_blendshapes:
            blendshapes = {
                category.category_name: category.score
                for category in face_result.face_blendshapes[0]
            }

        return {
            "face_landmarks": face_landmarks,
            "blendshapes": blendshapes,
            "hands": hand_result.hand_landmarks,
        }

    def close(self):
        self.face_landmarker.close()
        self.hand_landmarker.close()

if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    tracker = Tracker()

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
                for index in (10, 1, 152):
                    landmark = face_landmarks[index]
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            for hand in result["hands"]:
                wrist = hand[0]
                x = int(wrist.x * width)
                y = int(wrist.y * height)
                cv2.circle(frame, (x, y), 7, (255, 0, 0), -1)

            top = sorted(
                result["blendshapes"].items(),
                key=lambda item: item[1],
                reverse=True,
            )[:3]

            y = 30
            for name, score in top:
                if score > 0.2:
                    cv2.putText(
                        frame,
                        f"{name}: {score:.2f}",
                        (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )
                    y += 25

            cv2.putText(
                frame,
                f"hands: {len(result['hands'])}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
            )

            cv2.imshow("icanreact", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()