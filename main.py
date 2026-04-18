import os
import time
import urllib.request
import cv2
import numpy as np
import pyrealsense2 as rs
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/object_detector/"
    "efficientdet_lite0/float16/1/efficientdet_lite0.tflite"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "efficientdet_lite0.tflite")
WIDTH, HEIGHT, FPS = 640, 480, 30


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading model to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def make_detector():
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        category_allowlist=["person"],
        score_threshold=0.5,
        max_results=10,
    )
    return vision.ObjectDetector.create_from_options(options)


def main():
    ensure_model()
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    pipeline.start(config)

    detector = make_detector()
    start = time.monotonic()

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts_ms = int((time.monotonic() - start) * 1000)
            result = detector.detect_for_video(mp_image, ts_ms)

            for idx, det in enumerate(result.detections, start=1):
                bbox = det.bounding_box
                x1, y1 = bbox.origin_x, bbox.origin_y
                x2, y2 = x1 + bbox.width, y1 + bbox.height
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                
                badge_text = str(idx)
                (tw, th), _ = cv2.getTextSize(
                    badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                )
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x1 + tw + 8, y1 + th + 8),
                    (255, 0, 0),
                    -1,  
                )
                cv2.putText(
                    frame,
                    badge_text,
                    (x1 + 4, y1 + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                if det.categories:
                    c = det.categories[0]
                    label = f"{c.category_name} {c.score:.2f}"
                    cv2.putText(
                        frame, label, (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2,
                    )

            total = len(result.detections)
            cv2.putText(
                frame,
                f"People: {total}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.imshow("robosense", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        detector.close()
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()