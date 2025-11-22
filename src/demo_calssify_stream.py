# demo_classify_stream.py
import cv2
from coral_classifier import CoralClassifier

# Paths relative to this script (when run from src/)

# Local development model (CPU only)
# MODEL_PATH = "../models/mobilenet_v2_1.0_224_quant.tflite"
# compile to get Edge TPU model:
# edgetpu_compiler mobilenet_v2_1.0_224_quant.tflite

# Edge TPU model
MODEL_PATH = "../models/mobilenet_v2_1.0_224_quant_edgetpu.tflite"

LABELS_PATH = "../models/imagenet_labels.txt"


def main():
    clf = CoralClassifier(MODEL_PATH, LABELS_PATH,
                          top_k=3, score_threshold=0.1)

    # 0 = default webcam; replace with video file or RTSP URL as needed
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open camera/stream")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = clf.classify_patch(frame)

        # Draw top-1 label on the frame
        if results:
            top = results[0]
            text = f"{top['label']} ({top['score']:.2f})"
            cv2.putText(
                frame,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Ravenity Coral MobileNetV2 stream", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
