# coral_classifier.py
import numpy as np
import cv2

from pycoral.utils.edgetpu import make_interpreter
from pycoral.adapters import common, classify


class CoralClassifier:
    def __init__(self, model_path, labels_path,
                 top_k=3, score_threshold=0.2):
        # Create interpreter for Edge TPU model
        self.interpreter = make_interpreter(model_path)
        self.interpreter.allocate_tensors()

        # Load labels file (one label per line)
        with open(labels_path, "r") as f:
            self.labels = [l.strip() for l in f.readlines()]

        self.top_k = top_k
        self.score_threshold = score_threshold

        # Model input size (width, height)
        self.input_width, self.input_height = common.input_size(self.interpreter)

    def preprocess(self, bgr_image):
        """
        Resize + convert BGR (OpenCV) → RGB uint8 as model expects.
        """
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_width, self.input_height))
        input_tensor = np.asarray(resized, dtype=np.uint8)
        return input_tensor

    def classify_patch(self, bgr_image):
        """
        Classify one image/patch and return list of {id,label,score}.
        """
        input_tensor = self.preprocess(bgr_image)
        common.set_input(self.interpreter, input_tensor)
        self.interpreter.invoke()

        classes = classify.get_classes(
            self.interpreter,
            top_k=self.top_k,
            score_threshold=self.score_threshold
        )

        results = []
        for c in classes:
            label = self.labels[c.id] if c.id < len(self.labels) else str(c.id)
            results.append(
                {
                    "id": int(c.id),
                    "label": label,
                    "score": float(c.score),
                }
            )
        return results
