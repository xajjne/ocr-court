import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .imaging import bounds, contrast_crop, line_crop

DETECTOR = "PP-OCRv5_mobile_det"
RECOGNIZER = "eslav_PP-OCRv5_mobile_rec"
BASE_DETECTION = {"thresh": 0.3, "box_thresh": 0.6, "unclip_ratio": 1.5}
BASE_PROFILE = {"detection": BASE_DETECTION, "preprocess": False}
TERMS = frozenset(
    (Path(__file__).parent / "resources" / "terms.txt").read_text(encoding="utf-8").split()
)
WORD = re.compile(r"[а-яёА-ЯЁ]+")
LATIN = re.compile(r"[a-zA-Z]")


@dataclass
class Line:
    text: str
    quad: np.ndarray
    confidence: float

    @property
    def box(self):
        return bounds(self.quad)


def candidate_features(text, confidence, variant):
    words = WORD.findall(text.lower())
    letters = max(1, sum(ch.isalpha() for ch in text))
    return [
        1.0 - confidence,
        len(LATIN.findall(text)) / letters,
        sum(word in TERMS for word in words) / max(1, len(words)),
        sum(ch in "|[]{}~_*" for ch in text) / max(1, len(text)),
        float(variant),
        min(1.0, len(text) / 110),
    ]


def candidate_cost(candidate, model):
    text, score, variant = candidate
    if not text:
        return math.inf
    if not model:
        return 1.0 - score
    features = candidate_features(text, score, variant)
    expected_error = model["intercept"] + sum(w * f for w, f in zip(model["weights"], features))
    return (1.0 - score) + model["mix"] * (expected_error - (1.0 - score))


def reading_order(quads):
    """Сортировка строк с допуском для фрагментов на одной горизонтали."""
    boxes = [bounds(quad) for quad in quads]
    heights = [box[3] - box[1] for box in boxes]
    margin = max(2, np.median(heights) * 0.55) if heights else 2
    vertical = sorted(range(len(boxes)), key=lambda i: (boxes[i][1] + boxes[i][3]) / 2)
    rows = []
    for i in vertical:
        box = boxes[i]
        center = (box[1] + box[3]) / 2
        if not rows or center - rows[-1][0] > margin:
            rows.append((center, [i]))
        else:
            rows[-1][1].append(i)
    return [i for _, row in rows for i in sorted(row, key=lambda j: boxes[j][0])]


class Engine:
    def __init__(self, models_dir=None, device="cpu"):
        root = Path(__file__).resolve().parents[1]
        os.environ.setdefault("XDG_CACHE_HOME", str(root / ".cache"))
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(root / ".cache" / "paddlex"))
        if models_dir:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import TextDetection, TextRecognition

        def options(name):
            result = {"model_name": name, "device": device, "enable_mkldnn": False, "cpu_threads": 4}
            if models_dir:
                model_dir = Path(models_dir).resolve() / name
                if not model_dir.is_dir():
                    raise ValueError(f"Нет каталога модели {model_dir}")
                result["model_dir"] = str(model_dir)
            return result

        self.detector = TextDetection(**options(DETECTOR))
        self.recognizer = TextRecognition(**options(RECOGNIZER))

    def detect(self, image, settings):
        result = self.detector.predict(image, limit_side_len=1536, limit_type="max", **settings)[0]
        quads = [np.asarray(quad, dtype=np.float32) for quad in result["dt_polys"]]
        return [quads[i] for i in reading_order(quads)]

    def candidates(self, image, quads, variants=2):
        crops = [line_crop(image, quad) for quad in quads]
        if not crops:
            return []
        inputs = list(crops)
        if variants >= 2:
            inputs.extend(contrast_crop(crop) for crop in crops)
        if variants >= 3:
            for crop in crops:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                inputs.append(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))
        results = self.recognizer.predict(inputs, batch_size=12)
        values = [(item["rec_text"].strip(), float(item["rec_score"])) for item in results]
        if len(values) != len(inputs):
            raise RuntimeError("PaddleOCR returned an unexpected number of recognition results.")
        return [[(*values[i + variant * len(crops)], variant) for variant in range(variants)]
                for i in range(len(crops))]

    def read(self, image, profile):
        quads = self.detect(image, profile["detection"])
        model = profile.get("recognition")
        candidates = self.candidates(image, quads, candidate_count(model))
        lines = []
        for quad, choices in zip(quads, candidates):
            text, score, _ = select_candidate(choices, model)
            if text:
                lines.append(Line(text, quad, score))
        return lines


def candidate_count(model):
    return model.get("variants", 2) if model else 1


def select_candidate(choices, model):
    return min(choices[:candidate_count(model)], key=lambda choice: candidate_cost(choice, model))
