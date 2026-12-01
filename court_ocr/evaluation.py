import json
import unicodedata
from collections import Counter
from contextlib import closing
from itertools import islice

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge

from .imaging import bounds, pages, prepare, transform_points
from .layout import LABELS, label_lines
from .legal import levenshtein
from .recognition import BASE_DETECTION, BASE_PROFILE, Line, candidate_count, candidate_features, select_candidate

DETECTOR_GRID = [
    BASE_PROFILE,
    {"preprocess": True, "detection": BASE_DETECTION},
    {"preprocess": True, "detection": {"thresh": .20, "box_thresh": .42, "unclip_ratio": 1.30}},
    {"preprocess": True, "detection": {"thresh": .23, "box_thresh": .49, "unclip_ratio": 1.45}},
    {"preprocess": True, "detection": {"thresh": .32, "box_thresh": .53, "unclip_ratio": 1.25}},
    {"preprocess": False, "detection": {"thresh": .23, "box_thresh": .49, "unclip_ratio": 1.30}},
]


def read_manifest(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_source = {}
    by_file = set()
    for row in rows:
        page = row.get("page", 1)
        if type(page) is not int or page < 1:
            raise ValueError(f"Некорректный номер страницы в разметке {row['file']}: {page}.")
        name, split = row["source_id"], row["split"]
        if by_source.setdefault(name, split) != split:
            raise ValueError(f"Исходный документ {name} попал в разные выборки.")
        key = ((path.parent / row["file"]).resolve(), page)
        if key in by_file:
            raise ValueError(f"Повторяется страница {key}.")
        by_file.add(key)
    return rows


def match_boxes(expected, predicted, threshold=0.5):
    if not expected or not predicted:
        return {}
    scores = np.zeros((len(expected), len(predicted)))
    for i, (a, b, c, d) in enumerate(expected):
        for j, (x, y, z, w) in enumerate(predicted):
            cross = max(0, min(c, z) - max(a, x)) * max(0, min(d, w) - max(b, y))
            union = (c-a) * (d-b) + (z-x) * (w-y) - cross
            scores[i, j] = cross / union if union > 0 else 0
    costs = np.where(scores >= threshold, 1.0 + scores / (scores.size + 1), 0.0)
    gt, pred = linear_sum_assignment(costs, maximize=True)
    return {int(i): int(j) for i, j in zip(gt, pred) if scores[i, j] >= threshold}


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).replace("ё", "е").replace("Ё", "Е").split())


def word_errors(expected, actual):
    return levenshtein(expected.split(), actual.split())


def edit_rate(expected, actual):
    return levenshtein(expected, actual) / max(1, len(expected))


def detect_sample(engine, path, row, profile):
    page = row.get("page", 1)
    with closing(pages(path, row.get("dpi", 240))) as rendered:
        source = next(islice(rendered, page - 1, None), None)
    if source is None:
        raise ValueError(f"В файле {path.name} нет страницы {page}, указанной в разметке.")
    actual_size = list(source.shape[:2][::-1])
    if actual_size != row["size"]:
        raise ValueError(f"Размер страницы {path.name}: {actual_size}, в разметке {row['size']}.")
    image, matrix, _, stamps = prepare(source, profile["preprocess"])
    quads = engine.detect(image, profile["detection"])
    inverse = np.linalg.inv(matrix)
    original = [bounds(transform_points(quad, inverse)) for quad in quads]
    matched = match_boxes([x["bbox"] for x in row["lines"]], original)
    mark_boxes = [bounds(transform_points(box, inverse)) for box in stamps]
    marks = match_boxes([bounds(mark["quad"]) for mark in row.get("marks", [])], mark_boxes)
    return row, image, quads, matched, (len(marks), len(mark_boxes), len(row.get("marks", [])))


def detection_metrics(detected):
    tp = sum(len(item[3]) for item in detected)
    predicted = sum(len(item[2]) for item in detected)
    expected = sum(len(item[0]["lines"]) for item in detected)
    return prf(tp, predicted, expected)


def prf(tp, predicted, expected):
    precision = tp / predicted if predicted else 0.0
    recall = tp / expected if expected else 0.0
    f1 = 2 * tp / (predicted + expected) if predicted + expected else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "matched": tp,
            "predicted": predicted, "expected": expected}


def recognize(engine, detected, variants):
    row, image, quads, matched, marks = detected
    candidates = engine.candidates(image, quads, variants)
    return row, list(image.shape[:2][::-1]), quads, matched, candidates, marks


def fit_ranker(samples):
    features, targets = [], []
    for row, _, _, matches, candidates, _ in samples:
        for gt, pred in matches.items():
            expected = normalize(row["lines"][gt]["text"])
            for text, confidence, variant in candidates[pred]:
                features.append(candidate_features(text, confidence, variant))
                targets.append(edit_rate(expected, normalize(text)))
    if not features:
        raise ValueError("Обучение невозможно: нет совпавших строк детектора и разметки.")
    fitted = Ridge(alpha=0.25).fit(features, targets)
    return {"weights": fitted.coef_.tolist(), "intercept": float(fitted.intercept_), "training_pairs": len(features)}


def score(samples, ranker):
    chars, words, char_err, word_err, matched_char_err, matched_chars = (0,) * 6
    true_labels, predicted_labels, right_labels = Counter(), Counter(), Counter()
    detected = []
    mark_tp, mark_predicted, mark_expected = 0, 0, 0
    for row, size, quads, matches, candidates, marks in samples:
        detected.append((row, size, quads, matches))
        mark_tp += marks[0]
        mark_predicted += marks[1]
        mark_expected += marks[2]
        selected = [select_candidate(choices, ranker) for choices in candidates]
        lines = [Line(text, quad, confidence) for (text, confidence, _), quad in zip(selected, quads)]
        nonempty = {i: line for i, line in enumerate(lines) if line.text}
        labels, _ = label_lines(list(nonempty.values()), size, row.get("initial_section", "header"),
                                page=row.get("page", 1))
        labels_by_index = dict(zip(nonempty, labels))
        true_labels.update(item["label"] for item in row["lines"])
        predicted_labels.update(labels)
        for i, item in enumerate(row["lines"]):
            expected = normalize(item["text"])
            chars += len(expected)
            words += len(expected.split())
            actual = normalize(lines[matches[i]].text) if i in matches else ""
            error = levenshtein(expected, actual)
            char_err += error
            word_err += word_errors(expected, actual)
            if i in matches:
                matched_chars += len(expected)
                matched_char_err += error
                if labels_by_index.get(matches[i]) == item["label"]:
                    right_labels[item["label"]] += 1
        for i in set(range(len(lines))) - set(matches.values()):
            extra = normalize(lines[i].text)
            char_err += len(extra)
            word_err += len(extra.split())
    detected_metrics = detection_metrics(detected)
    layout = {label: prf(right_labels[label], predicted_labels[label], true_labels[label])
              for label in LABELS}
    supported_f1 = [layout[label]["f1"] for label in true_labels]
    return {"detector": detected_metrics,
            "cer": char_err / max(1, chars),
            "wer": word_err / max(1, words),
            "cer_matched": matched_char_err / max(1, matched_chars),
            "reference_characters": chars,
            "reference_words": words,
            "layout": layout,
            "layout_macro_f1": float(np.mean([v["f1"] for v in layout.values()])),
            "layout_macro_f1_present": float(np.mean(supported_f1)) if supported_f1 else None,
            "stamps": prf(mark_tp, mark_predicted, mark_expected),
            "pages": len(samples)}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def recognition_metric(metrics):
    return metrics["cer"], metrics["wer"], -metrics["layout_macro_f1"]


def run_training(engine, manifest, output):
    rows = read_manifest(manifest)
    splits = {key: [row for row in rows if row["split"] == key] for key in ("train", "validation", "test")}
    if not all(splits.values()):
        raise ValueError("Нужны непустые выборки train, validation и test.")

    def detect(profile, split):
        return [detect_sample(engine, manifest.parent / row["file"], row, profile) for row in splits[split]]

    trials = []
    for profile in DETECTOR_GRID:
        validation = detect(profile, "validation")
        metrics = detection_metrics(validation)
        trials.append((profile, validation, metrics))
        print(f"Детекция на validation: {metrics['f1']:.3f} {profile}", flush=True)
    best_f1 = max(detection["f1"] for _, _, detection in trials)
    finalists = []
    for profile, validation, detection in trials:
        if detection["f1"] == best_f1:
            samples = [recognize(engine, found, 1) for found in validation]
            metrics = score(samples, None)
            detection["recognition"] = {name: metrics[name] for name in ("cer", "wer", "layout_macro_f1")}
            finalists.append((profile, validation, detection))
    selected, validation, _ = min(finalists, key=lambda trial: recognition_metric(trial[2]["recognition"]))

    print("Подготовка вариантов OCR для обучения.", flush=True)
    train_samples = [recognize(engine, found, 3) for found in detect(selected, "train")]
    validation_samples = [recognize(engine, found, 3) for found in validation]
    ranker = fit_ranker(train_samples)
    print(f"Кандидатов для обучения: {ranker['training_pairs']}", flush=True)
    options = [None, *({**ranker, "variants": variants, "mix": mix}
                       for variants in (2, 3) for mix in (0.0, 0.25, 0.5, 0.75, 1.0))]
    scored = [(option, score(validation_samples, option)) for option in options]
    chosen, _ = min(scored, key=lambda pair: recognition_metric(pair[1]))
    ranker_trials = [{"variants": candidate_count(option), "mix": option["mix"] if option else None,
                      **{name: metrics[name] for name in ("cer", "wer", "layout_macro_f1")}}
                     for option, metrics in scored]
    tuned = {**selected, "recognition": chosen}

    variants = {"baseline": BASE_PROFILE,
                "preprocessing_only": {"preprocess": True, "detection": BASE_DETECTION},
                "detector_selected": selected, "tuned": tuned}
    evaluated = {}
    cached = {}
    for key, profile in variants.items():
        detection_key = (profile["preprocess"], tuple(profile["detection"].items()))
        if detection_key not in cached:
            count = candidate_count(chosen) if detection_key == (
                tuned["preprocess"], tuple(tuned["detection"].items())
            ) else 1
            cached[detection_key] = [recognize(engine, found, count) for found in detect(profile, "test")]
        samples = cached[detection_key]
        evaluated[key] = score(samples, profile.get("recognition"))
        evaluated[key]["by_defect"] = {
            defect: {metric: result[metric] for metric in ("pages", "cer", "wer", "layout_macro_f1")}
            for defect in sorted({sample[0]["defect"] for sample in samples})
            if (result := score([sample for sample in samples if sample[0]["defect"] == defect],
                                profile.get("recognition")))
        }
        print(f"Тест {key}: CER {evaluated[key]['cer']:.3f}, F1 блоков {evaluated[key]['layout_macro_f1']:.3f}", flush=True)
    write_json(output / "profile.json", tuned)
    write_json(output / "ranker.json", ranker)
    write_json(output / "metrics.json", {
        "splits": {split: {"pages": len(items), "sources": len({item["source_id"] for item in items}),
                            "origins": dict(Counter(item["origin"] for item in items))}
                   for split, items in splits.items()},
        "detector_trials": [{"profile": p, "validation": m} for p, _, m in trials],
        "ranker_trials": ranker_trials, "selected": tuned, "test": evaluated,
    })


def run_external(engine, manifest, profile, output):
    rows = read_manifest(manifest)
    detected = [detect_sample(engine, manifest.parent / row["file"], row, profile) for row in rows]
    samples = [recognize(engine, found, candidate_count(profile.get("recognition"))) for found in detected]
    result = score(samples, profile.get("recognition"))
    result["by_origin"] = {
        origin: score([sample for sample in samples if sample[0]["origin"] == origin], profile.get("recognition"))
        for origin in sorted({row["origin"] for row in rows})
    }
    result["by_source"] = {
        source: score([sample for sample in samples if sample[0]["source_id"] == source], profile.get("recognition"))
        for source in sorted({row["source_id"] for row in rows})
    }
    write_json(output, result)
