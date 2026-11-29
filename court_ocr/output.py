import json
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from .imaging import bounds, pages, prepare, transform_points
from .layout import LABELS, label_lines
from .legal import YEAR_WITH_MISREAD_SUFFIX, citations, normalize_form_fields, normalize_pdf_year, term_suggestions

COLORS = {"header": (192, 93, 23), "introduction": (80, 147, 14),
          "reasoning": (28, 128, 186), "ruling": (144, 80, 151),
          "signature_stamp": (55, 50, 202)}


def geometry(points, to_source, width, height):
    quad = transform_points(points, to_source)
    quad = np.clip(quad, [0, 0], [width - 1, height - 1])
    return {"polygon": np.round(quad, 2).tolist(), "bbox": bounds(quad)}


def restore_year_suffix(text, box, pdf_page, width, height):
    match = YEAR_WITH_MISREAD_SUFFIX.fullmatch(text)
    if not match or pdf_page is None or pdf_page.get_rotation():
        return text
    left, bottom, right, top = pdf_page.get_bbox()
    sx = (right - left) / width
    sy = (top - bottom) / height
    x0, y0, x1, y1 = box
    if x0 >= x1 or y0 >= y1:
        return text
    with closing(pdf_page.get_textpage()) as layer:
        original = layer.get_text_bounded(left + x0 * sx, top - y1 * sy,
                                          left + x1 * sx, top - y0 * sy)
    return normalize_pdf_year(match["year"], original) or text


def group_blocks(items):
    blocks = []
    for line in items:
        label = line["label"]
        if not blocks or blocks[-1]["label"] != label:
            blocks.append({"label": label, "title": LABELS[label], "line_ids": [],
                           "bbox": line["bbox"].copy(), "text": ""})
        block = blocks[-1]
        x0, y0, x1, y1 = block["bbox"]
        a, b, c, d = line["bbox"]
        block["bbox"] = [min(x0, a), min(y0, b), max(x1, c), max(y1, d)]
        block["line_ids"].append(line["id"])
        block["text"] += ("\n" if block["text"] else "") + line["text"]
    return blocks


def save_image(image, path):
    ok, content = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Не удалось закодировать изображение {path}.")
    path.write_bytes(content.tobytes())


def visualize(image, page, directory):
    view = image.copy()
    thickness = max(1, image.shape[1] // 950)
    for line in page["lines"] + page["marks"]:
        poly = np.rint(line["polygon"]).astype(np.int32)
        cv2.polylines(view, [poly], True, COLORS[line["label"]], thickness, cv2.LINE_AA)
    save_image(view, directory / f"page-{page['number']:03}-layout.png")


def process(path, engine, profile, dpi, debug=None):
    output = {"source": path.name, "schema_version": 1, "pages": [], "references": [], "warnings": []}
    state = "header"
    if debug:
        debug.mkdir(parents=True, exist_ok=True)
    with closing(pages(path, dpi, with_pdf_page=True)) as rendered:
        for index, (source, pdf_page) in enumerate(rendered, start=1):
            height, width = source.shape[:2]
            image, matrix, prep, stamps = prepare(source, profile["preprocess"])
            inverse = np.linalg.inv(matrix)
            lines = engine.read(image, profile)
            labels, state = label_lines(lines, image.shape[:2][::-1], state, page=index)
            items = []
            for line_id, (line, label) in enumerate(zip(lines, labels), start=1):
                position = geometry(line.quad, inverse, width, height)
                text = normalize_form_fields(line.text)
                text = restore_year_suffix(text, position["bbox"], pdf_page, width, height)
                items.append({
                    "id": line_id, "label": label, "text": text, "confidence": round(line.confidence, 4),
                    **({"raw_text": line.text} if text != line.text else {}),
                    "review": line.confidence < 0.84,
                    **position,
                    "term_suggestions": list(term_suggestions(text, line.confidence)),
                })
            page = {"number": index, "width": width, "height": height, "preprocessing": prep,
                    "lines": items, "blocks": group_blocks(items),
                    "marks": [{"label": "signature_stamp", "kind": "colored_ink", "review": True,
                               **geometry(points, inverse, width, height)} for points in stamps]}
            text = "\n".join(item["text"] for item in items)
            for ref in citations(text):
                start, end = ref.pop("span")
                offset = 0
                ids = []
                for item in items:
                    next_offset = offset + len(item["text"])
                    if offset < end and next_offset > start:
                        ids.append(item["id"])
                    offset = next_offset + 1
                output["references"].append({"page": index, "line_ids": ids, **ref})
            if not items:
                output["warnings"].append(f"Страница {index}: текст не распознан.")
            output["pages"].append(page)
            if debug:
                save_image(image, debug / f"page-{index:03}-normalized.png")
                visualize(source, page, debug)
    output["text"] = "\n\n".join("\n".join(line["text"] for line in page["lines"]) for page in output["pages"])
    if not output["pages"]:
        output["warnings"].append("Документ не содержит страниц.")
    return output


def export(result, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "document.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (directory / "document.txt").write_text(result["text"] + "\n", encoding="utf-8")
