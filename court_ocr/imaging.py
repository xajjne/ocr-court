from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import pypdfium2
from PIL import Image, ImageOps, ImageSequence


def pages(path: Path, dpi: int, *, with_pdf_page=False):
    """Возвращает растр BGR, при запросе вместе с открытой страницей PDF."""
    max_side = 3200
    if path.suffix.lower() == ".pdf":
        with closing(pypdfium2.PdfDocument(path)) as pdf:
            for index in range(len(pdf)):
                with closing(pdf[index]) as page:
                    scale = min(dpi / 72, max_side / max(page.get_size()))
                    with closing(page.render(scale=scale, fill_color=(255, 255, 255, 255))) as bitmap:
                        image = cv2.cvtColor(np.asarray(bitmap.to_pil().convert("RGB")), cv2.COLOR_RGB2BGR)
                        yield (image, page) if with_pdf_page else image
        return
    with Image.open(path) as document:
        for frame in ImageSequence.Iterator(document):
            image = ImageOps.exif_transpose(frame).convert("RGBA")
            image.thumbnail((max_side, max_side))
            white = Image.new("RGBA", image.size, "white")
            white.alpha_composite(image)
            image = cv2.cvtColor(np.asarray(white.convert("RGB")), cv2.COLOR_RGB2BGR)
            yield (image, None) if with_pdf_page else image


def order_quad(points):
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    columns = points[np.argsort(points[:, 0])]
    left = columns[:2][np.argsort(columns[:2, 1])]
    right = columns[2:][np.argsort(columns[2:, 1])]
    return np.asarray([left[0], right[0], right[1], left[1]], dtype=np.float32)


def transform_points(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float32).reshape(1, -1, 2), matrix)[0]


def bounds(points):
    low = np.floor(np.min(points, axis=0)).astype(int)
    high = np.ceil(np.max(points, axis=0)).astype(int)
    return [int(x) for x in [*low, *high]]


def page_rectify(image):
    height, width = image.shape[:2]
    scale = min(1.0, 900 / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(cv2.GaussianBlur(gray, (9, 9), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    identity = np.eye(3)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        area = cv2.contourArea(contour) / mask.size
        if not 0.42 < area < 0.95:
            continue
        polygon = cv2.approxPolyDP(contour, 0.021 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        quad = order_quad(polygon) / scale
        tl, tr, br, bl = quad
        out_w = round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        out_h = round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
        if min(out_h, out_w) < 200:
            continue
        target = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
        matrix = cv2.getPerspectiveTransform(quad, target)
        return cv2.warpPerspective(image, matrix, (out_w, out_h), borderValue=(255, 255, 255)), matrix, True
    return image, identity, False


def deskew(image):
    height, width = image.shape[:2]
    scale = min(1.0, 1100 / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 16)
    sh, sw = mask.shape
    interior = np.zeros_like(mask)
    interior[sh // 12 : sh * 11 // 12, sw // 12 : sw * 11 // 12] = mask[
        sh // 12 : sh * 11 // 12, sw // 12 : sw * 11 // 12
    ]
    joined = cv2.dilate(interior, np.ones((1, 12), np.uint8))
    lines = cv2.HoughLinesP(joined, 1, np.pi / 360, 32, minLineLength=max(35, sw // 7), maxLineGap=12)
    angles = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0, :]:
            angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if abs(angle) <= 15:
                angles.append(angle)
    angle = float(np.median(angles)) if len(angles) >= 5 else 0.0
    if abs(angle) < 0.35:
        return image, np.eye(3), 0.0
    affine = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    fixed = cv2.warpAffine(image, affine, (width, height), borderValue=(255, 255, 255))
    return fixed, np.vstack([affine, [0, 0, 1]]), round(angle, 2)


def ink_masks(image):
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    colored = ((hue <= 12) | (hue >= 165) | ((hue >= 85) & (hue <= 155))) & (value >= 85)
    return tuple(np.uint8(colored & (saturation >= threshold)) * 255 for threshold in (30, 55))


def stamp_boxes(mask):
    height, width = mask.shape
    kernel_size = max(5, width // 70)
    grouped = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)))
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        density = cv2.countNonZero(mask[y : y + h, x : x + w]) / (w * h)
        if width * 0.035 <= w <= width * 0.50 and height * 0.024 <= h <= height * 0.30 and density >= 0.018:
            boxes.append([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])
    return sorted(boxes, key=lambda box: (box[0][1], box[0][0]))


def prepare(image, enabled=True):
    if not enabled:
        possible_ink, _ = ink_masks(image)
        stamps = stamp_boxes(possible_ink)
        return image, np.eye(3), {"perspective": False, "rotation_deg": 0.0,
                                 "color_candidates": len(stamps)}, stamps
    rectified, perspective, changed = page_rectify(image)
    rotated, rotate, angle = deskew(rectified)
    possible_ink, strong_ink = ink_masks(rotated)
    stamps = stamp_boxes(possible_ink)
    gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
    gray = cv2.inpaint(gray, strong_ink, 3, cv2.INPAINT_TELEA) if np.any(strong_ink) else gray
    background = cv2.GaussianBlur(gray, (0, 0), max(8, gray.shape[1] / 75))
    gray = cv2.divide(gray, np.maximum(background, 1), scale=248)
    gray = cv2.medianBlur(gray, 3)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), rotate @ perspective, {
        "perspective": changed, "rotation_deg": angle, "color_candidates": len(stamps),
    }, stamps


def line_crop(image, quad):
    tl, tr, br, bl = order_quad(quad)
    width = max(2, round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = max(2, round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    src = np.float32([tl, tr, br, bl])
    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    affine = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(image, affine, (width, height), borderValue=(255, 255, 255))
    pad = max(2, height // 10)
    return cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def contrast_crop(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 3)).apply(gray)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.1)
    sharpened = cv2.addWeighted(gray, 1.8, blur, -0.8, 0)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
