import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .imaging import bounds, transform_points

SIZE = (880, 1240)
DEFECTS = ("clean", "skew", "photo", "matrix", "fold", "stamp")
SAMPLES = {
    "train": [
        ("ПРИГОВОР", "УСТАНОВИЛ", "ПРИГОВОРИЛ", "158", "316",
         "Подсудимый в вечернее время тайно забрал чужое имущество.",
         "Суд исследовал протокол осмотра и показания потерпевшего.",
         "Признать подсудимого виновным и назначить обязательные работы."),
        ("ПОСТАНОВЛЕНИЕ", "УСТАНОВИЛА", "ПОСТАНОВИЛА", "76", "25",
         "Потерпевший заявил о примирении сторон и возмещении вреда.",
         "Заявление добровольно поддержано участниками судебного заседания.",
         "Прекратить уголовное дело в связи с примирением сторон."),
        ("ПРИГОВОР", "УСТАНОВИЛ", "ПРИГОВОРИЛ", "159", "302",
         "Орган расследования указал на обман при получении денежных средств.",
         "Доводы защиты проверены при допросе свидетелей и изучении материалов.",
         "Назначить наказание с учетом обстоятельств, установленных судом."),
    ],
    "validation": [
        ("ПОСТАНОВЛЕНИЕ", "УСТАНОВИЛА", "ПОСТАНОВИЛА", "264.1", "389.4",
         "Обвиняемая подтвердила обстоятельства, изложенные в обвинении.",
         "Сведения о личности исследованы в открытом судебном заседании.",
         "Оставить заявленное ходатайство без удовлетворения."),
        ("ПРИГОВОР", "УСТАНОВИЛ", "ПРИГОВОРИЛ", "161", "307",
         "Свидетель сообщил о событиях, произошедших у входа в здание.",
         "Заключение эксперта сопоставлено с письменными доказательствами.",
         "Разъяснить порядок и срок подачи апелляционной жалобы."),
    ],
    "test": [
        ("ОПРЕДЕЛЕНИЕ", "УСТАНОВИЛА", "ОПРЕДЕЛИЛА", "290", "401.14",
         "Коллегия проверила доводы кассационного представления прокурора.",
         "Выводы суда сопоставлены с фактическими обстоятельствами дела.",
         "Отменить судебный акт и направить дело на новое рассмотрение."),
        ("ПРИГОВОР", "УСТАНОВИЛ", "ПРИГОВОРИЛ", "111", "308",
         "В заседании оглашены показания очевидца и заключение специалиста.",
         "Суд проверил относимость и допустимость представленных материалов.",
         "Признать подсудимого виновным в совершении указанного преступления."),
        ("ПОСТАНОВЛЕНИЕ", "УСТАНОВИЛ", "ПОСТАНОВИЛ", "228", "125",
         "В суд поступила жалоба на решение следователя по уголовному делу.",
         "При проверке жалобы исследованы приложенные к обращению документы.",
         "Отказать в удовлетворении жалобы, разъяснить право обжалования."),
    ],
}
VARIANTS = {"train": (0, 1, 2, 3), "validation": (1, 2, 3), "test": (0, 1, 2, 3)}
ADDENDA = {
    "train": ("С участием государственного обвинителя и защитника.",
              "При рассмотрении дела заслушаны объяснения сторон.",
              "Приговор может быть обжалован в установленном порядке."),
    "validation": ("В присутствии секретаря судебного заседания.",
                   "Заявленные возражения приобщены к материалам.",
                   "Копию постановления направить участникам производства."),
    "test": ("В открытом заседании при ведении протокола.",
             "Обстоятельства проверены в пределах поданного обращения.",
             "Решение вступает в силу в порядке, установленном законом."),
}


def fonts(courier, font_dir=None):
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    dirs = [Path(font_dir)] if font_dir else [
        windows, Path("/usr/share/fonts/truetype/liberation2"),
        Path("/usr/share/fonts/truetype/liberation"), Path("/usr/share/fonts/truetype/dejavu"),
    ]
    names = [("cour.ttf", "courbd.ttf"), ("LiberationMono-Regular.ttf", "LiberationMono-Bold.ttf"),
             ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf")] if courier else [
        ("times.ttf", "timesbd.ttf"), ("LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf"),
        ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf"),
    ]
    for folder in dirs:
        for regular, bold in names:
            if (folder / regular).is_file() and (folder / bold).is_file():
                return folder / regular, folder / bold
    raise ValueError("Не найдены шрифты с кириллицей. Укажите --font-dir.")


def render(sample, split, source_id, rng, defect, font_dir):
    kind, reasoning, ruling, article, procedure, facts, evidence, outcome = sample
    add_intro, add_facts, add_ruling = ADDENDA[split]
    width, height = SIZE
    regular, bold = fonts(defect == "matrix", font_dir)
    font = ImageFont.truetype(str(regular), 24)
    heading = ImageFont.truetype(str(bold), 26)
    spacing = int(rng.integers(33, 40))
    image = Image.new("RGB", SIZE, (250, 248, 243))
    draw = ImageDraw.Draw(image)
    lines = []
    y = 105 + int(rng.integers(-12, 15))

    def add(text, label, center=False, strong=False):
        nonlocal y
        use_font = heading if strong else font
        chunks = []
        words = []
        for word in text.split():
            if words and draw.textlength(" ".join([*words, word]), font=use_font) > width - 155:
                chunks.append(" ".join(words))
                words = []
            words.append(word)
        if words:
            chunks.append(" ".join(words))
        for chunk in chunks:
            x = round((width - draw.textlength(chunk, font=use_font)) / 2) if center else 75
            draw.text((x, y), chunk, font=use_font, fill=(27, 26, 28))
            left, top, right, bottom = draw.textbbox((x, y), chunk, font=use_font)
            lines.append({"text": chunk, "label": label,
                          "quad": [[left, top], [right, top], [right, bottom], [left, bottom]]})
            y += spacing

    add("Учебный районный суд", "header", True, True)
    add(f"Дело № 1-{source_id}/2025", "header", True)
    add(kind, "header", True, True)
    if kind == "ПРИГОВОР":
        add("Именем Российской Федерации", "header", True)
    add(f"г. Примерный     {int(rng.integers(1, 29))} октября 2025 г.", "header", True)
    y += 34
    add("Председательствующий судья рассмотрел уголовное дело.", "introduction")
    add(add_intro, "introduction")
    add(f"Обвинение предъявлено по ч. 1 ст. {article} УК РФ.", "introduction")
    y += 31
    add(reasoning + ":", "reasoning", True, True)
    add(facts, "reasoning")
    add(evidence, "reasoning")
    add(add_facts, "reasoning")
    add(f"Процессуальный порядок предусмотрен ст. {procedure} УПК РФ.", "reasoning")
    y += 35
    add(ruling + ":", "ruling", True, True)
    add(outcome, "ruling")
    add(add_ruling, "ruling")
    y += 31
    add("Судья", "signature_stamp")
    marks = []
    if defect in {"stamp", "photo", "fold"}:
        x0, y0, x1, y1 = width - 236, y - 50, width - 84, y + 94
        ink = (42, 83, 165) if defect != "fold" else (175, 50, 73)
        draw.ellipse((x0, y0, x1, y1), outline=ink, width=4)
        draw.ellipse((x0 + 9, y0 + 9, x1 - 9, y1 - 9), outline=ink, width=2)
        draw.line([(x0 + 24, y0 + 91), (x0 + 102, y0 + 49), (x1 - 27, y0 + 80)], fill=ink, width=4)
        marks.append({"label": "signature_stamp", "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]})
    return np.asarray(image).copy(), lines, marks


def degrade(rgb, defect, rng):
    height, width = rgb.shape[:2]
    matrix = np.eye(3)
    if defect in {"skew", "matrix", "fold", "stamp"}:
        angle = float(rng.uniform(3.0, 8.0) * rng.choice([-1, 1]))
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 0.93)
        rgb = cv2.warpAffine(rgb, transform, (width, height), borderValue=(250, 248, 243))
        matrix = np.vstack([transform, [0, 0, 1]])
    if defect == "photo":
        src = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
        dst = np.float32([[68, 43], [width-52, 124], [width-31, height-61], [38, height-29]])
        matrix = cv2.getPerspectiveTransform(src, dst)
        rgb = cv2.warpPerspective(rgb, matrix, (width, height), borderValue=(59, 57, 54))
    if defect == "matrix":
        dark = 255.0 - rgb.astype(np.float32)
        grid = np.ones((height, width), dtype=np.float32)
        grid[::3, ::3] = 0.25
        grid[1::3, 1::3] = 0.6
        rgb = np.clip(249 - dark * grid[:, :, None] * 0.59, 0, 255).astype("uint8")
        rgb = cv2.GaussianBlur(rgb, (5, 5), 0.95)
    elif defect != "clean":
        rgb = cv2.GaussianBlur(rgb, (3, 3), 0.55)
    if defect in {"fold", "photo"}:
        yy, xx = np.indices((height, width))
        fold = 0.82 + 0.17 * np.linspace(0, 1, width)
        fold = fold[None, :] - 0.13 * np.exp(-((yy - (.52 * height + .12 * xx)) / 9) ** 2)
        rgb = (rgb.astype(np.float32) * fold[:, :, None]).astype("uint8")
    if defect != "clean":
        noise = rng.normal(0, 3.2, (height, width, 1))
        rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype("uint8")
    return rgb, matrix


def generate(destination, font_dir=None):
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    for split, samples in SAMPLES.items():
        for number, sample in enumerate(samples):
            source_id = {"train": 100, "validation": 210, "test": 350}[split] + number
            for variant in VARIANTS[split]:
                defect = DEFECTS[(number * 3 + variant + {"train": 0, "validation": 1, "test": 2}[split]) % len(DEFECTS)]
                path = Path("images") / f"{source_id}-{variant}-{defect}.jpg"
                rng = np.random.default_rng(2000 + source_id * 7 + variant)
                rgb, lines, marks = render(sample, split, source_id, rng, defect, font_dir)
                rgb, matrix = degrade(rgb, defect, rng)
                for item in lines + marks:
                    points = transform_points(item["quad"], matrix)
                    item["quad"] = np.round(points, 1).tolist()
                    item["bbox"] = bounds(points)
                (destination / path.parent).mkdir(exist_ok=True)
                Image.fromarray(rgb).save(destination / path, quality=80 if defect != "clean" else 94)
                manifest.append({
                    "file": path.as_posix(), "source_id": str(source_id), "origin": "synthetic",
                    "split": split, "defect": defect, "size": list(SIZE), "lines": lines, "marks": marks,
                })
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
