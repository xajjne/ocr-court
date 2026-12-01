import re

from .legal import levenshtein

LABELS = {
    "header": "Шапка суда",
    "introduction": "Вводная часть",
    "reasoning": "Описательно-мотивировочная часть",
    "ruling": "Резолютивная часть",
    "signature_stamp": "Подписи и штампы",
}
MARKERS = {
    "reasoning": ("установил", "установила", "установлено", "описательномотивировочнаячасть"),
    "ruling": ("приговорил", "приговорила", "постановил", "постановила", "решил", "решила",
               "определил", "определила", "резолютивнаячасть"),
}
INTRO = re.compile(r"\b(?:в\s+составе|рассмотр(?:ев|ел[аи]?)|председательствующ\w+|при\s+секретаре)\b", re.I)
HEADER = re.compile(
    r"^(?:(?:дело|материал)\s*[№n]|именем\s+российской|российской\s+федерации|"
    r"(?:г\.|город)\s|(?:\d{1,2}\s+\S+\s+\d{4}|\d{1,2}[.]\d{1,2}[.]\d{4})\b|"
    r"(?:[а-яё-]+\s+){1,6}суд(?:а|ебного\s+участка)?(?:\s|$))", re.I,
)
SIGNATURE = re.compile(
    r"^(?:копия\s+верна|подпись(?:\s|$)|секретарь(?:\s|$)|(?:мировой|федеральный)\s+судья\b|"
    r"(?:председательствующий|судья|судьи)(?:\s+\S.{0,45})?$|м\s*\.\s*п\s*\.?$)", re.I
)
PRESIDING_JUDGE = "председательствующий"
RULING_START = re.compile(
    r"^(?:признать|назначить|отменить|оставить|удовлетворить|отказать|прекратить|"
    r"взыскать|меру\s+пресечения|освободить)\b", re.I
)


def letters(text):
    return re.sub(r"[^а-яё]", "", text.lower())


def marker(text, choices):
    key = letters(text.strip())
    if not key or len(text.split()) > 18:
        return False
    if key in choices:
        return True
    if not (text.rstrip().endswith(":") or text == text.upper()):
        return False
    return any(len(word) >= 7 and abs(len(key) - len(word)) <= 1
               and levenshtein(key, word) <= 1 for word in choices)


def signature_line(text):
    if SIGNATURE.search(text):
        return True
    word = text.rstrip(":.").lower()
    return (word.isalpha() and abs(len(word) - len(PRESIDING_JUDGE)) <= 1
            and levenshtein(word, PRESIDING_JUDGE) <= 1)


def label_lines(lines, image_size, previous="header", page=1):
    _, height = image_size
    labels = []
    state = previous
    for index, line in enumerate(lines):
        text = line.text.strip()
        y = line.box[1] / max(1, height)
        # Номера страниц и повторная шапка не переключают текущий раздел.
        if re.fullmatch(r"(?:стр\.?\s*)?(?:[-–]\s*)?\d{1,3}(?:\s*[-–])?", text, re.I) and (y < .1 or y > .9):
            labels.append("header")
            continue
        if page > 1 and index < 4 and y < .18 and HEADER.search(text) and not INTRO.search(text):
            labels.append("header")
            continue
        if (state in {"ruling", "signature_stamp"} or y > .65) and signature_line(text):
            state = "signature_stamp"
        elif marker(text, MARKERS["ruling"]):
            state = "ruling"
        elif state in {"header", "introduction"} and marker(text, MARKERS["reasoning"]):
            state = "reasoning"
        elif state == "reasoning" and RULING_START.search(text) and (y >= .68 or text.endswith(".")):
            state = "ruling"
        elif state == "header" and INTRO.search(text):
            state = "introduction"
        elif state == "header" and y > .26 and len(text.split()) >= 4 and not HEADER.search(text):
            state = "introduction"
        labels.append(state)
    return labels, state
