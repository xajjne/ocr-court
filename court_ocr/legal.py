import json
import re
from functools import lru_cache
from pathlib import Path

from .recognition import TERMS

RESOURCES = Path(__file__).parent / "resources"
ARTICLES = json.loads((RESOURCES / "articles.json").read_text(encoding="utf-8"))
NUMERIC_LOOKALIKES = str.maketrans({"З": "3", "з": "3", "О": "0", "о": "0", "O": "0",
                                   "o": "0", "I": "1", "l": "1", "S": "5", "Б": "6", ",": "."})
NUM = r"[0-9ЗзОоOoIlSБ]{1,4}(?:\s*\.\s*[0-9ЗзОоOoIlSБ]{1,3}){0,2}"
SEPARATOR = r"\s*(?:[,;]|и|[-–—])\s*"
ARTICLE_PREFIX = rf"(?:ч\.\s*{NUM}\s*)?ст(?:\.\s*ст)?\.\s*"
CODE = (r"(?:У\s*П\s*К|У\s*К)(?:\s*Р\s*Ф)?"
        r"|Уголовно[-– ]процессуальн\w*\s+кодекс\w*(?:\s+(?:Российской\s+Федерации|РФ))?"
        r"|Уголовн\w*\s+кодекс\w*(?:\s+(?:Российской\s+Федерации|РФ))?")
CITATION = re.compile(
    rf"(?<![а-яё])(?:ст(?:\.\s*ст)?\.|стать(?:я|и|е|ю|ёй|ей|ями|ям|ях))\s*"
    rf"(?P<numbers>{NUM}(?:{SEPARATOR}(?:{ARTICLE_PREFIX})?{NUM})*)\s*(?P<code>{CODE})(?![а-яё])",
    re.IGNORECASE,
)
TOKEN = re.compile(r"[а-яёa-z]{6,}", re.IGNORECASE)
CYRILLIC = str.maketrans("aeopcyxkmtbh", "аеорсухкмтвн")
ARTICLE_NUMBER = re.compile(rf"(?:{ARTICLE_PREFIX})?(?P<number>{NUM})", re.IGNORECASE)
CASE_NUMBER_MARK = re.compile(
    r"(\b(?i:дел[оуае]|материал(?:а|у|е)?|производств[оауе])[ \t]+)"
    r"N[oоº°]?\.?(?=[ \t]*(?:[0-9_/–—-]|$))"
)
NAME_FIELD = r"[ФΦ][ \t]*\.[ \t]*[ИНH][ \t]*\.[ \t]*[ОOΟ0][ \t]*\.?"
PARENTHESIZED_NAME_FIELD = re.compile(rf"\([ \t]*{NAME_FIELD}[ \t]*\)")
STANDALONE_NAME_FIELD = re.compile(rf"{NAME_FIELD}")
YEAR_WITH_MISREAD_SUFFIX = re.compile(r"[_\t ]*(?P<year>(?:19|20)(?:[0-9]{2})?)[_\t ]*2[ \t]*\.")
TERMS_BY_LENGTH = {length: tuple(sorted(t for t in TERMS if len(t) == length))
                   for length in set(map(len, TERMS))}


def normalize_form_fields(text):
    text = CASE_NUMBER_MARK.sub(r"\g<1>№", text)
    if STANDALONE_NAME_FIELD.fullmatch(text):
        return "Ф.И.О."
    return PARENTHESIZED_NAME_FIELD.sub("(Ф.И.О.)", text)


def normalize_pdf_year(year, layer_text):
    """Восстанавливает сокращение года по тексту в той же области PDF."""
    if re.fullmatch(rf"{year}[ \t]*[гГ]\.", layer_text.strip()):
        return f"{year} г."
    return None


def levenshtein(left, right):
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        row = [i]
        for j, char_right in enumerate(right, start=1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (char_left != char_right)))
        previous = row
    return previous[-1]


@lru_cache(maxsize=2048)
def term_match(token):
    normalized = token.lower().translate(CYRILLIC)
    if normalized in TERMS:
        return normalized if token != normalized else None
    if not re.search(r"[а-яё]", normalized) or len(normalized) < 7:
        return None
    choices = [term for length in range(len(normalized) - 1, len(normalized) + 2)
               for term in TERMS_BY_LENGTH.get(length, ())
               if term[0] == normalized[0] and levenshtein(normalized, term) == 1]
    return choices[0] if len(choices) == 1 else None


def term_suggestions(text, confidence):
    for match in TOKEN.finditer(text):
        token = match.group()
        if token.isupper() or token.istitle() or token.lower() in TERMS:
            continue
        candidate = term_match(token)
        mixed = bool(re.search(r"[a-z]", token)) and bool(re.search(r"[а-яё]", token))
        if candidate and (confidence < 0.94 or mixed):
            yield {"raw": token, "suggested": candidate, "span": list(match.span()),
                   "distance": levenshtein(token, candidate)}


def check_number(raw, code):
    compact = re.sub(r"\s+", "", raw)
    normalized = compact.translate(NUMERIC_LOOKALIKES)
    available = ARTICLES[code]
    if compact in available:
        return {"raw": raw, "status": "listed", "suggestions": []}
    if compact != normalized and normalized in available:
        return {"raw": raw, "status": "ocr_confusion", "suggestions": [
            {"number": normalized, "distance": levenshtein(compact, normalized)}]}
    suggestions = []
    for number in available:
        if abs(len(number) - len(normalized)) > 1:
            continue
        distance = levenshtein(normalized, number)
        if distance == 1:
            suggestions.append({"number": number, "distance": levenshtein(compact, number)})
    suggestions.sort(key=lambda item: (item["distance"], len(item["number"]), item["number"]))
    return {"raw": raw, "status": "review", "suggestions": suggestions[:8],
            "total_candidates": len(suggestions)}


def citations(text):
    for match in CITATION.finditer(text):
        code_text = re.sub(r"\s+", "", match["code"].upper())
        code = "УПК РФ" if code_text.startswith("УПК") or "ПРОЦЕССУАЛЬН" in code_text else "УК РФ"
        numbers = match["numbers"]
        tokens = list(ARTICLE_NUMBER.finditer(numbers))
        refs = []
        i = 0
        while i < len(tokens):
            current = tokens[i]
            if i + 1 < len(tokens):
                following = tokens[i + 1]
                separator = numbers[current.end("number"):following.start("number")].strip()
                a, b = (re.sub(r"\s+", "", item["number"]).translate(NUMERIC_LOOKALIKES)
                        for item in (current, following))
                if separator in {"-", "–", "—"} and a.isdecimal() and b.isdecimal():
                    dotted = f"{a}.{b}"
                    if int(a) > int(b) and dotted in ARTICLES[code]:
                        refs.append({"raw": numbers[current.start("number"):following.end("number")],
                                     "status": "review", "suggestions": [{"number": dotted, "distance": 1}]})
                        i += 2
                        continue
                    if int(a) <= int(b):
                        refs.append({"range": [check_number(current["number"], code),
                                               check_number(following["number"], code)]})
                        i += 2
                        continue
            refs.append(check_number(current["number"], code))
            i += 1
        yield {"raw": match.group(), "span": list(match.span()), "code": code, "articles": refs}
