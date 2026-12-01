import unittest

import numpy as np

from court_ocr.imaging import order_quad, prepare, transform_points
from court_ocr.layout import label_lines
from court_ocr.legal import citations, levenshtein, normalize_form_fields, term_suggestions
from court_ocr.output import restore_year_suffix
from court_ocr.recognition import Line, select_candidate


class CourtTests(unittest.TestCase):
    def test_citations_keep_source_and_suggest_distinct_numbers(self):
        text = "ст. 3О УК РФ; ст. 264-1 УК РФ; ст. 3989 УПК РФ"
        refs = list(citations(text))
        self.assertEqual(refs[0]["articles"][0]["raw"], "3О")
        self.assertEqual(refs[0]["articles"][0]["suggestions"], [{"number": "30", "distance": 1}])
        self.assertEqual(refs[1]["articles"][0]["suggestions"][0]["number"], "264.1")
        self.assertEqual(refs[2]["articles"][0]["status"], "review")
        for ref in refs:
            lo, hi = ref["span"]
            self.assertEqual(ref["raw"], text[lo:hi])

    def test_ranges_and_multiline_code(self):
        text = "по статьям 297–299, 307 и 401.14 Уголовно-процессуального\nкодекса РФ"
        ref = next(citations(text))
        self.assertEqual(ref["code"], "УПК РФ")
        self.assertEqual([r["raw"] for r in ref["articles"][0]["range"]], ["297", "299"])
        self.assertEqual(ref["articles"][-1]["status"], "listed")
        self.assertEqual(levenshtein("158", "159"), 1)

    def test_repeated_article_prefixes_with_one_code(self):
        refs = list(citations("ч. 1 ст. 30, ч. 2\nст. 158 и ст. 159 УК РФ, ст. 25 УПК РФ"))
        self.assertEqual([ref["code"] for ref in refs], ["УК РФ", "УПК РФ"])
        self.assertEqual([item["raw"] for item in refs[0]["articles"]], ["30", "158", "159"])
        self.assertEqual([item["raw"] for item in refs[1]["articles"]], ["25"])

    def test_normalizes_known_form_fields(self):
        cases = {
            "Делу N.": "Делу №",
            "по делу No. 2-17/2026": "по делу № 2-17/2026",
            "по делу N ___ / ___": "по делу № ___ / ___",
            "(Φ.H.0.)": "(Ф.И.О.)",
            "(Ф.Н.О.)": "(Ф.И.О.)",
            "Ф. Н. О.": "Ф.И.О.",
            "(Ф.И.О.)": "(Ф.И.О.)",
            "Иванов Ф.Н.О.": "Иванов Ф.Н.О.",
            "делу нового производства": "делу нового производства",
            "раздел N 2": "раздел N 2",
            "делу N123": "делу №123",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(normalize_form_fields(source), expected)
                self.assertEqual(normalize_form_fields(expected), expected)

    def test_restores_year_suffix_only_with_matching_pdf_text(self):
        class TextLayer:
            def __init__(self, text):
                self.text = text

            def get_text_bounded(self, *box):
                assert box == (10.0, 70.0, 40.0, 90.0)
                return self.text

            def close(self):
                pass

        class Page:
            def __init__(self, text):
                self.text = text

            def get_rotation(self):
                return 0

            def get_bbox(self):
                return (0, 0, 100, 100)

            def get_textpage(self):
                return TextLayer(self.text)

        box = (10, 10, 40, 30)
        self.assertEqual(restore_year_suffix("_202.", box, Page("20 г."), 100, 100), "20 г.")
        self.assertEqual(restore_year_suffix("20242.", box, Page("2024 г."), 100, 100), "2024 г.")
        self.assertEqual(restore_year_suffix("_202.", box, Page("202."), 100, 100), "_202.")
        self.assertEqual(restore_year_suffix("_202.", box, Page("2024 г."), 100, 100), "_202.")
        self.assertEqual(restore_year_suffix("_202.", box, None, 100, 100), "_202.")

    def test_dictionary_suggests_low_confidence_term(self):
        suggestions = list(term_suggestions("подано ходатаиство", .70))
        self.assertEqual(suggestions[0]["suggested"], "ходатайство")
        self.assertEqual(list(term_suggestions("подано ходатаиство", .99)), [])

    def test_sections_carry_over_to_next_page(self):
        def line(text, y):
            return Line(text, np.asarray([[10, y], [100, y], [100, y + 10], [10, y + 10]]), .9)
        first = [line("Дело № 1-12", 10), line("Суд в составе", 80), line("У С Т А Н О В И Л:", 200)]
        labels, state = label_lines(first, (700, 1000))
        self.assertEqual(labels, ["header", "introduction", "reasoning"])
        next_page = [line("2", 12), line("Суд исследовал материалы дела.", 60),
                     line("ПРИГОВОРИЛ:", 300), line("Мировой судья", 500)]
        labels, _ = label_lines(next_page, (700, 1000), state, page=2)
        self.assertEqual(labels, ["header", "reasoning", "ruling", "signature_stamp"])

        noisy_signature = [line("Предеедательствующий", 500)]
        self.assertEqual(label_lines(noisy_signature, (700, 1000), "ruling")[0], ["signature_stamp"])
        self.assertEqual(label_lines(noisy_signature, (700, 1000), "reasoning")[0], ["reasoning"])

    def test_skewed_long_textline_keeps_corner_order(self):
        corners = np.float32([[10, 12], [600, 70], [596, 90], [7, 33]])
        np.testing.assert_array_equal(order_quad(corners[[2, 0, 3, 1]]), corners)

    def test_perspective_returns_original_coordinates(self):
        photo = np.full((650, 500, 3), 45, dtype=np.uint8)
        import cv2
        cv2.fillConvexPoly(photo, np.asarray([[25, 18], [439, 65], [471, 612], [40, 620]]), (251, 251, 251))
        normalized, matrix, info, _ = prepare(photo)
        self.assertTrue(info["perspective"])
        self.assertGreater(normalized.shape[0], 500)
        original = np.float32([[25, 18], [439, 65], [471, 612], [40, 620]])
        restored = transform_points(transform_points(original, matrix), np.linalg.inv(matrix))
        self.assertTrue(np.allclose(original, restored, atol=.01))

    def test_faint_stamp_is_located_without_erasing_weak_ink(self):
        import cv2

        image = np.full((600, 450, 3), 235, dtype=np.uint8)
        cv2.circle(image, (290, 410), 48, (170, 154, 144), 4)
        original, _, _, marks = prepare(image, enabled=False)
        np.testing.assert_array_equal(original, image)
        self.assertEqual(len(marks), 1)
        np.testing.assert_allclose(marks[0], [[237, 357], [344, 357], [344, 464], [237, 464]], atol=5)
        normalized, _, _, normalized_marks = prepare(image)
        self.assertEqual(normalized_marks, marks)
        self.assertLess(int(normalized[410, 338, 0]), int(normalized[410, 345, 0]) - 30)

    def test_candidate_selection_respects_profile_variant_count(self):
        choices = [("текст", .80, 0), ("строка", .85, 1), ("документ", .98, 2)]
        model = {"intercept": 0, "weights": [0] * 6, "mix": 0}
        self.assertEqual(select_candidate(choices, None), choices[0])
        self.assertEqual(select_candidate(choices, model), choices[1])
        self.assertEqual(select_candidate(choices, {**model, "variants": 3}), choices[2])


if __name__ == "__main__":
    unittest.main()
