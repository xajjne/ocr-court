import unittest

import numpy as np

from court_ocr.imaging import order_quad, prepare, transform_points
from court_ocr.layout import label_lines
from court_ocr.legal import citations, levenshtein, term_suggestions
from court_ocr.recognition import Line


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


if __name__ == "__main__":
    unittest.main()
