import unittest

from math_ocr_ensemble import latex as L


def parts(t):
    body, tag = L.split_tag(L.strip_wrappers(t))
    skel, fonts = L.decompose(body)
    return skel, fonts, tag


class TestLatex(unittest.TestCase):
    def test_same_after_normalization(self):
        a = parts(r"$$ \mathbb{P}\left(X_{n} \le x\right) = F(x) \tag{3} $$")
        b = parts(r"\mathbb P ( X _ n \leq x ) \, = F ( x ) \quad (3)")
        self.assertEqual(a, b)
        self.assertEqual(a[2], "3")

    def test_font_is_a_difference(self):
        a = parts(r"\mathbb{P}(A)")
        b = parts(r"P(A)")
        self.assertEqual(a[0], b[0])           # каркас один
        self.assertNotEqual(a[1], b[1])        # начертания разные

    def test_fonts_of_capitals_only(self):
        skel, fonts, _ = parts(r"\mathcal{F}_{\mathbb{N}} \to \mathbf{XY} + \mathbf{x}")
        self.assertEqual(fonts, [("F", "cal"), ("N", "bb"), ("X", "bf"), ("Y", "bf")])
        self.assertIn(r"\mathbf", skel)        # \mathbf{x} остается в каркасе

    def test_text_is_one_token(self):
        skel, fonts, _ = parts(r"A \text{ if  B } C")
        self.assertEqual(fonts, [("A", ""), ("C", "")])
        self.assertIn(r"\text{if B}", skel)

    def test_tabular_wrapper(self):
        a = parts(r"\begin{tabular}{@{}c@{}} $\mathbb{E}\left|XY\right| \leq 1$. \end{tabular}")
        b = parts(r"\[\mathbb{E}\left|X Y\right|\leq 1.\]")
        self.assertEqual(a, b)

    def test_compose_roundtrip(self):
        skel, fonts, _ = parts(r"\mathbb{E} \mathcal{F}_t = X")
        self.assertEqual(L.decompose(L.compose(skel, fonts)), (skel, fonts))


if __name__ == "__main__":
    unittest.main()
