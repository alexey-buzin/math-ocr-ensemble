import random
import unittest

from math_ocr_ensemble import vote as V

READERS = ["standard", "paddleocr-vl", "dots-ocr"]


def synthetic(n, seed=1):
    """Формулы вида \\mathbb{P}(A_k): доля ошибок начертания у третьей модели выше."""
    rng = random.Random(seed)
    err = {"standard": 0.03, "paddleocr-vl": 0.03, "dots-ocr": 0.3}
    out, truth = [], []
    for i in range(n):
        bb = rng.random() < 0.4
        truth.append(r"\mathbb{P}(A)" if bb else "P(A)")
        rd = {}
        for e in READERS:
            ok = rng.random() > err[e]
            rd[e] = r"\mathbb{P}(A)" if bb == ok else "P(A)"
        out.append({"id": i, "readings": rd})
    return out, truth


class TestVote(unittest.TestCase):
    def test_prior_loads(self):
        p = V.Prior.load(V.PRIOR_FILE, READERS)
        self.assertEqual(set(p.sigma), set(V.GR))
        for s in range(3):
            for v in V.V:
                self.assertAlmostEqual(sum(p.q[s][v].values()), 1.0, places=2)

    def test_units_alignment(self):
        f = [{"id": 0, "readings": {"standard": r"\mathbb{P} P", "paddleocr-vl": r"\mathbb{P} P", "dots-ocr": "P"}}]
        us = V.units_of(f, READERS)
        self.assertEqual(len(us), 2)                        # у большинства два вхождения P
        self.assertEqual(us[0]["rd"], {0: "bb", 1: "bb", 2: "*"})

    def test_decide_recovers_truth(self):
        forms, truth = synthetic(300)
        for prior in (V.Prior.load(V.PRIOR_FILE, READERS), None):
            dec, model = V.decide(forms, READERS, prior)
            errors = sum(d["latex"] != t for d, t in zip(dec, truth))
            maj = sum(max(f["readings"].values(), key=list(f["readings"].values()).count) != t
                      for f, t in zip(forms, truth))
            self.assertLessEqual(errors, maj)                # не хуже большинства
            self.assertLessEqual(errors, 15)                 # минимум для этих долей ошибок -- около 6
            self.assertGreater(model.al[(0, "bb")], model.al[(2, "bb")])   # третья модель слабее на bb

    def test_skeleton_disagreement(self):
        f = [{"id": 0, "readings": {"standard": "a+b", "paddleocr-vl": "a-b", "dots-ocr": "a=b"}}]
        d = V.decide(f, READERS, None)[0][0]
        self.assertEqual(d["status"], "расходятся")
        self.assertTrue(d["doubtful"])
        self.assertEqual(d["latex"], "a+b")


if __name__ == "__main__":
    unittest.main()
