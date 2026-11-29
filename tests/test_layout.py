import json
import tempfile
import unittest
from pathlib import Path

from math_ocr_ensemble import assemble, layout


class TestLayout(unittest.TestCase):
    def test_mineru4(self):
        data = {"schema": "docvortex.middle", "pages": [{"page_idx": 0, "blocks": [
            {"type": "text", "index": 0, "bbox": [0.1, 0.1, 0.9, 0.2],
             "content": [{"type": "text", "content": "Пусть "}, {"type": "equation_inline", "content": "x>0"}]},
            {"type": "equation", "index": 1, "bbox": [0.3, 0.3, 0.7, 0.35], "content": "x^2 \\geq 0"}]}]}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "m").mkdir()
            (Path(d) / "m" / "a.json").write_text(json.dumps(data), encoding="utf-8")
            n = layout.write_blocks(Path(d) / "m", Path(d) / "blocks.jsonl")
            bl = [json.loads(x) for x in (Path(d) / "blocks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(n, 2)
        self.assertEqual(bl[0]["text"], "Пусть $x>0$")
        self.assertEqual(bl[1], {"id": 1, "page": 1, "type": "equation", "bbox": [0.3, 0.3, 0.7, 0.35],
                                 "text": "x^2 \\geq 0"})

    def test_mineru2(self):
        items = [{"type": "equation", "text": "$$\na=b\n$$", "bbox": [100, 200, 500, 250], "page_idx": 1}]
        b = list(layout.blocks_mineru2(items))[0]
        self.assertEqual((b["page"], b["text"], b["bbox"]), (2, "a=b", [0.1, 0.2, 0.5, 0.25]))

    def test_markdown(self):
        blocks = [{"id": 0, "page": 1, "type": "title", "text": "Лекция 1"},
                  {"id": 1, "page": 1, "type": "equation", "text": "a=b"}]
        dec = [{"id": 1, "latex": "a=b", "tag": "1", "status": "3/3", "min_post": 1.0, "doubtful": False}]
        md = assemble.markdown(blocks, dec)
        self.assertIn("## Лекция 1", md)
        self.assertIn("$$\na=b \\tag{1}\n$$", md)


if __name__ == "__main__":
    unittest.main()
