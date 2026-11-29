"""Вход конвейера: PDF или картинки страниц конспекта. Картинки собираются в один PDF (страница --
картинка в натуральную величину при DPI), чтобы разметка и вырезки шли по одному файлу."""
import io
from pathlib import Path

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
DPI = 200


def collect_images(src):
    src = Path(src)
    if src.is_dir():
        return sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXT)
    return [src] if src.suffix.lower() in IMAGE_EXT else []


def to_pdf(src, out_dir):
    """PDF как есть; картинка или папка картинок -> out_dir/pages.pdf (порядок -- по имени файла)."""
    src = Path(src)
    if src.suffix.lower() == ".pdf":
        return src.resolve()
    imgs = collect_images(src)
    if not imgs:
        raise SystemExit(f"{src}: ожидается PDF, картинка или папка с картинками ({', '.join(sorted(IMAGE_EXT))})")
    from PIL import Image
    pdf = Path(out_dir) / "pages.pdf"
    if not pdf.exists():
        pages = [Image.open(p).convert("RGB") for p in imgs]
        pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=DPI)
        (Path(out_dir) / "pages.txt").write_text("\n".join(str(p) for p in imgs) + "\n", encoding="utf-8")
    return pdf


class Renderer:
    """Растр страниц PDF (pypdfium2) с кэшем последней страницы."""

    def __init__(self, pdf, dpi=DPI):
        import pypdfium2 as pdfium
        self.doc = pdfium.PdfDocument(str(pdf))
        self.dpi = dpi
        self._page, self._img = None, None

    def __len__(self):
        return len(self.doc)

    def page(self, n):
        """n -- номер страницы с 1."""
        if self._page != n:
            self._img = self.doc[n - 1].render(scale=self.dpi / 72).to_pil().convert("RGB")
            self._page = n
        return self._img

    def crop_png(self, n, bbox, max_side=1280, pad=0.004):
        """Вырезка по рамке в долях страницы -> PNG (bytes); длинная сторона не больше max_side."""
        img = self.page(n)
        w, h = img.size
        x0, y0, x1, y1 = bbox
        box = (max(0, (x0 - pad) * w), max(0, (y0 - pad) * h), min(w, (x1 + pad) * w), min(h, (y1 + pad) * h))
        im = img.crop(tuple(int(v) for v in box))
        if max(im.size) > max_side:
            k = max_side / max(im.size)
            im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
