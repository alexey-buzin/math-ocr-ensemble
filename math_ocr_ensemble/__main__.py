"""python -m math_ocr_ensemble <вход> <папка результата> --url-paddleocr-vl URL --url-dots-ocr URL

Вход -- PDF, картинка страницы или папка с картинками страниц. Этапы (каждый пропускается, если уже
сделан; повторный запуск продолжает с места остановки):
  1. MinerU размечает страницы и читает текст и формулы       -> mineru/, blocks.jsonl
  2. PaddleOCR-VL и dots.ocr читают каждую выносную формулу    -> readings.jsonl
  3. голосование по формулам                                   -> formulas.jsonl, model.json
  4. сборка                                                    -> document.md
Только голосование и сборка по готовым прочтениям: --vote-only.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

from . import assemble, layout, pages, readers as R, vote

READERS = ["standard", "paddleocr-vl", "dots-ocr"]   # standard -- MinerU


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="math_ocr_ensemble", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("out")
    ap.add_argument("--mineru-cmd", help="команда MinerU с {pdf} и {out}; по умолчанию MinerU 4: "
                    + " ".join(layout.MINERU4) + "; для MinerU 2.x: " + " ".join(layout.MINERU2))
    ap.add_argument("--url-paddleocr-vl", help="адрес сервера PaddleOCR-VL, например http://127.0.0.1:8081")
    ap.add_argument("--url-dots-ocr", help="адрес сервера dots.ocr, например http://127.0.0.1:8082")
    ap.add_argument("--model-paddleocr-vl", help="имя модели в запросе (нужно vLLM; llama-server не требует)")
    ap.add_argument("--model-dots-ocr")
    ap.add_argument("--dpi", type=int, default=pages.DPI, help="растр страниц для вырезок")
    ap.add_argument("--prior", default=str(vote.PRIOR_FILE),
                    help="априорные значения параметров (JSON) или none -- оценка без них")
    ap.add_argument("--doubt", type=float, default=0.99,
                    help="формула сомнительна, если вероятность начертания какой-либо буквы ниже порога")
    ap.add_argument("--vote-only", action="store_true", help="не запускать модели, голосовать по готовым прочтениям")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    blocks_path, readings_path = out / "blocks.jsonl", out / "readings.jsonl"

    if not a.vote_only:
        pdf = pages.to_pdf(a.input, out)
        cmd = shlex.split(a.mineru_cmd) if a.mineru_cmd else None
        layout.run_mineru(pdf, out / "mineru", cmd)
        n = layout.write_blocks(out / "mineru", blocks_path)
        print(f"[mineru] блоков: {n}", flush=True)
        blocks = [json.loads(x) for x in blocks_path.open(encoding="utf-8")]
        rend = pages.Renderer(pdf, a.dpi)
        for reader in READERS[1:]:
            url = getattr(a, "url_" + reader.replace("-", "_"))
            if not url:
                sys.exit(f"нет адреса сервера {reader}: --url-{reader} (каждую формулу читают все три модели)")
            R.read_formulas(blocks, rend, reader, url, readings_path,
                            model=getattr(a, "model_" + reader.replace("-", "_")))
    blocks = [json.loads(x) for x in blocks_path.open(encoding="utf-8")]

    formulas = assemble.formulas_from(blocks, readings_path, READERS)
    missing = sum(1 for f in formulas if len(f["readings"]) < len(READERS))
    if missing:
        print(f"[!] формул, которые прочли не все модели: {missing} (повторный запуск дочитает)", flush=True)
    prior = None if a.prior.lower() == "none" else vote.Prior.load(a.prior, READERS)
    decisions, model = vote.decide(formulas, READERS, prior, a.doubt)
    assemble.write_decisions(decisions, out / "formulas.jsonl")
    (out / "model.json").write_text(json.dumps(vote.model_summary(model, READERS), ensure_ascii=False, indent=1)
                                    + "\n", encoding="utf-8")
    (out / "document.md").write_text(assemble.markdown(blocks, decisions), encoding="utf-8")
    nd = sum(d["doubtful"] for d in decisions)
    full = sum(d["agree"] == len(READERS) for d in decisions)
    print(f"формул: {len(decisions)}; все модели совпали: {full}; сомнительных: {nd}", flush=True)
    print(f"результат: {out / 'document.md'}; решения: {out / 'formulas.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
