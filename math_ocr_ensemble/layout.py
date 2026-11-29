"""Первая модель -- MinerU: разметка страниц на блоки, текст и формулы. Ее разметка -- основа
документа: остальные модели читают вырезки выносных формул по ее рамкам.

Поддерживаются два вида вывода MinerU:
  MinerU 4 (`mineru-kit parse ... -f middle_json`) -- JSON со схемой docvortex.middle:
      pages[].blocks[] с type, bbox в долях страницы, content;
  MinerU 2.x (`mineru -p ... -b pipeline`) -- *_content_list.json: список блоков с type, text,
      bbox в шкале 0..1000, page_idx.
Выход -- blocks.jsonl, по строке на блок: {"page", "type", "bbox", "text"}; у выносной формулы type =
"equation", text -- запись LaTeX без $$.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

MINERU4 = ["mineru-kit", "parse", "{pdf}", "-o", "{out}", "--tier", "standard", "-f", "middle_json",
           "--ocr-mode", "ocr"]
MINERU2 = ["mineru", "-p", "{pdf}", "-o", "{out}", "-b", "pipeline"]
EQUATION = {"equation", "interline_equation"}
TITLE = {"title", "heading"}


def run_mineru(pdf, out, cmd=None):
    """Запуск MinerU, если его вывода еще нет. cmd -- шаблон команды (список, {pdf} и {out})."""
    out = Path(out)
    if find_output(out):
        return
    out.mkdir(parents=True, exist_ok=True)
    tpl = cmd or MINERU4
    args = [a.format(pdf=str(pdf), out=str(out)) for a in tpl]
    print("[mineru] " + " ".join(args), flush=True)
    log = open(out / "mineru.log", "w", encoding="utf-8")
    rc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ)).returncode
    if rc != 0 or not find_output(out):
        sys.exit(f"MinerU завершился с кодом {rc}, вывода нет; лог: {out / 'mineru.log'}")


def find_output(out):
    out = Path(out)
    if not out.exists():
        return None
    for p in sorted(out.rglob("*.json")):
        if p.name.endswith("_content_list.json"):
            return p
        try:
            head = p.read_text(encoding="utf-8")[:4000]
        except (OSError, UnicodeDecodeError):
            continue
        if "docvortex.middle" in head:
            return p
    return None


def _md(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for s in content:
            if not isinstance(s, dict):
                continue
            c = s.get("content", "")
            if s.get("type") == "equation_inline":
                parts.append(f"${_md(c).strip()}$")
            elif s.get("type") in EQUATION:
                parts.append(f"\n$$\n{_md(c).strip()}\n$$\n")
            else:
                parts.append(_md(c))
        return "".join(parts)
    return ""


def _strip_dollars(t):
    t = t.strip()
    while t.startswith("$") and t.endswith("$") and len(t) > 1:
        t = t[1:-1].strip()
    return t


def blocks_mineru4(data):
    for page in data["pages"]:
        n = page["page_idx"] + 1
        for b in sorted(page.get("blocks", []), key=lambda b: b.get("index", 0)):
            kind = "equation" if b.get("type") in EQUATION else b.get("type", "text")
            text = _md(b.get("content", ""))
            if kind == "equation":
                text = _strip_dollars(text)
            yield {"page": n, "type": kind, "bbox": b.get("bbox"), "text": text}


def blocks_mineru2(items):
    for b in items:
        kind = b.get("type", "text")
        if kind == "text" and b.get("text_level"):
            kind = "title"
        if kind in EQUATION:
            kind = "equation"
        bbox = [x / 1000 for x in b["bbox"]] if b.get("bbox") else None
        text = b.get("text", "") or ""
        if kind == "equation":
            text = _strip_dollars(text)
        yield {"page": b.get("page_idx", 0) + 1, "type": kind, "bbox": bbox, "text": text}


def write_blocks(out, dest):
    """Вывод MinerU в папке out -> dest (blocks.jsonl). Возвращает число блоков."""
    src = find_output(out)
    data = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(data, dict) and str(data.get("schema", "")).startswith("docvortex.middle"):
        blocks = list(blocks_mineru4(data))
    elif isinstance(data, list):
        blocks = list(blocks_mineru2(data))
    else:
        sys.exit(f"{src}: неизвестный вид вывода MinerU")
    with open(dest, "w", encoding="utf-8") as f:
        for i, b in enumerate(blocks):
            f.write(json.dumps(dict(id=i, **b), ensure_ascii=False) + "\n")
    return len(blocks)
