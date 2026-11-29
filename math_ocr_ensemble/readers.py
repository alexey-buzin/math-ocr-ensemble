"""Вторая и третья модели: PaddleOCR-VL и dots.ocr читают вырезку каждой выносной формулы.

Модель работает за сервером с OpenAI-совместимым API (llama-server из llama.cpp, vLLM и т. п.);
сервер поднимает пользователь, адрес передается ключом --url-<модель>. Запрос -- картинка вырезки и
текст запроса модели (PROMPTS), температура 0.

Возобновляемость: каждое прочтение сразу дописывается в readings.jsonl ({"id", "reader", "latex"});
при повторном запуске прочитанные формулы пропускаются.
"""
import base64
import json
import re
import time
import urllib.request
from pathlib import Path

PROMPTS = {
    "paddleocr-vl": "Formula Recognition:",
    "dots-ocr": "Extract the text content from this image.",
}


def from_layout_json(text):
    """dots.ocr иногда отвечает разметкой (JSON-список элементов с category/text) -> текст."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    if not t.startswith(("[", "{")):
        return text
    try:
        items = json.loads(t)
    except json.JSONDecodeError:
        return text
    items = [items] if isinstance(items, dict) else items
    if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
        return text
    return "\n".join((it.get("text") or "").strip() for it in items if (it.get("text") or "").strip())


def ask(url, png, prompt, max_tokens=1024, timeout=900, model=None):
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
               {"type": "text", "text": prompt}]
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0}
    if model:
        body["model"] = model
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"]


def done_ids(path, reader):
    path = Path(path)
    if not path.exists():
        return set()
    out = set()
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if r["reader"] == reader:
            out.add(r["id"])
    return out


def read_formulas(blocks, renderer, reader, url, dest, model=None, max_side=1280, retries=2):
    """Прочтение всех выносных формул моделью reader. Возвращает число новых прочтений."""
    prompt = PROMPTS[reader]
    have = done_ids(dest, reader)
    todo = [b for b in blocks if b["type"] == "equation" and b.get("bbox") and b["id"] not in have]
    print(f"[{reader}] формул к прочтению: {len(todo)} (уже прочитано: {len(have)})", flush=True)
    n = 0
    with open(dest, "a", encoding="utf-8") as f:
        for i, b in enumerate(todo, 1):
            png = renderer.crop_png(b["page"], b["bbox"], max_side=max_side)
            t0 = time.time()
            for attempt in range(retries + 1):
                try:
                    text = ask(url, png, prompt, model=model)
                    break
                except Exception as e:  # сеть, сервер перезапускается, истек срок
                    if attempt == retries:
                        print(f"[{reader}] формула {b['id']} (с. {b['page']}): ошибка {e}; пропущена", flush=True)
                        text = None
                    else:
                        time.sleep(5)
            if text is None:
                continue
            if reader == "dots-ocr":
                text = from_layout_json(text)
            f.write(json.dumps({"id": b["id"], "reader": reader, "latex": text}, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            print(f"[{reader}] {i}/{len(todo)} с. {b['page']}: {time.time() - t0:.1f} с", flush=True)
    return n
