"""Сборка результата: Markdown документа и подробности решений по формулам."""
import json


def formulas_from(blocks, readings_path, readers):
    """Выносные формулы с прочтениями всех моделей: MinerU -- из blocks, остальные -- из readings.jsonl."""
    first = readers[0]
    rd = {b["id"]: {first: b["text"]} for b in blocks if b["type"] == "equation"}
    try:
        for line in open(readings_path, encoding="utf-8"):
            r = json.loads(line)
            if r["id"] in rd and r["reader"] in readers:
                rd[r["id"]][r["reader"]] = r["latex"]
    except FileNotFoundError:
        pass
    return [{"id": i, "readings": r} for i, r in rd.items()]


def markdown(blocks, decisions, mark_doubtful=True):
    dec = {d["id"]: d for d in decisions}
    out, page = [], None
    for b in blocks:
        if b["type"] in ("header", "footer", "page_number", "page_header", "page_footer"):
            continue
        if b["page"] != page:
            page = b["page"]
            out.append(f"<!-- с. {page} -->")
        if b["type"] == "equation":
            d = dec.get(b["id"])
            body = d["latex"] if d else b["text"]
            tag = f" \\tag{{{d['tag']}}}" if d and d.get("tag") else ""
            note = f"\n<!-- сомнительно: {d['status']}, min P = {d['min_post']:.3g} -->" \
                if d and d["doubtful"] and mark_doubtful else ""
            out.append(f"$$\n{body}{tag}\n$$" + note)
        elif b["type"].endswith("title"):          # title, paragraph_title, doc_title
            out.append("## " + b["text"].strip())
        elif b["text"].strip():
            out.append(b["text"].strip())
    return "\n\n".join(out) + "\n"


def write_decisions(decisions, path):
    with open(path, "w", encoding="utf-8") as f:
        for d in decisions:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
