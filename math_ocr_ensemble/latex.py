"""Разбор записи формулы: приведение к общей записи, каркас и начертания заглавных букв.

Прочтения разных моделей сравниваются после приведения: убираются отступы и размеры скобок,
синонимы команд заменяются одним видом, лишние фигурные скобки вокруг одного знака снимаются.
Начертание (\\mathbb, \\mathcal, ...) различием не убирается: разное начертание -- разная формула.

Запись формулы раскладывается на две части:
  каркас     -- приведенная запись, в которой у заглавных латинских букв снято начертание;
  начертания -- последовательность пар (буква, начертание) по порядку вхождений.
Каркас решается совпадением прочтений, начертания -- моделью читателей (vote.py).
"""
import re

# начертания заглавных букв; "" -- обычное (курсив)
FONT_CMDS = {r"\mathbb": "bb", r"\mathbbm": "bb", r"\Bbb": "bb", r"\mathds": "bb",
             r"\mathcal": "cal", r"\mathscr": "cal",
             r"\mathfrak": "frak",
             r"\mathbf": "bf", r"\boldsymbol": "bf", r"\bm": "bf", r"\pmb": "bf", r"\mathbfit": "bf",
             r"\mathsf": "sf"}
FONT_OUT = {"bb": r"\mathbb", "cal": r"\mathcal", "frak": r"\mathfrak", "bf": r"\mathbf", "sf": r"\mathsf"}
FONTS = ["", "bb", "cal", "frak", "bf", "sf"]

# команды, у которых аргумент -- текст, а не формула: аргумент берется одной лексемой
TEXT_CMDS = {r"\text", r"\mathrm", r"\operatorname", r"\textrm", r"\mathit", r"\textit", r"\textbf",
             r"\mbox", r"\hbox", r"\mathtt", r"\texttt", r"\textup"}
DROP = {r"\left", r"\right", r"\big", r"\Big", r"\bigg", r"\Bigg", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr",
        r"\biggl", r"\biggr", r"\Biggl", r"\Biggr", r"\middle",
        r"\,", r"\;", r"\:", r"\!", r"\ ", r"\quad", r"\qquad", "~", r"\displaystyle", r"\textstyle",
        r"\limits", r"\nolimits"}
SYNONYMS = {r"\le": r"\leq", r"\ge": r"\geq", r"\ne": r"\neq", r"\rightarrow": r"\to", r"\gets": r"\leftarrow",
            r"\dots": r"\ldots", r"\dotsc": r"\ldots", r"\dotsb": r"\cdots", r"\lbrace": r"\{", r"\rbrace": r"\}",
            r"\lvert": "|", r"\rvert": "|", r"\vert": "|", r"\lVert": r"\|", r"\rVert": r"\|", r"\Vert": r"\|",
            r"\land": r"\wedge", r"\lor": r"\vee", r"\lnot": r"\neg", r"\colon": ":",
            r"\varnothing": r"\emptyset", r"\dfrac": r"\frac", r"\tfrac": r"\frac"}

TOK = re.compile(r"\\[A-Za-z]+\*?|\\.|[^\s]")
TAG = re.compile(r"\\tag\*?\s*\{([^{}]*)\}")
EQNO = re.compile(r"(?:\\q?quad\s*)*\(\s*(\d+(?:\.\d+)*[a-z]?)\s*\)\s*$")
WRAP = re.compile(r"^\s*(\$\$|\\\[|\$)|(\$\$|\\\]|\$)\s*$")


def strip_wrappers(t):
    """Снимает $$ ... $$, \\[ ... \\], окружения equation/equation*/displaymath."""
    t = (t or "").strip()
    t = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", t)
    for _ in range(2):
        t = WRAP.sub("", t).strip()
    t = re.sub(r"^\\begin\{(equation\*?|displaymath)\}|\\end\{(equation\*?|displaymath)\}$", "", t).strip()
    # dots.ocr иногда оборачивает формулу в таблицу из одной ячейки: \begin{tabular}{@{}c@{}} $...$ \end{tabular}
    m = re.fullmatch(r"\\begin\{tabular\}\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}(.*)\\end\{tabular\}", t, re.S)
    if m:
        t = m.group(1).strip()
    return re.sub(r"(?<!\\)\$", " ", t).strip()   # $ внутри выносной формулы -- след обертки


def split_tag(t):
    """Номер формулы (\\tag{3} или «(3)» в конце) -> (запись без номера, номер или None)."""
    m = TAG.search(t)
    if m:
        return (t[:m.start()] + t[m.end():]).strip(), m.group(1).strip()
    m = EQNO.search(t)
    if m and m.start() > 0:
        return t[:m.start()].strip(), m.group(1)
    return t, None


def _text_arg(s, i):
    """Аргумент текстовой команды с позиции i (после команды): (текст, позиция после) или None."""
    j = i
    while j < len(s) and s[j].isspace():
        j += 1
    if j >= len(s) or s[j] != "{":
        return None
    depth, k = 0, j
    while k < len(s):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return " ".join(s[j + 1:k].split()), k + 1
        elif s[k] == "\\":
            k += 1
        k += 1
    return None


def tokens(t):
    """Лексемы записи; текстовая команда вместе с аргументом -- одна лексема."""
    out, i = [], 0
    while i < len(t):
        m = TOK.match(t, i)
        if not m:
            i += 1
            continue
        tok = m.group(0)
        i = m.end()
        if tok in TEXT_CMDS:
            arg = _text_arg(t, i)
            if arg is not None:
                out.append(f"{tok}{{{arg[0]}}}")
                i = arg[1]
                continue
        out.append(tok)
    return out


def _unbrace(ts):
    """x^{2} -> x^2, \\frac{a}{b} не трогается: снимаются скобки вокруг одной лексемы после ^ и _."""
    out, i = [], 0
    while i < len(ts):
        if ts[i] in ("^", "_") and i + 3 < len(ts) and ts[i + 1] == "{" and ts[i + 3] == "}" \
                and ts[i + 2] not in ("{", "}"):
            out += [ts[i], ts[i + 2]]
            i += 4
            continue
        out.append(ts[i])
        i += 1
    return out


def canonical_tokens(t):
    ts = [SYNONYMS.get(x, x) for x in tokens(t) if x not in DROP]
    return _unbrace(ts)


def decompose(t):
    """Запись -> (каркас: кортеж лексем, начертания: список (буква, начертание)).

    В каркасе заглавная буква с любым начертанием стоит как сама буква. Начертание учитывается,
    если аргумент команды -- только заглавные буквы (\\mathbb{R}, \\mathcal F, \\mathbf{XY});
    иначе команда остается в каркасе как есть (\\mathbf{x}, \\mathbf{X_1})."""
    ts = canonical_tokens(t)
    skel, fonts, i = [], [], 0
    while i < len(ts):
        x = ts[i]
        if x in FONT_CMDS and i + 1 < len(ts):
            f = FONT_CMDS[x]
            if re.fullmatch(r"[A-Z]", ts[i + 1]):
                skel.append(ts[i + 1])
                fonts.append((ts[i + 1], f))
                i += 2
                continue
            if ts[i + 1] == "{":
                j = i + 2
                while j < len(ts) and re.fullmatch(r"[A-Z]", ts[j]):
                    j += 1
                if j > i + 2 and j < len(ts) and ts[j] == "}":
                    for L in ts[i + 2:j]:
                        skel.append(L)
                        fonts.append((L, f))
                    i = j + 1
                    continue
        if re.fullmatch(r"[A-Z]", x):
            fonts.append((x, ""))
        skel.append(x)
        i += 1
    return tuple(skel), fonts


def compose(skel, fonts):
    """Каркас и начертания его заглавных букв (по порядку) -> запись."""
    out, k = [], 0
    for x in skel:
        if re.fullmatch(r"[A-Z]", x):
            f = fonts[k][1] if k < len(fonts) else ""
            k += 1
            out.append(f"{FONT_OUT[f]}{{{x}}}" if f else x)
        else:
            out.append(x)
    s = ""
    for x in out:   # пробел нужен только после команды из букв перед буквой
        if s and re.search(r"\\[A-Za-z]+$", s) and re.match(r"[A-Za-z]", x):
            s += " "
        s += x
    return s


def font_sequences(fonts):
    """Начертания по буквам: {буква: (начертание 1-го вхождения, 2-го, ...)}."""
    seq = {}
    for L, f in fonts:
        seq.setdefault(L, []).append(f)
    return {L: tuple(v) for L, v in seq.items()}
