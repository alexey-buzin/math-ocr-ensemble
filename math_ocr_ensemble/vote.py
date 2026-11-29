"""Голосование трех моделей по выносным формулам (docs/голосование.md, теория -- docs/теория/веса.pdf).

Формула раскладывается на каркас и начертания заглавных букв (latex.decompose).
  Каркас: выбирается самая большая группа совпавших каркасов; при трех разных -- каркас первой
          модели в порядке --readers, формула помечается сомнительной.
  Начертания: единица -- k-е вхождение буквы L в формуле. Прочтение модели -- начертание этого
          вхождения, если у модели столько же вхождений L, сколько у большинства моделей; иначе '*'
          (не сопоставлено). Решение -- наибольшая апостериорная вероятность в модели читателей.

Модель читателей (сокращенная параметризация, прочтения моделей условно независимы при верном v):
  P(x = '*' | v)        = rho_s(g(v));
  P(x = v   | v, x≠'*') = p_s(v, L),  logit p_s(v, L) = alpha_s(g(v)) + beta_L(g(v));
  P(x = y   | v, x≠'*') = (1 - p_s(v, L)) q_s(y | v),  y ≠ v.
Группа g(v): обычное, bb, cal, «ред» (frak, bf, sf -- редкие, делят параметры точности).
Параметры оцениваются EM без меток по всем формулам документа; априорные распределения параметров
центрированы в подобранных значениях (prior.json): alpha_s(g) ~ N(alpha0, sigma(g)^2), доли rho, q_s, pi
стягиваются к центрам с силой n_prior, beta_L(g) ~ N(0, tau_b^2).
"""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from . import latex as LX

V = LX.FONTS                               # значения: "", bb, cal, frak, bf, sf
GROUP = {"": "", "bb": "bb", "cal": "cal", "frak": "ред", "bf": "ред", "sf": "ред"}
GR = ["", "bb", "cal", "ред"]
BETA_L = 10.0                              # сила стягивания долей начертаний буквы pi_L к общей pi
PRIOR_FILE = Path(__file__).with_name("prior.json")


def sig(t):
    return 1.0 / (1.0 + math.exp(-t)) if t > -30 else math.exp(t)


def clamp(p):
    return min(1 - 1e-9, max(1e-9, p))


def _key(v):
    return v or "plain"


def _unkey(k):
    return "" if k == "plain" else k


# ---------- априорные значения ----------

class Prior:
    """Центры априорных распределений (prior.json) для заданного набора моделей."""

    def __init__(self, data, readers):
        miss = [e for e in readers if e not in data["alpha"]]
        if miss:
            raise ValueError(f"в prior.json нет моделей {miss}; есть {sorted(data['alpha'])}")
        self.alpha = {(s, _unkey(g)): a for s, e in enumerate(readers) for g, a in data["alpha"][e].items()}
        self.rho = {(s, _unkey(g)): r for s, e in enumerate(readers) for g, r in data["rho"][e].items()}
        self.q = {s: {_unkey(v): {_unkey(x): p for x, p in row.items()} for v, row in data["q"][e].items()}
                  for s, e in enumerate(readers)}
        self.pi = {_unkey(v): p for v, p in data["pi"].items()}
        self.sigma = {_unkey(g): x for g, x in data["sigma"].items()}
        self.n_prior = data["n_prior"]

    @classmethod
    def load(cls, path, readers):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), readers)


# ---------- единицы ----------

def units_of(formulas, readers):
    """formulas: [{"id":..., "readings": {модель: запись}}] -> единицы-вхождения заглавных букв.

    Единица: dict(fid, L, k, n, rd={номер модели: начертание или '*'}); модель без прочтения
    формулы в rd не входит (множителя не дает)."""
    units = []
    for f in formulas:
        seqs = {}
        for s, e in enumerate(readers):
            t = f["readings"].get(e)
            if t is None:
                continue
            seqs[s] = LX.font_sequences(LX.decompose(LX.split_tag(LX.strip_wrappers(t))[0])[1])
        letters = sorted({L for q in seqs.values() for L in q})
        for L in letters:
            lens = Counter(len(q.get(L, ())) for q in seqs.values())
            n = max(lens.items(), key=lambda t: (t[1], t[0]))[0]   # большинство; при равенстве -- больше
            for k in range(n):
                rd = {s: (q[L][k] if len(q.get(L, ())) == n else "*") for s, q in seqs.items()}
                units.append(dict(fid=f["id"], L=L, k=k, n=n, rd=rd))
    return units


def majority(u):
    c = Counter(x for x in u["rd"].values() if x != "*")
    return c.most_common(1)[0][0] if c else ""


# ---------- модель читателей ----------

class ReaderModel:
    tau_a, tau_b, CQ = 2.0, 1.0, 10.0      # без априорных центров: alpha ~ N(среднее по моделям, tau_a^2)

    def __init__(self, n_readers, prior=None):
        self.S = n_readers
        self.prior = prior
        self.al = {(s, g): (prior.alpha[(s, g)] if prior else 2.0) for s in range(n_readers) for g in GR}
        self.be = defaultdict(float)
        if prior:
            self.rho = dict(prior.rho)
            self.qs = {s: {v: dict(r) for v, r in prior.q[s].items()} for s in range(n_readers)}
            self.pi = dict(prior.pi)
        else:
            self.rho = {(s, g): 0.05 for s in range(n_readers) for g in GR}
            self.qs = {s: {v: {x: 1.0 / (len(V) - 1) for x in V if x != v} for v in V} for s in range(n_readers)}
            self.pi = {v: 1.0 / len(V) for v in V}
        self.piL = {}

    def p(self, s, v, L):
        g = GROUP[v]
        return clamp(sig(self.al[(s, g)] + self.be.get((L, g), 0.0)))

    def lik(self, s, x, v, L):
        r = self.rho[(s, GROUP[v])]
        if x == "*":
            return r
        p = self.p(s, v, L)
        return (1 - r) * (p if x == v else (1 - p) * self.qs[s][v][x])

    def post(self, u):
        pri = self.piL.get(u["L"], self.pi)
        lp = {}
        for v in V:
            t = math.log(max(pri[v], 1e-300))
            for s, x in u["rd"].items():
                t += math.log(max(self.lik(s, x, v, u["L"]), 1e-300))
            lp[v] = t
        mx = max(lp.values())
        z = sum(math.exp(t - mx) for t in lp.values())
        return {v: math.exp(t - mx) / z for v, t in lp.items()}

    def fit(self, units, r):
        """Шаг M по апостериорным вероятностям r[i][v]."""
        P = self.prior
        N, K = defaultdict(float), defaultdict(float)
        nst, nall = defaultdict(float), defaultdict(float)
        qc = defaultdict(lambda: defaultdict(float))
        qcs = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        pv, pvL = Counter(), defaultdict(Counter)
        for u, ri in zip(units, r):
            L = u["L"]
            for v, w in ri.items():
                pv[v] += w
                pvL[L][v] += w
            for s, x in u["rd"].items():
                for v, w in ri.items():
                    if w < 1e-12:
                        continue
                    g = GROUP[v]
                    nall[(s, g)] += w
                    if x == "*":
                        nst[(s, g)] += w
                        continue
                    N[(s, L, g)] += w
                    if x == v:
                        K[(s, L, g)] += w
                    else:
                        qc[v][x] += w
                        qcs[s][v][x] += w
        tot = sum(pv.values())
        # доли: rho, pi, q_s
        for s in range(self.S):
            rb = (sum(nst[(s, g)] for g in GR) + 0.5) / (sum(nall[(s, g)] for g in GR) + 1.0)
            for g in GR:
                c, n0 = (P.rho[(s, g)], P.n_prior) if P else (rb, 2.0)
                self.rho[(s, g)] = (nst[(s, g)] + n0 * c) / (nall[(s, g)] + n0)
        if P:
            self.pi = {v: (pv[v] + P.n_prior * P.pi[v]) / (tot + P.n_prior) for v in V}
        else:
            self.pi = {v: (pv[v] + 0.1) / (tot + 0.1 * len(V)) for v in V}
        self.piL = {L: {v: (c[v] + BETA_L * self.pi[v]) / (sum(c.values()) + BETA_L) for v in V}
                    for L, c in pvL.items()}
        if P:
            for s in range(self.S):
                for v in V:
                    m = sum(qcs[s][v].values())
                    self.qs[s][v] = {x: (qcs[s][v][x] + P.n_prior * P.q[s][v][x]) / (m + P.n_prior)
                                     for x in V if x != v}
        else:
            qb = Counter()
            for v in V:
                for x, c in qc[v].items():
                    qb[x] += c
            qbar = {x: (qb[x] + 1.0) / (sum(qb.values()) + len(V)) for x in V}
            for s in range(self.S):
                for v in V:
                    q = {x: (qc[v][x] + self.CQ * qbar[x] / (1 - qbar[v])) / (sum(qc[v].values()) + self.CQ)
                         for x in V if x != v}
                    m = sum(qcs[s][v].values())
                    self.qs[s][v] = {x: (qcs[s][v][x] + self.CQ * q[x]) / (m + self.CQ) for x in V if x != v}
        # точность: покоординатный Ньютон для штрафованного правдоподобия, шаг не больше 1 по модулю
        bys, byl = defaultdict(list), defaultdict(list)
        for (s, L, g), n in N.items():
            bys[(s, g)].append((L, n, K[(s, L, g)]))
            byl[(L, g)].append((s, n, K[(s, L, g)]))
        for _ in range(30):
            mu = {g: sum(self.al[(s, g)] for s in range(self.S)) / self.S for g in GR}
            for s in range(self.S):
                for g in GR:
                    a = self.al[(s, g)]
                    c, var = (P.alpha[(s, g)], P.sigma[g] ** 2) if P else (mu[g], self.tau_a ** 2)
                    for _ in range(3):
                        gr, h = -(a - c) / var, -1.0 / var
                        for L, n, k in bys.get((s, g), ()):
                            p = sig(a + self.be[(L, g)])
                            gr += k - n * p
                            h -= n * p * (1 - p)
                        a -= max(-1.0, min(1.0, gr / h))
                    self.al[(s, g)] = a
            for (L, g), cells in byl.items():
                b = self.be[(L, g)]
                for _ in range(3):
                    gr, h = -b / self.tau_b ** 2, -1.0 / self.tau_b ** 2
                    for s, n, k in cells:
                        p = sig(self.al[(s, g)] + b)
                        gr += k - n * p
                        h -= n * p * (1 - p)
                    b -= max(-1.0, min(1.0, gr / h))
                self.be[(L, g)] = b


def em(units, n_readers, prior=None, iters=60, tol=1e-5):
    """EM без меток. Начало: апостериорные вероятности при априорных центрах, без них -- большинство."""
    m = ReaderModel(n_readers, prior)
    r = [m.post(u) for u in units] if prior else [{majority(u): 1.0} for u in units]
    for _ in range(iters):
        m.fit(units, r)
        new = [m.post(u) for u in units]
        diff = max((abs(a.get(v, 0) - b.get(v, 0)) for a, b in zip(new, r) for v in V), default=0.0)
        r = new
        if diff < tol:
            break
    return m, r


# ---------- решение по формулам ----------

def decide(formulas, readers, prior=None, doubt=0.99):
    """Решение по каждой формуле. Возвращает (список решений, модель читателей).

    Решение: dict(id, latex, tag, status, agree, min_post, doubtful, readings); status -- «k/n»: k моделей
    из n прочитавших совпали с решением целиком, «расходятся» -- каркасы всех моделей разные; agree = k."""
    units = units_of(formulas, readers)
    model, r = em(units, len(readers), prior)
    post = {(u["fid"], u["L"], u["k"]): (u["n"], ri) for u, ri in zip(units, r)}
    out = []
    for f in formulas:
        parts = {}
        tags = []
        for s, e in enumerate(readers):
            t = f["readings"].get(e)
            if t is None:
                continue
            body, tag = LX.split_tag(LX.strip_wrappers(t))
            if tag:
                tags.append(tag)
            skel, fonts = LX.decompose(body)
            parts[e] = (body, skel, fonts)
        if not parts:
            out.append(dict(id=f["id"], latex="", tag=None, status="нет прочтений", agree=0,
                            min_post=0.0, doubtful=True, readings=f["readings"]))
            continue
        groups = defaultdict(list)
        for e in readers:
            if e in parts:
                groups[parts[e][1]].append(e)
        best = max(groups.values(), key=lambda es: (len(es), -readers.index(es[0])))
        skel = parts[best[0]][1]
        agree = len(best)
        # начертания букв каркаса: решение модели читателей, если число вхождений буквы совпадает
        own = parts[best[0]][2]
        seen, fonts, pmin = Counter(), [], 1.0
        cnt = Counter(L for L, _ in own)
        for L, f0 in own:
            k = seen[L]
            seen[L] += 1
            key = (f["id"], L, k)
            if key in post and post[key][0] == cnt[L]:
                ri = post[key][1]
                v = max(ri, key=ri.get)
                fonts.append((L, v))
                pmin = min(pmin, ri[v])
            else:
                fonts.append((L, f0))
        same = [e for e in best if parts[e][2] == fonts]
        text = parts[same[0]][0] if same else LX.compose(skel, fonts)
        n_read = len(parts)
        full = sum(1 for e in parts if parts[e][1] == skel and parts[e][2] == fonts)   # совпали целиком
        status = f"{full}/{n_read}" if agree > 1 or n_read == 1 else "расходятся"
        tag = Counter(tags).most_common(1)[0][0] if tags else None
        out.append(dict(id=f["id"], latex=text, tag=tag, status=status, agree=full, min_post=round(pmin, 6),
                        doubtful=agree < 2 or pmin < doubt, readings=f["readings"]))
    return out, model


def model_summary(model, readers):
    """Оцененные параметры документа -- для отчета."""
    return {"alpha": {e: {_key(g): round(model.al[(s, g)], 3) for g in GR} for s, e in enumerate(readers)},
            "rho": {e: {_key(g): round(model.rho[(s, g)], 4) for g in GR} for s, e in enumerate(readers)},
            "pi": {_key(v): round(p, 4) for v, p in model.pi.items()}}
