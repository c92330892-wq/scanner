"""Stratégie « gain quotidien » : entrées sur niveaux (repli Fibonacci, FVG 4 h, mèche sous le plus bas de la veille), et
comparaison de 10 façons de prendre les bénéfices, dont celles qui laissent courir les gains.

Bougies 1 h sur 1 an, top 300. Pas de regard vers le futur : chaque niveau est connu au moment où l'ordre est posé
(périodes terminées : veille, semaine et mois précédents, bougies 4 h clôturées). Dans une bougie, le stop passe avant
l'objectif ; un gap sous le stop sort à l'ouverture. 0,1 % par ordre. Résultats en € pour 10 € risqués.
A = 1re moitié de l'année (choix), B = 2de moitié (vérification)."""
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

import data

VERSION = 1
COST = 0.001
DAYS = 365
HOLD = 336            # durée max d'un trade : 14 jours
WAIT = 48             # ordre limite posé 48 h
MIN_N = 60
START = 1000.0
TZ = "Europe/Paris"

ENTRIES = {"fib": "repli Fibonacci 0,618 d'une impulsion ≥ 10 % en 3 jours (stop sous 0,786)",
           "fvg": "retour au milieu d'un FVG 4 h haussier (stop sous le FVG)",
           "pdl": "mèche sous le plus bas de la veille puis clôture 1 h au-dessus (achat à l'ouverture suivante, stop sous la mèche)"}
EXITS = {"r2": "objectif fixe +2× le risque (référence : coupe vite)",
         "ext": "extension Fibonacci 1,618 de l'impulsion",
         "liq": "plus haut de la veille / semaine / mois (PDH, PWH, PMH) au-dessus",
         "fvgb": "bas du FVG 4 h baissier au-dessus (sinon stop suiveur ATR)",
         "chand": "stop suiveur : plus haut atteint − 3 ATR 1 h",
         "g236": "rendre 23,6 % de la hausse (stop suiveur Fibonacci)",
         "g382": "rendre 38,2 % de la hausse",
         "g500": "rendre 50 % de la hausse",
         "ema4": "cassure de tendance : clôture 4 h sous sa moyenne 20",
         "mix": "moitié au PDH / PWH / PMH, puis stop à l'entrée et rendre 38,2 % sur le reste"}
FILTERS = {"tous": "tous les signaux", "tend": "crypto au-dessus de sa moyenne 50 j", "tend_btc": "crypto > moyenne 50 j et BTC > moyenne 200 j"}


# ---------- niveaux connus à chaque heure ----------
def _levels(df):
    idx = df.index
    day = idx.floor("D")
    wk = day - pd.to_timedelta(day.weekday, unit="D")
    mo = day - pd.to_timedelta(day.day - 1, unit="D")
    out = {}
    for name, key, col, f in (("PDH", day, "high", "max"), ("PDL", day, "low", "min"), ("PWH", wk, "high", "max"), ("PMH", mo, "high", "max")):
        g = df[col].groupby(key).agg(f)
        out[name] = g.shift(1).reindex(key).to_numpy()          # période précédente, terminée
    dc = df.close.groupby(day).last()
    ema = dc.ewm(span=50, adjust=False, min_periods=50).mean()
    out["tend"] = (dc > ema).shift(1).reindex(day).fillna(False).to_numpy(dtype=bool)
    return out


def _four(df):
    """Bougies 4 h complètes (4 heures présentes) et leur position dans les bougies 1 h."""
    g = df.index.floor("4h")
    q = df.groupby(g).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"), n=("close", "size"))
    q = q[q.n == 4]
    q["end"] = q.index + pd.Timedelta(hours=4)
    q["k"] = df.index.searchsorted(q.end - pd.Timedelta(hours=1))      # dernière heure de la bougie 4 h
    tr = np.maximum(q.h - q.l, np.maximum((q.h - q.c.shift()).abs(), (q.l - q.c.shift()).abs()))
    q["atr"] = tr.rolling(14, min_periods=5).mean()
    q["ema20"] = q.c.ewm(span=20, adjust=False, min_periods=20).mean()
    return q


# ---------- gestion d'un trade (bougies à partir de celle de l'entrée) ----------
def _first(m, s=0):
    i = np.flatnonzero(m[s:])
    return int(i[0]) + s if len(i) else -1


def _tgt(o, h, l, E, S0, T):
    """Objectif fixe T et stop S0. Renvoie (prix, indice, 'stop'/'obj') ou None."""
    js = _first(l <= S0)
    jt = _first(h >= T, 1) if np.isfinite(T) else -1
    if js >= 0 and (jt < 0 or js <= jt): return (S0 if js == 0 else min(o[js], S0)), js, "stop"
    if jt >= 0: return max(o[jt], T), jt, "obj"
    return None


def _tops(h, c, E):
    """Plus haut atteint AVANT chaque bougie (la bougie d'entrée compte pour max(E, sa clôture) : son plus haut peut précéder l'achat)."""
    hh = h.copy(); hh[0] = max(E, c[0])
    top = np.maximum.accumulate(hh)
    return np.r_[E, top[:-1]]


def _trail(o, l, st):
    j = _first(l <= st)
    if j >= 0: return (st[0] if j == 0 else min(o[j], st[j])), j, "suiveur"
    return None


def _give(h, c, E, S0, R, g):
    pt = _tops(h, c, E)
    st = np.where(pt >= E + R, pt - g * (pt - E), S0)
    return np.maximum(st, S0)


def _exits(o, h, l, c, brk, E, S0, T, atr, full):
    """Résultat de chaque sortie : {nom: (R net, indice de sortie)}. full = fenêtre de 14 j complète (sinon trade non terminé)."""
    R = E - S0
    rpct = R / E
    net = lambda px: (px * (1 - COST) / (E * (1 + COST)) - 1) / rpct
    out = {}

    def done(name, r):
        if r is not None: out[name] = (net(r[0]), r[1])
        elif full: out[name] = (net(c[-1]), len(c) - 1)

    done("r2", _tgt(o, h, l, E, S0, E + 2 * R))
    done("ext", _tgt(o, h, l, E, S0, T["ext"]))
    done("liq", _tgt(o, h, l, E, S0, T["liq"] if np.isfinite(T["liq"]) else T["ext"]))
    ch = np.maximum(S0, _tops(h, c, E) - 3 * atr)
    done("chand", _trail(o, l, ch))
    done("fvgb", _tgt(o, h, l, E, S0, T["fvgb"]) if np.isfinite(T["fvgb"]) else _trail(o, l, ch))
    for g, nm in ((0.236, "g236"), (0.382, "g382"), (0.5, "g500")):
        done(nm, _trail(o, l, _give(h, c, E, S0, R, g)))
    # cassure de tendance 4 h : sortie à l'ouverture qui suit la clôture 4 h sous la moyenne 20 ; stop avant
    ib = _first(brk)
    js = _first(l <= S0)
    if js >= 0 and (ib < 0 or js <= ib): done("ema4", (S0 if js == 0 else min(o[js], S0), js))
    elif ib >= 0 and ib + 1 < len(o): done("ema4", (o[ib + 1], ib + 1))
    else: done("ema4", None)
    # mixte : moitié au niveau de liquidité, puis stop à l'entrée et rendre 38,2 % sur le reste
    Tl = T["liq"] if np.isfinite(T["liq"]) else T["ext"]
    r1 = _tgt(o, h, l, E, S0, Tl)
    if r1 is not None and r1[2] == "stop":
        out["mix"] = (net(r1[0]), r1[1])
    elif r1 is not None:
        j = r1[1]
        o2, h2, l2 = o[j:], h[j:], l[j:]
        pt = np.maximum.accumulate(np.r_[max(Tl, E), h2[1:]])
        pt = np.r_[max(Tl, E), pt[:-1]]                     # plus haut connu avant chaque bougie (objectif atteint)
        st = np.maximum(E, pt - 0.382 * (pt - E))
        st[0] = -np.inf                                     # bougie de l'objectif : pas de sortie de la 2de moitié
        r2 = _trail(o2, l2, st)
        if r2 is not None: out["mix"] = ((net(r1[0]) + net(r2[0])) / 2, j + r2[1])
        elif full: out["mix"] = ((net(r1[0]) + net(c[-1])) / 2, len(c) - 1)
    elif full:
        out["mix"] = (net(c[-1]), len(c) - 1)
    return out


# ---------- une crypto ----------
def _coin(sym, days, btc_ok, t_start):
    fx = (data.candles_binance, data.candles_gate, data.candles_okx)
    df, _ = data.candles(sym, "1h", (days + 40) * 24, fetchers=fx)
    if df is None or len(df) < 24 * 40: return None
    df = df[~df.index.duplicated()]
    idx = df.index
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(c)
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
    atr = pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy()
    LV = _levels(df)
    Q = _four(df)
    brk = np.zeros(n, bool)
    ok4 = Q.ema20.notna().to_numpy()
    kk = Q.k.to_numpy()
    brk[kk[ok4 & (Q.c < Q.ema20).to_numpy()]] = True
    bday = idx.floor("D")
    bok = np.array([btc_ok.get(d, False) for d in bday])
    q4 = Q.reset_index(drop=True)
    # FVG 4 h baissiers (haut de la bougie j sous le bas de j-2, 3 bougies consécutives) : bas, haut, heure connue, heure comblée
    qh, ql, qk, qe = q4.h.to_numpy(), q4.l.to_numpy(), q4.k.to_numpy(), q4.end.to_numpy()
    fb = [(qh[j], ql[j - 2], qk[j]) for j in range(2, len(q4))
          if qh[j] < ql[j - 2] and qe[j] - qe[j - 2] == np.timedelta64(8, "h")]
    fb_bot = np.array([x[0] for x in fb]); fb_k = np.array([x[2] for x in fb], dtype=int)
    fb_fill = np.array([(lambda i: kj + 1 + i if i >= 0 else 10 ** 9)(_first(h[kj + 1:] >= top)) for _, top, kj in fb], dtype=int)

    def targets(k, E, R, Lo, Hi):
        T = {"ext": max(Lo + 1.618 * (Hi - Lo), E + R)}
        lv = [x for x in (LV["PDH"][k], LV["PWH"][k], LV["PMH"][k], Hi) if np.isfinite(x) and x >= E + R]
        T["liq"] = min(lv) if lv else np.nan
        # FVG 4 h baissiers des 30 derniers jours, clôturés avant k et pas encore comblés jusqu'en haut à k
        T["fvgb"] = np.nan
        if len(fb):
            m = (fb_k <= k) & (fb_k >= k - 720) & (fb_fill > k) & (fb_bot >= E + R)
            if m.any(): T["fvgb"] = fb_bot[m].min()
        return T

    setups = []          # (type, k de pose, prix limite ou None si au marché, stop, Lo, Hi, annulation au-dessus)
    last = {"fib": -10 ** 9, "fvg": -10 ** 9, "pdl": -10 ** 9}
    kmin = idx.searchsorted(t_start)
    # 1. repli Fibonacci : plus haut confirmé (plus haut des 72 h d'avant et des 3 h d'après), impulsion ≥ 10 %
    hmax = pd.Series(h).rolling(76, min_periods=76).max().shift(-3).to_numpy()
    for k in range(max(kmin, 76), n - 3):
        if h[k] != hmax[k] or k + 3 - last["fib"] < 24: continue
        w = l[k - 72:k + 1]
        Lo = w.min(); Hi = h[k]
        if not (Lo > 0 and Hi / Lo - 1 >= 0.10): continue
        E = Hi - 0.618 * (Hi - Lo); S0 = Hi - 0.786 * (Hi - Lo)
        if c[k + 3] <= S0: continue
        setups.append(("fib", k + 3, E, S0, Lo, Hi, Hi)); last["fib"] = k + 3
    # 2. FVG 4 h haussier : bas de la bougie j au-dessus du haut de j-2, écart ≥ 1 %, bougie du milieu ample (≥ 1,5 ATR 4 h)
    for j in range(2, len(q4)):
        kj = int(q4.k.iat[j])
        if kj < kmin or kj - last["fvg"] < 24 or kj >= n - 1: continue
        if q4.n.iat[j - 2] != 4: continue
        b, t = q4.h.iat[j - 2], q4.l.iat[j]
        body = q4.c.iat[j - 1] - q4.o.iat[j - 1]
        a4 = q4.atr.iat[j - 1]
        if not (t > b * 1.01 and np.isfinite(a4) and body >= 1.5 * a4): continue
        if q4.end.iat[j - 1] != q4.end.iat[j] - pd.Timedelta(hours=4) or q4.end.iat[j - 2] != q4.end.iat[j] - pd.Timedelta(hours=8): continue
        lo72, hi72 = l[max(0, kj - 72):kj + 1].min(), h[max(0, kj - 72):kj + 1].max()
        setups.append(("fvg", kj, (b + t) / 2, b * 0.997, lo72, hi72, np.inf)); last["fvg"] = kj
    # 3. mèche sous le plus bas de la veille puis clôture au-dessus : achat à l'ouverture suivante
    for k in range(kmin, n):
        pdl = LV["PDL"][k]
        if not np.isfinite(pdl) or not (l[k] < pdl < c[k]) or bday[k] == bday[max(last["pdl"], 0)] and last["pdl"] >= 0: continue
        S0 = l[k] - 0.25 * atr[k]
        lo72, hi72 = l[max(0, k - 72):k + 1].min(), h[max(0, k - 72):k + 1].max()
        setups.append(("pdl", k, None, S0, lo72, hi72, np.inf)); last["pdl"] = k

    rows, pend = [], []
    for typ, k, lim, S0, Lo, Hi, cancel in setups:
        if lim is None:                                     # au marché à l'ouverture suivante
            f, E = k + 1, o[k + 1]
            if f >= n:
                pend.append(dict(crypto=sym, type=typ, prix=c[k], stop=S0, t=idx[k], tend=bool(LV["tend"][k]), btc=bool(bok[k]))); continue
        else:
            f, E = -1, np.nan
            for i in range(k + 1, min(k + 1 + WAIT, n)):
                if l[i] <= lim:
                    f, E = i, min(o[i], lim); break
                if h[i] > cancel: break                     # nouveau plus haut avant l'achat : impulsion à recalculer
            if f < 0:
                end_ok = k + WAIT >= n and h[k + 1:n].max(initial=-np.inf) <= cancel
                if end_ok: pend.append(dict(crypto=sym, type=typ, limite=lim, stop=S0, t=idx[k], expire=idx[k] + pd.Timedelta(hours=WAIT),
                                            tend=bool(LV["tend"][k]), btc=bool(bok[k])))
                continue
        if not (np.isfinite(E) and E > S0 > 0): continue
        R = E - S0
        if R / E < 0.004: continue                          # stop collé à l'entrée : non tradable (frais)
        T = targets(k, E, R, Lo, Hi)
        e = min(f + HOLD, n - 1)
        full = f + HOLD <= n - 1
        X = _exits(o[f:e + 1], h[f:e + 1], l[f:e + 1], c[f:e + 1], brk[f:e + 1], E, S0, T, atr[k], full)
        if not X: continue
        r = dict(crypto=sym, type=typ, t=idx[f], tpose=idx[k], E=E, rpct=R / E * 100, tend=bool(LV["tend"][k]), btc=bool(bok[k]))
        for nm, (res, j) in X.items():
            r[nm] = res; r["tx_" + nm] = idx[f + j] + pd.Timedelta(hours=1)
        rows.append(r)
    return pd.DataFrame(rows), pend          # tableau compact par crypto (mémoire limitée sur le serveur)


def run(n=300, days=DAYS, progress=None, workers=8):
    M, _src = data.market_caps(n)
    b, _ = data.candles("BTC", "1d", days + 260)
    btc_ok = {}
    if b is not None:
        sma = b.close.rolling(200, min_periods=200).mean()
        ok = (b.close > sma).shift(1)                       # veille terminée
        btc_ok = {d.floor("D"): bool(v) for d, v in ok.items() if v == v}
    t_start = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(days=days)
    parts, pend, miss, done = [], [], [], 0
    with ThreadPoolExecutor(workers) as pool:
        futs = [(s, pool.submit(_coin, s, days, btc_ok, t_start)) for s in M.crypto]
        for s, fu in futs:
            try:
                out = fu.result()
            except Exception:
                out = None
            if out is None: miss.append(s)
            else:
                if len(out[0]): parts.append(out[0])
                pend += out[1]
            done += 1
            if progress: progress(done, len(futs))
    S = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(S):
        mid = S.t.min() + (S.t.max() - S.t.min()) / 2
        S["période"] = np.where(S.t < mid, "A", "B")
    return S, pd.DataFrame(pend), len(M) - len(miss), miss


# ---------- analyse ----------
def _sel(S, typ, flt):
    X = S[S.type == typ]
    if flt == "tend": X = X[X.tend]
    if flt == "tend_btc": X = X[X.tend & X.btc]
    return X


def _agg(X, ex):
    X = X[X[ex].notna()]
    if not len(X): return dict(n=0, w=0, m=np.nan, win=np.nan, big=np.nan, marge=np.nan, gw=np.nan)
    hr = X.t.dt.floor("h")
    w = 1 / hr.map(hr.value_counts()).to_numpy()
    r = X[ex].to_numpy() * 10                               # € pour 10 € risqués
    return dict(n=len(X), w=w.sum(), m=np.average(r, weights=w), win=np.average(r > 0, weights=w) * 100,
                big=np.average(r >= 50, weights=w) * 100, gw=r[r > 0].mean() if (r > 0).any() else np.nan,
                marge=1.96 * r.std() / np.sqrt(w.sum()) if w.sum() > 1 else np.nan)


def table(S):
    """Chaque entrée × filtre × sortie : A et B."""
    out = []
    for typ in ENTRIES:
        for flt in FILTERS:
            X = _sel(S, typ, flt)
            for ex in EXITS:
                a, b = _agg(X[X["période"] == "A"], ex), _agg(X[X["période"] == "B"], ex)
                out.append(dict(entrée=typ, filtre=flt, sortie=ex, **{f"{k} A": v for k, v in a.items()}, **{f"{k} B": v for k, v in b.items()}))
    T = pd.DataFrame(out)
    T["ok"] = (T["w A"] >= MIN_N) & (T["w B"] >= MIN_N)
    T["tient"] = T.ok & (T["m A"] > 0) & (T["m B"] > 0)
    T["solide"] = T.tient & (T["m B"] - T["marge B"] > 0)
    return T


def portfolio(S, typ, flt, ex, risk=0.02, maxpos=5, cap=0.3):
    """Capital de 1000 $, gains réinvestis, risque fixe en % du capital, 5 positions max, 1 par crypto.
    Gains comptés le jour de la sortie (heure de Paris)."""
    X = _sel(S, typ, flt)
    X = X[X[ex].notna()].sort_values("t")
    eq, opn, pnl = START, [], []
    for r in X.itertuples():
        t = r.t
        for p in sorted([p for p in opn if p[0] <= t], key=lambda p: p[0]):
            eq += p[2]; pnl.append((p[0], p[2])); opn.remove(p)
        if len(opn) >= maxpos or any(p[3] == r.crypto for p in opn): continue
        cash = eq - sum(p[1] for p in opn)
        rp = r.rpct / 100
        usd = min(eq * risk / rp, eq * cap, cash)
        if usd <= 0.01 * eq: continue
        opn.append((getattr(r, "tx_" + ex), usd, usd * getattr(r, ex) * rp, r.crypto))
    for p in sorted(opn, key=lambda p: p[0]):
        eq += p[2]; pnl.append((p[0], p[2]))
    if not len(X): return None
    P = pd.DataFrame(pnl, columns=["t", "pnl"])
    days = pd.date_range(X.t.min().tz_convert(TZ).floor("D"), X.t.max().tz_convert(TZ).floor("D"), freq="D")
    D = P.groupby(P.t.dt.tz_convert(TZ).dt.floor("D")).pnl.sum().reindex(days, fill_value=0.0)
    E = START + D.cumsum()
    mid = len(D) // 2
    return dict(final=eq, mult=eq / START, dd=((E / E.cummax()).min() - 1) * 100, jour=D.mean(), med=D.median(),
                j10=(D >= 10).mean() * 100, j50=(D >= 50).mean() * 100, j0=(D == 0).mean() * 100, jneg=(D < 0).mean() * 100,
                A=(E.iloc[mid] / START - 1) * 100, B=(E.iloc[-1] / E.iloc[mid] - 1) * 100, n=len(P),
                pire_jour=D.min(), meilleur_jour=D.max(), D=D)


def best(T):
    """Meilleure combinaison choisie sur A seulement."""
    X = T[T.ok].sort_values("m A", ascending=False)
    return X.iloc[0] if len(X) else None


def _px(v):
    return "–" if not np.isfinite(v) else np.format_float_positional(v, precision=4, unique=False, fractional=False, trim="-")


def _f(x):
    return "–" if not np.isfinite(x) else f"{x:+.2f}"


def report(S, T, pend, nread, risk=0.02):
    a, b = S.t.min().tz_convert(TZ), S.t.max().tz_convert(TZ)
    L = [f"⚡ GAIN QUOTIDIEN · bougies 1 h · {nread} cryptos · {a:%d/%m/%y} → {b:%d/%m/%y} · {len(S)} trades possibles",
         "Entrées sur niveaux (ordre limite posé 48 h, ou au marché pour la mèche sous le plus bas de la veille), stop sur invalidation du niveau, "
         "14 jours max, 0,1 % par ordre. € pour 10 € risqués. A = 1re moitié (choix), B = 2de moitié (vérification). "
         "✅ = positif sur A et B · ⭐ = positif même au bas de la marge d'erreur (±, 95 %). « ≥ +50 € » = trades qui ont rapporté 5× le risque ou plus.", ""]
    for typ, lab in ENTRIES.items():
        X = T[(T.entrée == typ) & (T.filtre == "tous")]
        if not X.ok.any():
            L.append(f"━━ {lab} : pas assez de trades"); continue
        L.append(f"━━ ENTRÉE : {lab} · {int(X['n A'].max() + X['n B'].max())} trades")
        for _, r in X.sort_values("m A", ascending=False).iterrows():
            if not r.ok: continue
            L.append(f"{'⭐' if r.solide else '✅' if r.tient else '  '} {EXITS[r.sortie]} : A {_f(r['m A'])} € · B {_f(r['m B'])} ± {r['marge B']:.1f} € "
                     f"({r['win B']:.0f} % gagnants, gain moyen des gagnants {r['gw B']:+.1f} €, ≥ +50 € : {r['big B']:.1f} %)")
        L.append("")
    L.append("FILTRE TENDANCE (meilleure sortie de chaque entrée choisie sur A)")
    for typ, lab in ENTRIES.items():
        parts = []
        for flt, fl in FILTERS.items():
            X = T[(T.entrée == typ) & (T.filtre == flt) & T.ok]
            if not len(X):
                Y = T[(T.entrée == typ) & (T.filtre == flt)]
                parts.append(f"{fl} → pas assez de trades (A {Y['n A'].max():.0f} / B {Y['n B'].max():.0f})"); continue
            r = X.sort_values("m A", ascending=False).iloc[0]
            parts.append(f"{fl} → {EXITS[r.sortie].split(' (')[0]} : A {_f(r['m A'])} € · B {_f(r['m B'])} ± {r['marge B']:.1f} € ({r['n B']:.0f})")
        L.append(f"• {typ} : " + (" | ".join(parts) if parts else "pas assez de trades"))
    bst = best(T)
    L += ["", "MEILLEUR CHOIX (sur A seulement) → vérifié sur B"]
    if bst is None:
        L.append("Aucune combinaison avec assez de trades.")
        return "\n".join(L)
    L.append(f"{ENTRIES[bst.entrée]} · {FILTERS[bst.filtre]} · sortie : {EXITS[bst.sortie]}")
    L.append(f"A {_f(bst['m A'])} € · B {_f(bst['m B'])} ± {bst['marge B']:.1f} € pour 10 € risqués "
             f"→ {'⭐ tient sur B même au bas de la marge' if bst.solide else '✅ positif sur B mais dans la marge d’erreur' if bst.tient else '❌ ne tient pas sur B'}")
    L += ["", f"OBJECTIF 10–50 $ PAR JOUR : 1000 $ au départ, gains réinvestis, risque {risk * 100:.0f} % par trade, 5 positions max"]
    for lab, ex in (("meilleur choix", bst.sortie), ("même entrée, objectif fixe +2× (référence)", "r2")):
        P = portfolio(S, bst.entrée, bst.filtre, ex, risk)
        if P is None: continue
        fin = f"{P['final']:,.0f}".replace(",", " ")
        L.append(f"• {lab} : {fin} $ (x{P['mult']:.2f}) · pire baisse {P['dd']:.0f} % · 1re moitié {P['A']:+.0f} % · 2de {P['B']:+.0f} % · "
                 f"{P['n']} trades")
        L.append(f"  par jour : moyenne {P['jour']:+.1f} $ · ≥ +10 $ : {P['j10']:.0f} % des jours · ≥ +50 $ : {P['j50']:.0f} % · "
                 f"sans trade clôturé : {P['j0']:.0f} % · en perte : {P['jneg']:.0f} % · pire jour {P['pire_jour']:+.0f} $ · meilleur {P['meilleur_jour']:+.0f} $")
    if len(pend):
        Pd = _sel(pend, bst.entrée, bst.filtre)
        L += ["", f"ORDRES EN COURS SELON LE MEILLEUR CHOIX ({len(Pd)})"]
        for p in Pd.itertuples():
            if p.type == "pdl": L.append(f"• {p.crypto} : acheter au marché (vers {_px(p.prix)}) · stop {_px(p.stop)}")
            else: L.append(f"• {p.crypto} : ordre limite {_px(p.limite)} jusqu'au {p.expire.tz_convert(TZ):%d/%m %H h} · stop {_px(p.stop)}")
        L.append(f"  sortie : {EXITS[bst.sortie]}" if len(Pd) else "  aucun ordre à poser aujourd'hui")
    return "\n".join(L)
