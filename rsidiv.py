"""RSI 1 h sous 30 puis divergence haussière RSI en 15 min : test sur une liste de cryptos.

Signal 1 : une bougie 1 h clôture avec un RSI 14 < 30 (après être revenu ≥ 30 : un épisode). On surveille 48 h.
Entrée : divergence haussière en 15 min pendant l'épisode : un creux (plus bas des 3 bougies avant et des 3 après) plus bas
que le creux précédent (1 h à 12 h avant), avec un RSI 15 min plus haut. Le creux n'est connu qu'après 3 bougies sans
nouveau plus bas : achat à l'ouverture de la bougie suivante (pas de regard vers le futur). Une entrée par épisode.
Sortie : objectif +2 / +3 / +4 / +5 % (ordre limite) ou stop −5 % (alarme puis vente au marché ; un gap sous le stop sort à
l'ouverture), sans limite de temps : on reste en position tant que ni l'un ni l'autre n'est touché. Dans une bougie, le stop
passe avant l'objectif. 0,1 % par ordre. Trades pas encore terminés à la fin des données : comptés à part (« en cours »).
Volume : plus gros volume 1 h pendant les heures à RSI < 30 (du signal jusqu'à l'achat), divisé par le volume 1 h moyen
des 7 jours avant le signal (connu avant l'achat)."""
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

import data
from setups import rsi

VERSION = 2
COST = 0.001
DAYS = 365
WIN = 48 * 4          # 48 h de surveillance après le signal 1 (bougies 15 min)
STOP = 0.05
TARGETS = (0.02, 0.03, 0.04, 0.05)
PIV = 3               # creux : plus bas des 3 bougies avant et des 3 après
GAP = (4, 48)         # creux précédent entre 1 h et 12 h avant
MIN_N = 30
TZ = "Europe/Paris"
DEFAULT = "AVAX, AERO, PLUME, UNI, TAO, NEAR, FET, ARB, ZEC, ETH, BTC, XRP, LTC, LINK, QNT"


def _net(px, E):
    return (px * (1 - COST) / (E * (1 + COST)) - 1) * 100


def _trade(o, h, l, f, E):
    """Pour chaque objectif : (résultat net %, motif, bougie de sortie), ou None si ni objectif ni stop touché (en cours).
    Achat à l'ouverture E de la bougie f, sans limite de temps."""
    S = E * (1 - STOP)
    oo, hh, ll = o[f:], h[f:], l[f:]
    js = np.flatnonzero(ll <= S)
    js = js[0] if len(js) else -1
    out = {}
    for t in TARGETS:
        T = E * (1 + t)
        jt = np.flatnonzero(hh >= T)
        jt = jt[0] if len(jt) else -1
        if js >= 0 and (jt < 0 or js <= jt):
            out[t] = (_net(S if js == 0 else min(oo[js], S), E), "stop", f + js)
        elif jt >= 0:
            out[t] = (_net(T if jt == 0 else max(oo[jt], T), E), "objectif", f + jt)
        else:
            out[t] = None
    return out


def _coin(sym, days):
    fx = (data.candles_binance, data.candles_gate, data.candles_okx)
    df, _ = data.candles(sym, "15m", (days + 5) * 96, fetchers=fx)
    if df is None or len(df) < 96 * 10: return None
    df = df[~df.index.duplicated()]
    idx = df.index
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    r15 = rsi(df.close).to_numpy()
    # RSI 1 h sur des heures complètes (4 bougies de 15 min), connu à la clôture de l'heure
    g = idx.floor("h")
    H = df.groupby(g).agg(c=("close", "last"), n=("close", "size"), v=("volume", "sum"))
    H = H[H.n == 4]
    # volume 1 h moyen des 7 jours (168 h complètes) AVANT chaque heure
    vbase = H.v.rolling(168, min_periods=120).mean().shift(1).to_numpy()
    hv = H.v.to_numpy()
    r1 = rsi(H.c)
    known = H.index + pd.Timedelta(hours=1)                 # heure de clôture
    # épisodes : 1re clôture 1 h < 30 après une clôture ≥ 30
    below = (r1 < 30).to_numpy()
    prev = np.r_[False, below[:-1]]
    st = below & ~prev
    starts, sbase = known[st], vbase[st]
    # minimum du RSI 1 h connu jusqu'à chaque instant (pour « plus c'est bas, mieux c'est »)
    r1v = r1.to_numpy()
    # creux 15 min confirmés
    n = len(c)
    piv = []
    for i in range(PIV, n - PIV):
        if l[i] < l[i - PIV:i].min() and l[i] <= l[i + 1:i + PIV + 1].min() and np.isfinite(r15[i]):
            piv.append(i)
    piv = np.array(piv, dtype=int)
    rows, live = [], []
    t_start = idx[-1] - pd.Timedelta(days=days)
    busy_until = -1
    for t0, vb in zip(starts, sbase):
        if t0 < t_start: continue
        k0 = idx.searchsorted(t0)                           # 1re bougie 15 min après la clôture de l'heure du signal
        kend = min(k0 + WIN, n)
        # creux dont la confirmation (i + 3) tombe dans la fenêtre
        cand = piv[(piv + PIV >= k0) & (piv + PIV < kend)]
        done = False
        for p2 in cand:
            if p2 + PIV + 1 <= busy_until: continue          # déjà en position sur cette crypto
            prevp = piv[(piv < p2) & (piv >= p2 - GAP[1]) & (piv <= p2 - GAP[0])]
            if not len(prevp): continue
            p1 = prevp[-1]
            if not (l[p2] < l[p1] and r15[p2] > r15[p1]): continue
            f = p2 + PIV + 1                                  # achat à l'ouverture après la confirmation
            tconf = idx[p2 + PIV] + pd.Timedelta(minutes=15)
            m = (known >= t0) & (known <= tconf)
            rmin = np.nanmin(r1v[m]) if m.any() else np.nan
            mb = m & below
            vol = hv[mb].max() / vb if mb.any() and vb > 0 else np.nan
            info = dict(crypto=sym, signal=t0, creux1=idx[p1], prix1=l[p1], rsi1=r15[p1], creux2=idx[p2], prix2=l[p2], rsi2=r15[p2],
                        rsi1h_min=rmin, vol=vol)
            if f >= n:
                live.append(dict(info, état="divergence confirmée : acheter à l'ouverture", prix=c[-1])); done = True; break
            E = o[f]
            X = _trade(o, h, l, f, E)
            r = dict(info, t=idx[f], E=E)
            for t, x in X.items():
                k = int(round(t * 100))
                r[f"r{k}"], r[f"m{k}"], r[f"d{k}"] = (x[0], x[1], (x[2] - f + 1) / 4) if x else (np.nan, "en cours", np.nan)
            rows.append(r)
            if any(x is None for x in X.values()):
                live.append(dict(info, état="en cours", t=idx[f], E=E)); busy_until = n
            else:
                busy_until = max(x[2] for x in X.values())
            done = True
            break
        if not done and kend >= n:
            mb = (known >= t0) & below
            live.append(dict(crypto=sym, signal=t0, état="RSI 1 h < 30 : surveiller une divergence 15 min",
                             rsi1h_min=np.nanmin(r1v[known >= t0]), fin=t0 + pd.Timedelta(hours=48),
                             vol=hv[mb].max() / vb if vb > 0 else np.nan))
    return pd.DataFrame(rows), live, (idx[-1] - idx[0]).days


def run(syms, days=DAYS, progress=None, workers=6):
    parts, live, miss, hist, done = [], [], [], {}, 0
    with ThreadPoolExecutor(workers) as pool:
        futs = [(s, pool.submit(_coin, s, days)) for s in syms]
        for s, fu in futs:
            try:
                out = fu.result()
            except Exception:
                out = None
            if out is None: miss.append(s)
            else:
                if len(out[0]): parts.append(out[0])
                live += out[1]; hist[s] = out[2]
            done += 1
            if progress: progress(done, len(futs))
    T = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(T):
        mid = T.t.min() + (T.t.max() - T.t.min()) / 2
        T["période"] = np.where(T.t < mid, "A", "B")
    return T, pd.DataFrame(live), miss, hist


def _agg(X, col):
    r = X[col].dropna().to_numpy()
    if not len(r): return dict(n=0, m=np.nan, win=np.nan, marge=np.nan)
    return dict(n=len(r), m=r.mean(), win=(r > 0).mean() * 100, marge=1.96 * r.std() / np.sqrt(len(r)) if len(r) > 1 else np.nan)


def _e(pct):
    """% par trade → € pour 10 € risqués (risque = stop de 5 %)."""
    return pct / (STOP * 100) * 10


def be(t):
    """% de gagnants nécessaire pour ne rien perdre : gain net à l'objectif contre perte nette au stop."""
    g, p = _net(1 + t, 1), -_net(1 - STOP, 1)
    return p / (g + p) * 100


def _grp(fl, z, X, col):
    def f(G):
        if not G["n"]: return "pas de trade"
        mg = f" ± {G['marge']:.2f}" if np.isfinite(G["marge"]) else ""
        return f"{G['m']:+.2f}{mg} % ({G['n']} trades, {G['win']:.0f} % gagnants)"
    return f"{fl}{z} : A {f(_agg(X[X['période'] == 'A'], col))} · B {f(_agg(X[X['période'] == 'B'], col))}"


def _vx(v):
    return f", volume ×{v:.1f}" if np.isfinite(v) else ""


def report(T, live, miss, hist):
    if not len(T): return "Aucun trade : pas de données ou pas de signal."
    a, b = T.t.min().tz_convert(TZ), T.t.max().tz_convert(TZ)
    L = [f"📉 RSI 1 h < 30 + DIVERGENCE 15 MIN · {T.crypto.nunique()} cryptos · {a:%d/%m/%y} → {b:%d/%m/%y} · {len(T)} trades",
         "Signal : clôture 1 h avec RSI < 30, puis dans les 48 h une divergence haussière RSI 15 min (creux plus bas, RSI plus haut), "
         "confirmée par 3 bougies sans nouveau plus bas → achat à l'ouverture suivante. Stop −5 %, objectif +2 à +5 % (ordre limite), "
         "pas de limite de temps (en position tant que ni l'un ni l'autre n'est touché). 0,1 % par ordre. "
         "A = 1re moitié (choix), B = 2de moitié (vérification).",
         "Seuil de rentabilité (frais compris, sortie au prix exact du stop) : il faut " + ", ".join(
             f"≈ {be(t):.0f} % de gagnants avec +{t * 100:.0f} %" for t in TARGETS) + ".", ""]
    L.append("RÉSULTAT PAR OBJECTIF (moyenne par trade, nette de frais)")
    best, bm = None, -1e9
    for t in TARGETS:
        k = int(round(t * 100)); col = f"r{k}"
        A, B = _agg(T[T["période"] == "A"], col), _agg(T[T["période"] == "B"], col)
        mot = T[f"m{k}"].value_counts(normalize=True) * 100
        du = T[f"d{k}"].dropna()
        ok = A["n"] >= MIN_N and B["n"] >= MIN_N
        flag = "⭐" if ok and A["m"] > 0 and B["m"] - B["marge"] > 0 else "✅" if ok and A["m"] > 0 and B["m"] > 0 else "  "
        L.append(f"{flag} +{t * 100:.0f} % : A {A['m']:+.2f} % ({A['win']:.0f} % gagnants, {A['n']}) · B {B['m']:+.2f} ± {B['marge']:.2f} % "
                 f"({B['win']:.0f} % gagnants, {B['n']}) · soit B {_e(B['m']):+.2f} € pour 10 € risqués · "
                 f"sorties : objectif {mot.get('objectif', 0):.0f} %, stop {mot.get('stop', 0):.0f} %, encore en cours {mot.get('en cours', 0):.0f} % · "
                 f"durée médiane {du.median():.0f} h, 1 fois sur 10 plus de {du.quantile(0.9) / 24:.0f} j")
        if ok and A["m"] > bm: best, bm = t, A["m"]
    if best is None:
        L.append("Pas assez de trades pour conclure (30 minimum par moitié).")
        best = 0.03
    col = f"r{int(round(best * 100))}"
    L += ["", f"PLUS LE RSI 1 H EST BAS, MIEUX C'EST ? (objectif +{best * 100:.0f} %, choisi sur A)"]
    T["_z"] = pd.cut(T.rsi1h_min, [-1, 20, 25, 30], labels=["RSI 1 h ≤ 20", "20 à 25", "25 à 30"])
    for z, X in T.groupby("_z", observed=True):
        L.append(_grp("• ", z, X, col))
    L += ["", f"VOLUME PENDANT LE RSI < 30 (plus grosse bougie 1 h ÷ volume 1 h moyen des 7 jours d'avant, objectif +{best * 100:.0f} %)"]
    T["_v"] = pd.cut(T.vol, [0, 2, 4, np.inf], right=False, labels=["moins de 2 fois", "2 à 4 fois", "4 fois ou plus"])
    for z, X in T.groupby("_v", observed=True):
        A, B = _agg(X[X["période"] == "A"], col), _agg(X[X["période"] == "B"], col)
        fl = "✅ " if A["n"] >= MIN_N and B["n"] >= MIN_N and A["m"] > 0 and B["m"] > 0 else "• "
        L.append(_grp(fl, z, X, col))
    nv = int(T.vol.isna().sum())
    if nv: L.append(f"   ({nv} trade{'s' if nv > 1 else ''} sans volume de référence : début d'historique)")
    L += ["", f"PAR CRYPTO (objectif +{best * 100:.0f} %, toute la période)"]
    for s, X in sorted(T.groupby("crypto"), key=lambda x: -x[1][col].mean()):
        g = _agg(X, col)
        L.append(f"• {s} : {g['n']} trades · {g['win']:.0f} % gagnants · {g['m']:+.2f} % par trade · historique {hist.get(s, 0)} j")
    # exemple réel : le dernier trade
    r = T[T[col].notna()].sort_values("t").iloc[-1]
    L += ["", "EXEMPLE RÉEL (dernier trade du test)",
          f"{r.crypto} · signal RSI 1 h < 30 le {r.signal.tz_convert(TZ):%d/%m %H:%M} (minimum {r.rsi1h_min:.0f}{_vx(r.vol)}) · creux 1 {r.creux1.tz_convert(TZ):%d/%m %H:%M} "
          f"à {r.prix1:.6g} (RSI 15 min {r.rsi1:.0f}) · creux 2 {r.creux2.tz_convert(TZ):%d/%m %H:%M} à {r.prix2:.6g} (RSI 15 min {r.rsi2:.0f}) · "
          f"achat {r.t.tz_convert(TZ):%d/%m %H:%M} à {r.E:.6g} · stop {r.E * (1 - STOP):.6g} · résultat +{best * 100:.0f} % visé : "
          f"{r[col]:+.2f} % ({r['m' + col[1:]]})"]
    if len(live):
        L += ["", "AUJOURD'HUI"]
        for x in live.itertuples():
            if x.état.startswith("RSI"):
                L.append(f"• {x.crypto} : RSI 1 h < 30 depuis le {x.signal.tz_convert(TZ):%d/%m %H:%M} (min {x.rsi1h_min:.0f}{_vx(x.vol)}) · "
                         f"surveiller une divergence 15 min jusqu'au {x.fin.tz_convert(TZ):%d/%m %H:%M}")
            elif x.état.startswith("divergence"):
                L.append(f"• {x.crypto} : ➜ divergence confirmée (creux {x.prix2:.6g}, RSI 15 min {x.rsi1:.0f} → {x.rsi2:.0f}) : acheter vers {x.prix:.6g}, "
                         f"stop {x.prix * (1 - STOP):.6g}, objectif +{best * 100:.0f} % = {x.prix * (1 + best):.6g}")
            else:
                L.append(f"• {x.crypto} : position du test en cours depuis le {x.t.tz_convert(TZ):%d/%m %H:%M} à {x.E:.6g} · "
                         f"stop {x.E * (1 - STOP):.6g} · objectif +{best * 100:.0f} % = {x.E * (1 + best):.6g}")
    if miss: L += ["", "Sans données : " + ", ".join(miss)]
    return "\n".join(L)
