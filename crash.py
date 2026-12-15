"""Reprise après crash : une crypto chute d'au moins 20 % en 24 h, continue de baisser lentement, une divergence
haussière RSI 30 min s'installe, puis le prix casse sa droite de tendance baissière → achat.

Règle (tout est connu à la clôture de la bougie qui décide ; achat à l'ouverture de la bougie suivante) :
- crash : clôture 30 min au moins 20 % sous le plus haut des 24 h d'avant (bougie K) ;
- surveillance : les 4 jours qui suivent K ;
- creux 1 : la bougie au RSI 30 min le plus bas dans les 24 h après K, RSI < 30 (connu une fois ces 24 h finies :
  l'achat vient donc au plus tôt 24 h après le crash) ;
- creux 2 : la clôture la plus basse depuis le creux 1 + 12 h, plus basse que celle du creux 1, avec un RSI au moins
  5 points plus haut (la divergence) ;
- droite : depuis le plus haut des bougies entre le creux 1 et le creux 2 (1er sommet), la droite descendante qui
  passe au-dessus de tous les plus hauts à partir de 2 h après lui et touche un 2e sommet : comme on la trace à la main ;
- cassure : 1re clôture 30 min au-dessus de cette droite (toutes les bougies d'avant sont dessous), après le creux 2 ;
- stop : sous le bas du creux 2 (−1 %), entre −2 % et −8 % du prix d'achat ; ou −5 % fixe (comparaison) ;
- objectifs : +5 %, +10 %, moitié +5 % / moitié +10 %, et remontée de 25 % ou 50 % de la chute
  (du plus bas depuis le crash vers le plus haut d'avant le crash).
Le stop et les objectifs sont suivis en bougies 15 min. 0,1 % de frais par ordre.
"""
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

import data
from setups import rsi
from rsidiv import _trade, _net, _agg, _dur, COST, SLIP, NO_TRADE, TZ

VERSION = 1
DAYS = 365
NB = 2                      # bougies 30 min par heure
CHUTE = 20                  # % sous le plus haut des 24 h
WIN = 4 * 24 * NB           # surveillance : 4 jours après le crash
H24 = 24 * NB
ECART = 12 * NB             # creux 2 au moins 12 h après le creux 1
ESP = 2 * NB                # 2e sommet de la droite au moins 2 h après le 1er
RSI_C1 = 30
RSI_ECART = 5
MARGE, SMIN, SMAX = 0.01, 0.02, 0.08
FIX = (0.05, 0.10)
RET = (0.25, 0.50)
STOPS = {"creux": "stop sous le creux 2 (−1 %, entre −2 et −8 %)", "s5": "stop −5 % fixe"}
KEYS = {"5": "+5 %", "10": "+10 %", "mix": "moitié +5 % / moitié +10 %", "g25": "remontée de 25 % de la chute",
        "g50": "remontée de 50 % de la chute"}
MAIN = ("creux", "mix")     # règle fixée d'avance pour le verdict (le reste : pour comparer)
MIN_N = 30


def _coin(sym, days, decal=0):
    fx = (data.candles_binance, data.candles_gate, data.candles_okx)
    df, _ = data.candles(sym, "15m", (days + decal + 10) * 96, fetchers=fx)
    if df is None: raise ValueError("aucune bougie 15 min reçue (Binance, Gate et OKX injoignables ou limite de requêtes)")
    if len(df) < 96 * 10: raise ValueError(f"seulement {len(df) / 96:.0f} jours de bougies 15 min")
    d15 = df[~df.index.duplicated()]
    Ti = d15.index
    To, Th, Tl = (d15[k].to_numpy() for k in ("open", "high", "low"))
    D = d15.groupby(Ti.floor("30min")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                           close=("close", "last"), nb=("close", "size"))
    D = D[D.nb == 2]                                     # bougies 30 min complètes
    idx = D.index
    o, h, l, c = (D[k].to_numpy() for k in ("open", "high", "low", "close"))
    r = rsi(D.close).to_numpy()
    n = len(c)
    B = pd.Timedelta(minutes=30)
    # plus haut des 24 h jusqu'à la bougie incluse (connu à sa clôture)
    hh = pd.Series(h, index=idx).rolling("24h").max().to_numpy()
    drop = c / hh - 1
    t_end = idx[-1] - pd.Timedelta(days=decal)
    t_start = t_end - pd.Timedelta(days=days)

    def setup(K, j):
        """Divergence et droite connues à l'ouverture de la bougie j (bougies jusqu'à j − 1) : dict ou None."""
        # creux 1 : RSI le plus bas des 24 h après le crash, connu une fois ces 24 h finies (sinon on prendrait une bougie
        # en plein milieu du crash, avant le vrai plus bas)
        e1 = K + H24
        if j - 1 <= e1 or e1 >= n: return None
        rr = r[K:e1 + 1]
        if np.isnan(rr).all(): return None
        c1 = K + int(np.nanargmin(rr))
        if not r[c1] < RSI_C1: return None
        a2 = c1 + ECART
        if a2 > j - 1: return None
        c2 = a2 + int(np.argmin(c[a2:j]))
        if not (c[c2] < c[c1] and np.isfinite(r[c2]) and r[c2] >= r[c1] + RSI_ECART): return None
        if c1 + 1 > c2: return None
        pa = c1 + 1 + int(np.argmax(h[c1 + 1:c2 + 1]))
        if pa + ESP > j - 1: return None
        # droite de résistance tracée depuis le 1er sommet : la moins pentue qui reste au-dessus de tous les plus hauts
        # à partir de 2 h après ce sommet et jusqu'à la bougie j − 1 (les bougies collées au sommet sont ignorées, comme
        # quand on trace à la main) ; elle s'appuie sur un 2e sommet pb et doit descendre
        qs = np.arange(pa + ESP, j)
        sl = (h[qs] - h[pa]) / (qs - pa)
        pb = int(qs[int(np.argmax(sl))])
        if not sl.max() < 0: return None
        line = lambda q: h[pa] + (h[pb] - h[pa]) * (q - pa) / (pb - pa)
        return dict(c1=c1, c2=c2, pa=pa, pb=pb, line=line)

    rows, evs, live = [], [], []
    busy = {v: -1 for v in STOPS}                        # dernière bougie 15 min de sortie, par stop
    K = 0
    while True:
        cand = np.flatnonzero((drop[K:] <= -CHUTE / 100) & (idx[K:] >= t_start) & (idx[K:] <= t_end))
        if not len(cand): break
        K = K + int(cand[0])
        H0 = hh[K]
        kend = min(K + WIN, n)
        ev = dict(crypto=sym, crash=idx[K], chute=drop[K] * 100, état="pas de divergence ni de cassure en 4 jours")
        got = None
        for j in range(K + H24 + 2, kend):
            s = setup(K, j)
            if s is None: continue
            if c[j] > s["line"](j) and c[j - 1] <= s["line"](j - 1):
                got = (j, s); break
        if got is None and kend >= n:
            ev["état"] = "en cours (surveillance pas finie)"
            s = setup(K, n)
            live.append(dict(crypto=sym, crash=idx[K], chute=drop[K] * 100, fin=idx[K] + B * WIN,
                             div=s is not None, droite=s["line"](n) if s else np.nan, prix=c[-1],
                             c1=idx[s["c1"]] if s else None, c2=idx[s["c2"]] if s else None))
        if got is not None:
            j, s = got
            f = j + 1
            ev["état"] = "achat"
            info = dict(crypto=sym, crash=idx[K], chute=drop[K] * 100, haut=H0,
                        creux1=idx[s["c1"]], prix1=c[s["c1"]], rsi1=r[s["c1"]], creux2=idx[s["c2"]], prix2=c[s["c2"]],
                        rsi2=r[s["c2"]], bas2=l[s["c2"]], som1=idx[s["pa"]], haut1=h[s["pa"]], som2=idx[s["pb"]], haut2=h[s["pb"]],
                        cassure=idx[j], prix_cas=c[j], droite=s["line"](j))
            if f >= n:
                ev["état"] = "cassure à l'instant (achat pas encore compté)"
                live.append(dict(info, état="cassure : acheter maintenant", prix=c[-1]))
            else:
                ft = int(Ti.searchsorted(idx[f]))
                E = To[ft]
                Lm = min(l[K:j + 1].min(), l[s["c2"]])
                for v in STOPS:
                    if ft <= busy[v]: continue
                    S = min(max(l[s["c2"]] * (1 - MARGE), E * (1 - SMAX)), E * (1 - SMIN)) if v == "creux" else E * 0.95
                    risk = -_net(S, E)
                    R = dict(info, var=v, t=idx[f], E=E, S=S, risque=risk, délai=(idx[f] - (idx[K] + B)).total_seconds() / 3600)
                    X = _trade(To, Th, Tl, ft, E, S, tg=FIX)
                    tg = {"5": (FIX[0], X[FIX[0]]), "10": (FIX[1], X[FIX[1]])}
                    for p in RET:
                        t = max((Lm + p * (H0 - Lm)) / E - 1, 0.01)      # au moins +1 % (sinon déjà atteint)
                        tg[f"g{p * 100:.0f}"] = (t, _trade(To, Th, Tl, ft, E, S, tg=(t,))[t])
                    ends = []
                    for k, (t, x) in tg.items():
                        R[f"t{k}"] = t * 100
                        if x is None:
                            R[f"r{k}"], R[f"m{k}"], R[f"d{k}"] = np.nan, "en cours", np.nan; ends.append(None); continue
                        R[f"r{k}"], R[f"m{k}"] = x[0], x[1]
                        R[f"d{k}"] = (Ti[x[2]] - Ti[ft]).total_seconds() / 3600 + 0.25
                        R[f"q{k}"] = (1 + x[0] / 100) * (1 + COST) / (1 - COST)    # prix de sortie / prix d'achat
                        ends.append(x[2])
                    if np.isfinite(R["r5"]) and np.isfinite(R["r10"]):        # moitié à +5 %, moitié à +10 %
                        R["rmix"] = (R["r5"] + R["r10"]) / 2; R["dmix"] = max(R["d5"], R["d10"]); R["qmix"] = (R["q5"] + R["q10"]) / 2
                        R["mmix"] = "objectif" if R["m10"] == "objectif" else R["m5"] if R["m5"] == "stop" else "moitié"
                    else:
                        R["rmix"], R["mmix"] = np.nan, "en cours"
                    for k in KEYS:
                        R[f"e{k}"] = R[f"r{k}"] / risk * 10
                    rows.append(R)
                    busy[v] = len(Ti) if any(e is None for e in ends) else max(ends)
                ev.update(achat=idx[f], E=E)
        evs.append(ev)
        K = K + WIN                                         # un crash = une surveillance de 4 jours
        if K >= n: break
    return pd.DataFrame(rows), evs, live, (idx[-1] - idx[0]).days


def run(syms, days=DAYS, progress=None, workers=6, decal=0):
    """Renvoie (trades, crashs, à surveiller, cryptos sans données, historique en jours)."""
    parts, evs, live, miss, hist, done = [], [], [], [], {}, 0
    miss += [f"{s} (pas tradée)" for s in syms if s in NO_TRADE]
    syms = [s for s in syms if s not in NO_TRADE]
    with ThreadPoolExecutor(workers) as pool:
        futs = [(s, pool.submit(_coin, s, days, decal)) for s in syms]
        for s, fu in futs:
            try:
                T_, ev_, lv_, hd_ = fu.result()
                if len(T_): parts.append(T_)
                evs += ev_; live += lv_; hist[s] = hd_
            except Exception as e:
                miss.append(f"{s} ({str(e)[:100] or type(e).__name__})")
            done += 1
            if progress: progress(done, len(futs))
    T = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(T):
        mid = T.t.min() + (T.t.max() - T.t.min()) / 2
        T["période"] = np.where(T.t < mid, "A", "B")
    if decal: live = []
    return T, pd.DataFrame(evs), pd.DataFrame(live), miss, hist


def _slip(X, k):
    """€ pour 10 € risqués avec 0,2 % de plus perdu à chaque ordre (écart achat / vente)."""
    if f"q{k}" not in X: return dict(n=0, m=np.nan, win=np.nan, marge=np.nan)
    adj = lambda x: x * (1 - COST - SLIP) / (1 + COST + SLIP) - 1
    return _agg(pd.DataFrame({"e": adj(X[f"q{k}"]) / -adj(X.S / X.E) * 10}), "e")


def _line(X, k):
    A, Bb, g = _agg(X[X["période"] == "A"], f"e{k}"), _agg(X[X["période"] == "B"], f"e{k}"), _agg(X, f"e{k}")
    if not g["n"]: return "pas de trade"
    ok = A["n"] >= MIN_N and Bb["n"] >= MIN_N
    flag = "⭐" if ok and A["m"] > 0 and Bb["m"] - Bb["marge"] > 0 else "✅" if ok and A["m"] > 0 and Bb["m"] > 0 else "•"
    mg = lambda G: f" ± {G['marge']:.2f}" if np.isfinite(G["marge"]) else ""
    fa = f"{A['m']:+.2f} € ({A['n']})" if A["n"] else "pas de trade"
    fb = f"{Bb['m']:+.2f}{mg(Bb)} € ({Bb['n']})" if Bb["n"] else "pas de trade"
    es = _slip(X, k)
    du = X[f"d{k}"].median() if f"d{k}" in X else np.nan
    return (f"{flag} {KEYS[k]} : tout {g['m']:+.2f}{mg(g)} € ({g['n']} trades, {g['win']:.0f} % gagnants) · A {fa} · B {fb}"
            + (f" · durée médiane {_dur(du)}" if np.isfinite(du) else "")
            + (f" · avec 0,2 % de glissement : {es['m']:+.2f} €" if es["n"] else ""))


def report(T, E, live, miss, hist):
    L = []
    nc = len(E)
    if not nc:
        return "Aucun crash d'au moins 20 % en 24 h sur la période (ou pas de données)." + (
            "\nSans données : " + " · ".join(miss) if miss else "")
    a, b = E.crash.min().tz_convert(TZ), E.crash.max().tz_convert(TZ)
    na = (E["état"] == "achat").sum()
    L += [f"💥 REPRISE APRÈS CRASH (RSI 30 min) · {len(hist)} cryptos · {a:%d/%m/%y} → {b:%d/%m/%y} · {nc} crashs ≥ {CHUTE} % en 24 h, "
          f"{na} achats",
          f"Règle : crash = clôture 30 min ≥ {CHUTE} % sous le plus haut des 24 h ; surveillance 4 jours ; creux 1 = RSI 30 min le "
          f"plus bas des 24 h après le crash (< {RSI_C1}, connu 24 h après : achat au plus tôt 24 h après le crash) ; creux 2 = clôture la plus basse au moins 12 h après, plus basse que le "
          f"creux 1, RSI au moins {RSI_ECART} points plus haut ; achat à l'ouverture qui suit la 1re clôture au-dessus de la droite des "
          "sommets descendants du prix (depuis le plus haut après le creux 1, au-dessus de tous les plus hauts à partir de 2 h après lui). Stop et objectifs suivis en 15 min, 0,1 % de frais par ordre. "
          "€ = gagnés ou perdus par trade pour 10 € risqués. A = 1re moitié, B = 2de moitié.", ""]
    L.append("CRASHS : " + " · ".join(f"{k} {v}" for k, v in E["état"].value_counts().items()))
    if len(T):
        L += ["", "RÉSULTAT (✅ = positif sur A et B avec au moins 30 trades chacun ; ⭐ = B positif même au bas de sa marge)"]
        for v, lab in STOPS.items():
            X = T[T["var"] == v]
            L.append(f"{'➜ ' if v == MAIN[0] else ''}{lab} ({len(X)} trades) :")
            for k in KEYS:
                L.append(f"   {'➜ ' if (v, k) == MAIN else ''}{_line(X, k)}")
        X = T[T["var"] == MAIN[0]]
        g = _agg(X, f"e{MAIN[1]}")
        B_ = _agg(X[X["période"] == "B"], f"e{MAIN[1]}")
        L += ["", f"➜ VERDICT (règle fixée d'avance : {STOPS[MAIN[0]]}, {KEYS[MAIN[1]]}) : "
              + ("pas assez de trades pour conclure." if g["n"] < 2 * MIN_N else
                 f"{g['m']:+.2f} ± {g['marge']:.2f} € par trade pour 10 € risqués, "
                 + ("positif même au bas de la marge : à confirmer sur la période de contrôle." if g["m"] - g["marge"] > 0 else
                    "positif mais la marge d'erreur va sous zéro : pas encore prouvé." if g["m"] > 0 and B_["m"] > 0 else
                    "pas positif : ne pas trader."))
              + " (10 combinaisons testées : une seule peut sortir positive par hasard, d'où une règle choisie avant.)"]
        L += ["", f"PAR TAILLE DE CHUTE ({STOPS[MAIN[0]]}, {KEYS[MAIN[1]]})"]
        for lo, hi, lab in ((20, 30, "20 à 30 %"), (30, 50, "30 à 50 %"), (50, 101, "50 % ou plus")):
            Z = X[(-X.chute >= lo) & (-X.chute < hi)]
            G = _agg(Z, f"e{MAIN[1]}")
            L.append(f"• chute de {lab} : " + (f"{G['m']:+.2f} € ({G['n']} trades, {G['win']:.0f} % gagnants)" if G["n"] else "pas de trade"))
        dl = X["délai"]
        if len(dl):
            L.append(f"Délai crash → achat : médiane {_dur(dl.median())} (1 fois sur 4 moins de {_dur(dl.quantile(0.25))}, "
                     f"1 fois sur 4 plus de {_dur(dl.quantile(0.75))}).")
        L += ["", "20 DERNIERS ACHATS (à vérifier sur TradingView en 30 min ; heure de Paris = ouverture de la bougie, comme TradingView)"]
        for x in X.sort_values("t").tail(20).itertuples():
            tz = lambda t: t.tz_convert(TZ)
            res = f"{x.emix:+.1f} € ({x.mmix})" if np.isfinite(x.emix) else "en cours"
            L.append(f"• {x.crypto} : crash {tz(x.crash):%d/%m %H:%M} ({x.chute:+.0f} %) · creux 1 {tz(x.creux1):%d/%m %H:%M} "
                     f"({x.prix1:.6g}, RSI {x.rsi1:.0f}) · creux 2 {tz(x.creux2):%d/%m %H:%M} ({x.prix2:.6g}, RSI {x.rsi2:.0f}) · "
                     f"droite {tz(x.som1):%d/%m %H:%M} {x.haut1:.6g} → {tz(x.som2):%d/%m %H:%M} {x.haut2:.6g} · achat "
                     f"{tz(x.t):%d/%m %H:%M} à {x.E:.6g}, stop {x.S:.6g} ({-x.risque:.1f} %) · moitié +5 % / +10 % : {res}")
    if len(live):
        L += ["", "AUJOURD'HUI (crashs encore surveillés)"]
        for x in live.itertuples():
            if getattr(x, "état", None) == "cassure : acheter maintenant" and isinstance(x.état, str):
                L.append(f"• {x.crypto} : 🟢 cassure de la droite ({x.droite:.6g}) : acheter vers {x.prix:.6g}")
            else:
                L.append(f"• {x.crypto} : crash {x.crash.tz_convert(TZ):%d/%m %H:%M} ({x.chute:+.0f} %), surveillé jusqu'au "
                         f"{x.fin.tz_convert(TZ):%d/%m %H:%M} · "
                         + (f"divergence en place : alarme clôture 30 min au-dessus de ≈ {x.droite:.6g} (prix {x.prix:.6g})"
                            if x.div else "pas encore de divergence"))
    if miss: L += ["", "Sans données : " + " · ".join(miss)]
    return "\n".join(L)
