"""Zones de grande unité (H1 ou H4) + déclencheur en petite unité (M5 ou M15).

Zone : après un pump (jambe de hausse rapide), le retracement 0,5 – 0,618 de Fibonacci de cette jambe.
On note si un FVG haussier, laissé pendant le pump, tombe dans la zone. La zone meurt si le prix clôture... en fait
dès qu'il passe sous le 0,786, s'il refait un plus haut, ou après un certain temps.

Deux façons d'entrer, testées séparément :
  • « limite 0,618 » : ordre posé au 0,618, stop sous le 0,786 ;
  • « déclencheur » : une fois le prix entré dans la zone, l'EMA20 de la petite unité repasse au-dessus de l'EMA50 ;
    stop sous le plus bas atteint dans la zone.
Sorties : tout au 0,382, tout au 0,236, ou en 2 temps (moitié au 0,382, stop remonté à l'entrée, reste au 0,236).
"""
import numpy as np
import pandas as pd

import setups
from monsetup import FEE, _resample

ZP = {   # par unité de zone : hausse minimale de la jambe, durée max de la jambe, pivot, durée de vie de la zone (en bougies)
    "1h": dict(MINGAIN=0.08, MAXLEG=48, PIV=2, LIFE=72, H_DAYS=3),
    "4h": dict(MINGAIN=0.15, MAXLEG=42, PIV=2, LIFE=42, H_DAYS=7),
}
RULE = {"1h": "1h", "4h": "4h"}
FIBS = (0.236, 0.382, 0.5, 0.618, 0.786)
STOP_ATR = 0.3
MIN_RR = 1.5     # déclencheur pris seulement si le 0,382 est à au moins 1,5 fois le risque


def legs(Z, ztf):
    """Jambes de hausse (pump) sur l'unité de zone Z (bougies clôturées). Chaque jambe n'est connue qu'à la clôture
    de la bougie qui confirme le sommet (PIV bougies après)."""
    p = ZP[ztf]; bar = pd.Timedelta(RULE[ztf])
    hi, lo = Z.high.to_numpy(), Z.low.to_numpy(); n = len(Z)
    out = []
    for h in range(p["PIV"] * 2, n - p["PIV"]):
        if hi[h] < hi[max(0, h - p["PIV"] * 2):h + p["PIV"] + 1].max(): continue
        a0 = max(0, h - p["MAXLEG"]); a = a0 + int(np.argmin(lo[a0:h + 1]))
        if a >= h or hi[h] < hi[a:h + 1].max(): continue      # le sommet doit être le plus haut de la jambe
        L, Hh = lo[a], hi[h]
        if Hh / L - 1 < p["MINGAIN"]: continue
        lev = {r: Hh - r * (Hh - L) for r in FIBS}
        fvg = False
        for i in range(a + 2, h + 1):             # FVG haussier laissé pendant la jambe, qui touche la zone 0,5 – 0,618
            if lo[i] > hi[i - 2] and hi[i - 2] <= lev[0.5] and lo[i] >= lev[0.618]:
                fvg = True; break
        known = Z.index[h + p["PIV"]] + bar
        out.append(dict(a=Z.index[a], h=Z.index[h], known=known, until=known + p["LIFE"] * bar,
                        low=L, high=Hh, lev=lev, fvg=fvg, hausse=(Hh / L - 1) * 100, ztf=ztf))
    return out


def fib_eval(hi, lo, cl, j, entry, stop, lev, H, same_bar=False):
    """Résultats (en R, frais compris) des 3 sorties, et si le 0,382 est touché avant le stop."""
    R = entry - stop; end = min(len(cl) - 1, j + H)
    if R <= 0 or end <= j: return None
    loss = (stop - entry - FEE * entry) / R
    if same_bar and lo[j] <= stop:
        return {"R 0,382": loss, "R 0,236": loss, "R 2 temps": loss, "0,382 avant stop": False}
    t1, t2 = lev[0.382], lev[0.236]
    res = {}
    for name, tg in (("R 0,382", t1), ("R 0,236", t2)):
        px = None
        for k in range(j + 1, end + 1):
            if lo[k] <= stop: px = stop; break
            if hi[k] >= tg: px = tg; break
        res[name] = ((px if px is not None else cl[end]) - entry - FEE * entry) / R
        if name == "R 0,382": res["0,382 avant stop"] = px == tg
    half, p1, be, p2 = False, None, entry * (1 + FEE), None
    for k in range(j + 1, end + 1):
        if not half:
            if lo[k] <= stop: p1 = p2 = stop; break
            if hi[k] >= t1: half, p1 = True, t1
            continue
        if lo[k] <= be: p2 = be; break
        if hi[k] >= t2: p2 = t2; break
    if p1 is None: p1 = p2 = cl[end]
    if p2 is None: p2 = cl[end]
    res["R 2 temps"] = (0.5 * (p1 - entry) + 0.5 * (p2 - entry) - FEE * entry) / R
    return res


def walk(df, lg, bar_min, H):
    """Rejoue une zone sur la petite unité. Renvoie les trades (limite 0,618 et déclencheur) et l'état de la zone."""
    hi, lo, cl = (df[c].to_numpy() for c in ("high", "low", "close"))
    e20, e50, A = df.EMA20.to_numpy(), df.EMA50.to_numpy(), df.ATR.to_numpy()
    step = pd.Timedelta(minutes=bar_min)
    lev, Hh = lg["lev"], lg["high"]
    j0 = df.index.searchsorted(lg["known"]); j1 = min(len(df), df.index.searchsorted(lg["until"]))
    trades, touched, tmin, lim, trig, state = [], False, np.inf, False, False, "active"
    for j in range(j0, j1):
        if hi[j] > Hh: state = "nouveau sommet"; break
        if lo[j] <= lev[0.5]: touched = True
        if touched: tmin = min(tmin, lo[j])
        if not lim and lo[j] <= lev[0.618]:
            lim = True; stop = lev[0.786] * 0.995
            trades.append(dict(type="limite 0,618", j=j, entry=lev[0.618], stop=stop, same_bar=True))
        if lo[j] <= lev[0.786]: state = "invalidée"; break
        if touched and not trig and j > 0 and e20[j - 1] <= e50[j - 1] and e20[j] > e50[j] and cl[j] < lev[0.382]:
            stop = tmin - STOP_ATR * A[j]
            if lev[0.382] - cl[j] >= MIN_RR * (cl[j] - stop):     # sinon on attend un meilleur croisement
                trig = True
                trades.append(dict(type="déclencheur", j=j, entry=cl[j], stop=stop, same_bar=False))
    else:
        if j1 >= len(df) and j0 < len(df): state = "active"
        elif j0 < len(df): state = "expirée"
    return trades, dict(state=state, touched=touched, tmin=tmin)


# ---------------- vérification ----------------
def backtest(top_n=100, tf="5m", days=20, progress=None):
    import data
    say = progress or (lambda *a: None)
    bar_min = data.TF_MIN[tf]; bpd = 1440 // bar_min
    say(0.02, "Liste des cryptos…")
    U = data.universe(top_n)
    D = data.many_candles(U.crypto.tolist(), tf, days * bpd + 400, U.source.iat[0],
                          progress=lambda i, k: say(0.05 + 0.85 * i / k, f"Historique {i}/{k}"))
    say(0.92, "Rejeu des zones…")
    rows = []
    for sym, (df, _) in D.items():
        if len(df) < 500: continue
        df = setups.enrich(df)
        hi, lo, cl = (df[c].to_numpy() for c in ("high", "low", "close"))
        for ztf in ("1h", "4h"):
            Z = _resample(df, RULE[ztf]).iloc[:-1]                 # dernière bougie de zone peut-être incomplète
            H = ZP[ztf]["H_DAYS"] * bpd
            last = {}
            for lg in legs(Z, ztf):
                for t in walk(df, lg, bar_min, H)[0]:
                    if t["j"] - last.get(t["type"], -10 ** 9) < bpd // 4: continue   # même mouvement vu par 2 jambes voisines : 1 seul trade
                    last[t["type"]] = t["j"]
                    r = fib_eval(hi, lo, cl, t["j"], t["entry"], t["stop"], lg["lev"], H, t["same_bar"])
                    if not r or t["j"] + H > len(df) - 1: continue     # seulement les trades au suivi complet
                    risk, gain = t["entry"] - t["stop"], lg["lev"][0.382] - t["entry"]
                    if gain <= 0: continue
                    rows.append(dict(r, crypto=sym, date=df.index[t["j"]], zone=ztf, entrée=t["type"], fvg=lg["fvg"],
                                     hausse=lg["hausse"], **{"risque %": risk / t["entry"] * 100, "cible %": gain / t["entry"] * 100,
                                                            "hasard %": risk / (risk + gain) * 100}))
    say(1.0, "Terminé")
    x = pd.DataFrame(rows)
    return dict(tf=tf, days=days, n=len(D), cas=x)


def summary(x):
    """Une ligne par (zone, entrée) et par sous-groupe FVG."""
    out = []
    if not len(x): return pd.DataFrame()
    for (z, e), g in x.groupby(["zone", "entrée"]):
        for lab, y in (("tous", g), ("avec FVG", g[g.fvg]), ("sans FVG", g[~g.fvg])):
            if not len(y): continue
            out.append({"zone": z.upper(), "entrée": e, "groupe": lab, "cas": len(y),
                        "0,382 avant stop %": round(y["0,382 avant stop"].mean() * 100),
                        "hasard %": round(y["hasard %"].mean()),
                        "R 0,382": round(y["R 0,382"].mean(), 2), "R 0,236": round(y["R 0,236"].mean(), 2),
                        "R 2 temps": round(y["R 2 temps"].mean(), 2),
                        "risque %": round(y["risque %"].median(), 1), "cible %": round(y["cible %"].median(), 1)})
    return pd.DataFrame(out)


def text(V):
    t = summary(V["cas"])
    lines = [f"Zones H1/H4 + déclencheur {V['tf']} · {V['days']} j · {V['n']} cryptos"]
    for _, r in t.iterrows():
        lines.append(f"{r['zone']} {r['entrée']} {r['groupe']} : {r['cas']} cas · 0,382 avant stop {r['0,382 avant stop %']}% "
                     f"(hasard {r['hasard %']}%) · R 0,382 {r['R 0,382']:+.2f} · R 0,236 {r['R 0,236']:+.2f} · 2 temps {r['R 2 temps']:+.2f} · "
                     f"risque {r['risque %']}% cible {r['cible %']}%")
    return "\n".join(lines)


# ---------------- scan en direct ----------------
def scan(top_n=150, tf="5m", progress=None, only=None):
    import time
    import data
    t0 = time.time(); say = progress or (lambda *a: None)
    bar_min = data.TF_MIN[tf]
    say(0.02, "Liste des cryptos…")
    U = data.universe(max(top_n, 250) if only else top_n); src0 = U.source.iat[0]
    if only: U = U[U.crypto.isin(only)]
    syms = U.crypto.tolist()
    nb = {"5m": 2500, "15m": 1000}.get(tf, 1000)     # au moins 8 jours : une zone H4 vit jusqu'à 7 jours
    D = data.many_candles(syms, tf, nb, src0, progress=lambda i, k: say(0.05 + 0.5 * i / k, f"Bougies {tf} : {i}/{k}"))
    Z1 = data.many_candles(syms, "1h", 300, src0, progress=lambda i, k: say(0.55 + 0.2 * i / k, f"Bougies H1 : {i}/{k}"))
    Z4 = data.many_candles(syms, "4h", 300, src0, progress=lambda i, k: say(0.75 + 0.2 * i / k, f"Bougies H4 : {i}/{k}"))
    say(0.96, "Recherche des zones…")
    now = pd.Timestamp.now(tz="UTC")
    hits, inzone, near, errors = [], [], [], []
    for sym, (df, price) in D.items():
        try:
            df = setups.enrich(df)
            n = len(df)
            for ztf, ZZ in (("1h", Z1), ("4h", Z4)):
                if sym not in ZZ: continue
                Z = ZZ[sym][0]
                for lg in legs(Z, ztf):
                    if not (lg["known"] <= now < lg["until"]) or lg["known"] < df.index[0]: continue
                    trades, stt = walk(df, lg, bar_min, 10 ** 6)
                    if stt["state"] != "active": continue
                    lev = lg["lev"]
                    base = dict(crypto=sym, prix=price, zone=ztf, lev=lev, fvg=lg["fvg"], hausse=lg["hausse"], df=df)
                    tr = [t for t in trades if t["type"] == "déclencheur" and n - 1 - t["j"] <= 6]
                    if tr and price < lev[0.382] and price > tr[-1]["stop"]:
                        t = tr[-1]
                        hits.append(dict(base, entrée=max(price, t["entry"]), signal=t["entry"], stop=t["stop"],
                                         age=n - 1 - t["j"]))
                    elif stt["touched"] and price > lev[0.786]:
                        inzone.append(base)
                    elif lev[0.5] < price <= lev[0.5] * 1.02:
                        near.append(dict(base, écart=(price / lev[0.5] - 1) * 100))
        except Exception as ex:
            errors.append(f"{sym} : {type(ex).__name__}")
    def dedupe(L):
        seen, out = set(), []
        for x in L:
            if x["crypto"] in seen: continue
            seen.add(x["crypto"]); out.append(x)
        return out
    hits.sort(key=lambda h: h["age"]); near.sort(key=lambda w: w["écart"])
    say(1.0, "Terminé")
    return {"zones": True, "hits": dedupe(hits), "inzone": dedupe(inzone), "near": dedupe(near), "n": len(D), "tf": tf,
            "erreurs": errors, "durée": time.time() - t0, "heure": pd.Timestamp.now(tz="Europe/Paris"), "setup": "zones"}
