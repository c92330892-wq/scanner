"""Ton setup : EMA rangées 200>100>50>20 · le prix stagne sur un support (ligne rouge) · le RSI fait des creux
montants (ligne verte) · le RSI casse sa droite baissière (ligne orange) → entrée au 2e creux.
Entrée tardive : l'EMA20 repasse au-dessus des EMA 50, 100 et 200 après ce setup, sans que le support ait cassé."""
import numpy as np
import pandas as pd

import setups

P = dict(PIV_L=5, PIV_R=3, RSI_PIV=3, MIN_GAP=6, MAX_GAP=64,
         SAME_LEVEL_ATR=1.0,     # « la rouge stagne » : 2e creux du prix à moins d'1 ATR du 1er (au-dessus ou en dessous)…
         SAME_LEVEL_PCT=0.3,     # …et au moins 0,3 % de tolérance
         BREAK_AFTER=6,          # la droite orange peut casser jusqu'à 6 bougies après la confirmation du 2e creux
         RSI_GAP=3,              # « la verte » : 2e creux du RSI au moins 3 points plus haut
         RSI_LOW_MAX=40,         # 1er creux du RSI en zone basse
         STOP_ATR=0.3,           # stop = sous la ligne rouge, 0,3 ATR en dessous
         LATE_LOOK=48,           # entrée tardive possible jusqu'à 48 bougies après le setup
         MAX_CHASE_R=1.0,        # au-delà d'1R de hausse depuis le signal, c'est trop tard
         COOLDOWN=24)


def detect(df):
    """df enrichi (EMA, RSI, ATR), bougies clôturées. Renvoie la liste des setups (indices + prix)."""
    lo, hi, cl, r, A = (df[c].to_numpy() for c in ("low", "high", "close", "RSI", "ATR"))
    E = {p: df[f"EMA{p}"].to_numpy() for p in (20, 50, 100, 200)}
    n = len(df)
    pl = setups._pivots(df.low, P["PIV_L"], P["PIV_R"], "low")
    rph = setups._pivots(df.RSI, P["RSI_PIV"], P["RSI_PIV"], "high")
    out, last = [], -10 ** 9
    for b in pl:
        conf = b + P["PIV_R"]
        if conf >= n or conf - last < P["COOLDOWN"] or b < 260 or np.isnan(r[b]): continue
        prev = pl[(pl <= b - P["MIN_GAP"]) & (pl >= b - P["MAX_GAP"])]
        if not len(prev): continue
        a = prev[np.argmin(lo[prev])]
        # 1. contexte : EMA rangées 200 > 100 > 50 > 20 au 1er creux
        if not (E[200][a] > E[100][a] > E[50][a] > E[20][a]): continue
        # 2. ligne rouge : le prix stagne (2e creux au même niveau que le 1er)
        if abs(lo[b] - lo[a]) > max(P["SAME_LEVEL_ATR"] * A[b], P["SAME_LEVEL_PCT"] / 100 * lo[a]): continue
        # 3. ligne verte : creux du RSI montants, le 1er en zone basse
        if not (r[a] <= P["RSI_LOW_MAX"] and r[b] >= r[a] + P["RSI_GAP"]): continue
        # 4. ligne orange : droite baissière du RSI (deux sommets descendants, jamais dépassée entre les deux
        #    ni jusqu'au 2e creux), cassée au 2e creux ou juste après
        brk = orange_break(r, rph, a, b, conf, n)
        if brk is None: continue
        conf = max(conf, brk)                  # entrée au 2e creux, ou à la cassure de l'orange si elle arrive juste après
        # entrée au 2e creux, ou à la cassure de l'orange si elle arrive juste après
        # entrée au 2e creux
        support = min(lo[a], lo[b])
        stop = support - P["STOP_ATR"] * A[conf]
        entry = cl[conf]
        if entry <= stop: continue
        broken = np.flatnonzero(lo[conf + 1:] < stop)
        inv = conf + 1 + broken[0] if len(broken) else None
        # entrée tardive : 1re bougie où l'EMA20 passe au-dessus des trois autres, avant toute cassure du support
        late = None
        top = np.maximum(np.maximum(E[50], E[100]), E[200])
        for k in range(conf + 1, min(n, conf + 1 + P["LATE_LOOK"])):
            if inv is not None and k >= inv: break
            if E[20][k] > top[k] and E[20][k - 1] <= top[k - 1]:
                late = k; break
        out.append(dict(a=a, b=b, conf=conf, entry=entry, stop=stop, support=support, inv=inv, late=late,
                        late_entry=cl[late] if late is not None else None,
                        rsi=f"{r[a]:.0f} → {r[b]:.0f}"))
        last = conf
    return out


def orange_break(r, rph, a, b, conf, n):
    """Droite orange : depuis un sommet du RSI (entre a-48 et le 2e creux), la droite baissière la plus basse qui reste
    au-dessus du RSI jusqu'au 2e creux (elle s'appuie donc sur un 2e point). Renvoie la 1re bougie qui la casse, sinon None."""
    hs = rph[(rph >= max(0, a - 48)) & (rph < b - 3)]
    end = min(n, conf + P["BREAK_AFTER"] + 1)
    best = None
    for h1 in hs:
        t = np.arange(h1 + 3, b + 1)
        slope = ((r[t] - r[h1]) / (t - h1)).max()            # droite tangente : touche le RSI au moins une fois
        if not slope < 0: continue
        ts = np.arange(b + 1, end)
        k = ts[r[ts] > r[h1] + slope * (ts - h1) + 1]
        if len(k) and (best is None or k[0] < best): best = int(k[0])
    return best


def live(df, price, fresh=6):
    """Signal à prendre maintenant : setup confirmé il y a ≤ `fresh` bougies, ou entrée tardive il y a ≤ `fresh` bougies."""
    n = len(df)
    for s in reversed(detect(df)):
        if s["inv"] is not None or price <= s["stop"]: continue
        risk = s["entry"] - s["stop"]
        if n - 1 - s["conf"] <= fresh and price <= s["entry"] + P["MAX_CHASE_R"] * risk:
            return dict(s, type="2e creux", entrée=s["entry"], age=n - 1 - s["conf"])
        if s["late"] is not None and n - 1 - s["late"] <= fresh and price <= s["late_entry"] + P["MAX_CHASE_R"] * (s["late_entry"] - s["stop"]):
            return dict(s, type="tardive", entrée=s["late_entry"], age=n - 1 - s["late"])
    return None


def watch(df, price, recent=4):
    """🟡 À surveiller : le prix revient en ce moment sur le 1er creux (ligne rouge) avec un RSI plus haut,
    mais le 2e creux n'est pas encore confirmé (ou l'oblique du RSI pas encore cassée)."""
    lo, r, A = df.low.to_numpy(), df.RSI.to_numpy(), df.ATR.to_numpy()
    E = {p: df[f"EMA{p}"].to_numpy() for p in (20, 50, 100, 200)}
    n = len(df)
    if n < 300: return None
    pl = setups._pivots(df.low, P["PIV_L"], P["PIV_R"], "low")
    prev = pl[(pl <= n - 1 - P["MIN_GAP"]) & (pl >= n - 1 - P["MAX_GAP"])]
    if not len(prev): return None
    a = prev[np.argmin(lo[prev])]
    if not (E[200][a] > E[100][a] > E[50][a] > E[20][a]) or r[a] > P["RSI_LOW_MAX"]: return None
    k = n - recent + int(np.argmin(lo[-recent:]))              # creux en cours
    tol = max(P["SAME_LEVEL_ATR"] * A[-1], P["SAME_LEVEL_PCT"] / 100 * lo[a])
    if abs(lo[k] - lo[a]) > tol or lo[a:k].min() < lo[a] - tol: return None
    if r[k] < r[a] + P["RSI_GAP"] or price < lo[a] - tol: return None
    support = min(lo[a], lo[k])
    return dict(support=support, stop=support - P["STOP_ATR"] * A[-1], rsi=f"{r[a]:.0f} → {r[k]:.0f}")


def target(df, entry, stop, bar_min):
    days = {5: 1, 15: 3, 60: 7, 240: 21}.get(bar_min, 3)
    R = entry - stop
    lv = [v for v in setups.swing_levels(df, entry, 5, days, bar_min, "high", 0.5) if v >= entry + R]
    return lv[0] if lv else entry + 2 * R


# ---------------- scan en direct ----------------
def scan(top_n=150, tf="5m", progress=None):
    import time
    from concurrent.futures import ThreadPoolExecutor
    import data, news, positions
    from lecture import news_pros_cons, positions_pros_cons
    t0 = time.time(); say = progress or (lambda *a: None)
    bar_min = data.TF_MIN[tf]
    say(0.02, "Liste des cryptos…")
    U = data.universe(top_n)
    D = data.many_candles(U.crypto.tolist(), tf, 1000, U.source.iat[0],
                          progress=lambda i, k: say(0.05 + 0.75 * i / k, f"Bougies : {i}/{k}"))
    say(0.82, "Recherche du setup…")
    hits, watch_list, errors = [], [], []
    for sym, (df, price) in D.items():
        try:
            df = setups.enrich(df)
            s = live(df, price)
            if s:
                s["signal"] = s["entrée"]; s["entrée"] = max(price, s["entrée"])   # on achète au prix du moment
                tg = target(df, s["entrée"], s["stop"], bar_min)
                hits.append(dict(s, crypto=sym, prix=price, objectif=tg, df=df))
            else:
                w = watch(df, price)
                if w: watch_list.append(dict(w, crypto=sym, prix=price, df=df))
        except Exception as ex:
            errors.append(f"{sym} : {type(ex).__name__}")
    say(0.88, f"Positions et actualité de {len(hits)} crypto(s)…")
    def flags(h):
        try: pc = positions_pros_cons(positions.analyse(h["crypto"])["R"])[1]
        except Exception: pc = []
        try: nc = news_pros_cons(news.news(h["crypto"], news.coin_name(h["crypto"]))[1])[1]
        except Exception: nc = []
        h["alertes"] = pc + nc
        return h
    with ThreadPoolExecutor(4) as pool:
        hits = list(pool.map(flags, hits))
    hits.sort(key=lambda h: (h["type"] != "2e creux", h["age"]))
    say(1.0, "Terminé")
    watch_list.sort(key=lambda w: w["prix"] / w["support"])
    return {"hits": hits, "watch": watch_list, "n": len(D), "tf": tf, "erreurs": errors, "durée": time.time() - t0,
            "heure": pd.Timestamp.now(tz="Europe/Paris")}


# ---------------- vérification sur l'historique ----------------
def backtest(top_n=100, tf="5m", days=10, progress=None, seed=7):
    import data
    from verify import outcome
    say = progress or (lambda *a: None)
    bpd = 1440 // data.TF_MIN[tf]; H = 2 * bpd               # suivi 48 h
    say(0.02, "Liste des cryptos…")
    U = data.universe(top_n)
    D = data.many_candles(U.crypto.tolist(), tf, days * bpd + 300 + H, U.source.iat[0],
                          progress=lambda i, k: say(0.05 + 0.8 * i / k, f"Historique {i}/{k}"))
    say(0.9, "Rejeu du setup…")
    rng = np.random.default_rng(seed)
    rows = {"2e creux": [], "tardive": [], "hasard 2e creux": [], "hasard tardive": []}
    for sym, (df, _) in D.items():
        if len(df) < 400: continue
        df = setups.enrich(df)
        hi, lo, cl = (df[c].to_numpy() for c in ("high", "low", "close"))
        start = len(df) - days * bpd - H
        for s in detect(df):
            for kind, j, e in (("2e creux", s["conf"], s["entry"]), ("tardive", s["late"], s["late_entry"])):
                if j is None or j < start: continue
                o = outcome(hi, lo, cl, j, e, s["stop"], H)
                if not o: continue
                o.update(crypto=sym, date=df.index[j]); rows[kind].append(o)
                for k in rng.integers(max(start, 300), len(df) - 2, 10):
                    ob = outcome(hi, lo, cl, k, cl[k], cl[k] * (1 - o["risque %"] / 100), H)
                    if ob: rows["hasard " + kind].append(ob)
    say(1.0, "Terminé")
    def summ(x):
        x = pd.DataFrame(x)
        if not len(x): return {}
        return {"cas": len(x), "1R avant stop %": x["1R avant stop"].mean() * 100, "2R avant stop %": x["2R avant stop"].mean() * 100,
                "stop touché %": x["stop touché"].mean() * 100, "moyenne à 24 h %": x["à 24 h %"].mean()}
    res = {k: summ(v) for k, v in rows.items()}
    res["cas"] = pd.DataFrame(rows["2e creux"] + rows["tardive"])
    res.update(tf=tf, days=days, n=len(D))
    return res


def verdict(sig, base):
    """Une phrase : le setup fait-il mieux que le hasard ?"""
    if not sig or sig["cas"] < 15: return "⚪ Pas assez de cas pour conclure (moins de 15)."
    p = sig["1R avant stop %"] / 100
    seuil = max(10, 2 * 1.96 * np.sqrt(p * (1 - p) / sig["cas"]) * 100)
    d1, d2 = sig["1R avant stop %"] - base["1R avant stop %"], sig["moyenne à 24 h %"] - base["moyenne à 24 h %"]
    txt = f"{sig['1R avant stop %']:.0f} % atteignent 1R avant le stop, contre {base['1R avant stop %']:.0f} % au hasard"
    if d1 >= seuil and d2 > 0: return f"🟢 Mieux que le hasard : {txt}."
    if d1 <= -seuil and d2 < 0: return f"🔴 Moins bien que le hasard : {txt}."
    return f"🟡 Pas de vraie différence avec le hasard : {txt}."
