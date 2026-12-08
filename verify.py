"""🧪 Vérification de la compression EMA sur l'historique : les cassures ont-elles fait mieux que le hasard ?"""
import numpy as np
import pandas as pd

import data
import setups

BARS_DAY = {"5m": 288, "15m": 96, "1h": 24, "4h": 6}
COOLDOWN = 24          # une seule cassure retenue par compression (pas de nouveau signal pendant 24 bougies)


def compression_array(df, th):
    E = {p: df[f"EMA{p}"].to_numpy() for p in (20, 50, 100, 200)}
    A = df.ATR.to_numpy(); N = setups.FLAT_N
    order = (E[200] > E[100]) & (E[100] > E[50]) & (E[50] > E[20])
    flat = np.zeros(len(df))
    for p in E:
        d = np.abs(E[p] - np.roll(E[p], N)); d[:N] = np.inf
        flat = np.maximum(flat, d)
    flat = flat / A
    spread = (E[200] - E[20]) / A
    return order & (flat <= th["flat"]) & (spread <= th["spread"]), E, A


def outcome(hi, lo, cl, j, entry, stop, H):
    """Ce qui se passe après une entrée à la clôture de la bougie j."""
    R = entry - stop
    end = min(len(cl) - 1, j + H)
    if end <= j or R <= 0: return None
    h, l = hi[j + 1:end + 1], lo[j + 1:end + 1]
    def first(m): k = np.flatnonzero(m); return k[0] if len(k) else 10 ** 9
    s, r1, r2 = first(l <= stop), first(h >= entry + R), first(h >= entry + 2 * R)
    best = h[:s].max() if s < 10 ** 9 and s > 0 else (h.max() if s == 10 ** 9 else entry)
    k24 = min(end, j + H // 2)
    return {"1R avant stop": r1 < s, "2R avant stop": r2 < s, "stop touché": s < 10 ** 9,
            "gain max avant stop %": (best / entry - 1) * 100, "à 24 h %": (cl[k24] / entry - 1) * 100,
            "risque %": R / entry * 100}


def backtest(top_n=100, tf="1h", preset="normal", days=30, progress=None, seed=7):
    say = progress or (lambda *a: None)
    th = setups.EMA_PRESETS[preset]
    bpd = BARS_DAY[tf]; H = 2 * bpd                    # suivi 48 h
    say(0.02, "Liste des cryptos…")
    U = data.universe(top_n)
    n = days * bpd + 300 + H
    D = data.many_candles(U.crypto.tolist(), tf, n, U.source.iat[0],
                          progress=lambda i, k: say(0.05 + 0.8 * i / k, f"Historique {i}/{k}"))
    say(0.9, "Rejeu des cassures…")
    rng = np.random.default_rng(seed)
    ev, base = [], []
    for sym, (df, _) in D.items():
        if len(df) < 400: continue
        df = setups.enrich(df)
        comp, E, A = compression_array(df, th)
        hi, lo, cl = (df[c].to_numpy() for c in ("high", "low", "close"))
        start = max(260, len(df) - days * bpd - H)
        last = -10 ** 9
        for j in range(start, len(df)):
            if comp[j] or j - last < COOLDOWN: continue
            if not (cl[j] > E[200][j] and comp[j - setups.BREAK_LOOK:j].any()): continue
            box = lo[j - setups.FLAT_N:j + 1].min()
            stop = min(box, E[20][j]) - 0.5 * A[j]
            o = outcome(hi, lo, cl, j, cl[j], stop, H)
            if o is None: continue
            last = j
            o.update(crypto=sym, date=df.index[j]); ev.append(o)
            # même risque, mais à des moments tirés au hasard sur la même crypto : la référence
            for k in rng.integers(start, len(df) - 2, 10):
                ob = outcome(hi, lo, cl, k, cl[k], cl[k] * (1 - o["risque %"] / 100), H)
                if ob: base.append(ob)
    say(1.0, "Terminé")
    E_, B_ = pd.DataFrame(ev), pd.DataFrame(base)
    def summ(x):
        if not len(x): return {}
        return {"cas": len(x), "1R avant stop %": x["1R avant stop"].mean() * 100, "2R avant stop %": x["2R avant stop"].mean() * 100,
                "stop touché %": x["stop touché"].mean() * 100, "gain max médian %": x["gain max avant stop %"].median(),
                "positif à 24 h %": (x["à 24 h %"] > 0).mean() * 100, "moyenne à 24 h %": x["à 24 h %"].mean()}
    return {"signal": summ(E_), "hasard": summ(B_), "cas": E_, "tf": tf, "preset": preset, "days": days, "n": len(D)}


def marge(r):
    s = r["signal"]
    if not s: return np.nan
    p = s["1R avant stop %"] / 100
    return 1.96 * np.sqrt(p * (1 - p) / s["cas"]) * 100


def conclusion(r):
    s, b = r["signal"], r["hasard"]
    if not s or s["cas"] < 15:
        return "⚪ Trop peu de cassures pour conclure (moins de 15)."
    d1, d2 = s["1R avant stop %"] - b["1R avant stop %"], s["moyenne à 24 h %"] - b["moyenne à 24 h %"]
    # signaux souvent simultanés sur plusieurs cryptos (pas indépendants) : on double la marge statistique classique
    seuil = max(10, 2 * marge(r))
    if d1 >= seuil and d2 > 0:
        return f"🟢 Le signal fait mieux que le hasard : {s['1R avant stop %']:.0f} % atteignent 1R avant le stop, contre {b['1R avant stop %']:.0f} % au hasard."
    if d1 <= -seuil and d2 < 0:
        return f"🔴 Le signal fait moins bien que le hasard ({s['1R avant stop %']:.0f} % contre {b['1R avant stop %']:.0f} % atteignent 1R avant le stop) : ne pas le suivre seul."
    return f"🟡 Pas de vraie différence avec le hasard ({s['1R avant stop %']:.0f} % contre {b['1R avant stop %']:.0f} % atteignent 1R avant le stop) : le signal seul ne donne pas d'avantage."
