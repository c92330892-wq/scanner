"""Onglet « RSI < 30 » : RSI 14 en 1 h, 15 min et 5 min des cryptos du top 200 (ou d'une liste), sur les bougies clôturées.
Pour info seulement : un RSI sous 30 seul n'est pas un signal d'achat testé."""
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

import data
from setups import rsi

TOP = 200
TFS = {"1 h": ("1h", 200), "15 min": ("15m", 200), "5 min": ("5m", 300)}     # pas de temps : (unité, nombre de bougies lues)
FX = (data.candles_binance, data.candles_gate, data.candles_okx)


def _one(sym):
    """RSI 1 h (dernière heure clôturée et heure en cours), 15 min et 5 min (dernière bougie clôturée), prix, plus haut 24 h."""
    out = {"crypto": sym}
    for lab, (tf, n) in TFS.items():
        df, price = data.candles(sym, tf, n, fetchers=FX)
        if df is None or len(df) < 60:
            out[lab] = np.nan; continue
        out[lab] = float(rsi(df.close).iat[-1])
        if tf == "1h":
            # heure en cours (pas finie) : le dernier prix comme clôture provisoire, comme TradingView l'affiche en direct
            out["1 h en cours"] = float(rsi(pd.concat([df.close, pd.Series([price])], ignore_index=True)).iat[-1])
            out["prix"] = price
            hi = max(df.high.tail(24).max(), price)                    # plus haut des 24 dernières heures (heure en cours comprise)
            out["chute 24 h"] = (price / hi - 1) * 100
            out["maj"] = df.index[-1] + pd.Timedelta(hours=1)          # clôture de la dernière heure complète
    if all(np.isnan(out[k]) for k in TFS): raise ValueError("aucune bougie reçue (Binance, Gate et OKX)")
    return out


def scan(syms, workers=8, progress=None):
    """Renvoie (tableau d'une ligne par crypto, cryptos sans données)."""
    rows, miss = [], []
    with ThreadPoolExecutor(workers) as pool:
        futs = [(s, pool.submit(_one, s)) for s in syms]
        for i, (s, fu) in enumerate(futs):
            try:
                rows.append(fu.result())
            except Exception as e:
                miss.append(f"{s} ({str(e)[:80] or type(e).__name__})")
            if progress: progress((i + 1) / len(futs), f"{i + 1}/{len(futs)} cryptos lues")
    T = pd.DataFrame(rows)
    for c in ("1 h", "1 h en cours", "15 min", "5 min", "prix", "chute 24 h"):
        if c not in T: T[c] = np.nan
    return T, miss


def under(T, tf):
    """Cryptos sous 30 au pas de temps tf, la plus survendue d'abord. En 1 h : heure clôturée OU heure en cours sous 30."""
    if not len(T): return T
    sel = (T["1 h"] < 30) | (T["1 h en cours"] < 30) if tf == "1 h" else T[tf] < 30
    return T[sel].sort_values([tf, "1 h en cours"] if tf == "1 h" else tf, na_position="last")
