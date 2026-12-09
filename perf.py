"""Classement des cryptos par performance sur 1 h, 4 h et 24 h glissantes."""
import numpy as np
import pandas as pd

import data

WINDOWS = {"1 h": 1, "4 h": 4, "24 h": 24}


def changes(df, price, now=None):
    """Variation en % entre le prix actuel et le prix d'il y a 1 h, 4 h, 24 h (bougies M5 clôturées)."""
    now = now or pd.Timestamp.now(tz="UTC")
    end = df.index + pd.Timedelta(minutes=5)          # une bougie M5 donne le prix à sa clôture
    out = {}
    for lab, h in WINDOWS.items():
        ok = end <= now - pd.Timedelta(hours=h)
        if not ok.any() or (now - pd.Timedelta(hours=h)) - end[ok][-1] > pd.Timedelta(minutes=20):
            out[lab] = np.nan                         # historique trop court (paire trop récente) ou trou de données
        else:
            ref = df.close[ok].iat[-1]
            out[lab] = (price / ref - 1) * 100 if ref > 0 else np.nan
    return out


VOLS = {f"vol {k}": h for k, h in WINDOWS.items()}


def volumes(df, now=None):
    """Volume en $ sur la dernière heure / 4 h / 24 h, et sa variation en % par rapport à la période d'avant."""
    now = now or pd.Timestamp.now(tz="UTC")
    end = df.index + pd.Timedelta(minutes=5)
    v = df["vol_usd"] if "vol_usd" in df else df["volume"] * df["close"]
    out = {}
    for lab, h in VOLS.items():
        a, b = now - pd.Timedelta(hours=h), now - pd.Timedelta(hours=2 * h)
        cur, prev = v[(end > a) & (end <= now)].sum(), v[(end > b) & (end <= a)]
        ok = len(prev) and (end[0] <= b + pd.Timedelta(minutes=20))      # historique assez long pour comparer
        out[lab + " $"] = cur
        out[lab + " %"] = (cur / prev.sum() - 1) * 100 if ok and prev.sum() > 0 else np.nan
    return out


def ranking(top_n=200, only=None, progress=None):
    U, src = data.universe_for(top_n, only)
    C = data.many_candles(list(U.crypto), "5m", n=600, source=src, progress=progress)
    rank = {c: i + 1 for i, c in enumerate(U.crypto)}
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for s, (df, p) in C.items():
        rows.append(dict(crypto=s, rang=rank.get(s), prix=p, **changes(df, p, now), **volumes(df, now)))
    VC = [f"{k} {u}" for k in VOLS for u in ("$", "%")]
    R = pd.DataFrame(rows, columns=["crypto", "rang", "prix", *WINDOWS, *VC])
    missing = [c for c in U.crypto if c not in C]
    return R, missing, src, now


def top(R, col, n=20, worst=False):
    x = R.dropna(subset=[col]).sort_values(col, ascending=worst).head(n).reset_index(drop=True)
    x.index += 1
    return x


def text(R, col, n=20, now=None):
    """Version texte à copier."""
    t = (now or pd.Timestamp.now(tz="UTC")).tz_convert("Europe/Paris").strftime("%d/%m %H:%M")
    L = [f"Classement {col} · {t} · {len(R)} cryptos"]
    for title, worst in (("🚀 Meilleures", False), ("🔻 Pires", True)):
        L.append(f"\n{title} sur {col}")
        for i, r in top(R, col, n, worst).iterrows():
            L.append(f"{i:>2}. {r.crypto:<8} " + " · ".join(f"{k} {r[k]:+.1f}%" if np.isfinite(r[k]) else f"{k} –" for k in WINDOWS))
    up = {k: int((R[k] > 0).sum()) for k in WINDOWS}
    L.append("\nEn hausse : " + " · ".join(f"{k} {up[k]}/{int(R[k].notna().sum())}" for k in WINDOWS))
    return "\n".join(L)


def vtop(R, col, n=20, min_usd=0):
    """Plus fortes hausses de volume sur `col` (« vol 1 h »…), parmi celles qui traitent au moins `min_usd` $ sur la période."""
    x = R[R[col + " $"] >= min_usd].dropna(subset=[col + " %"]).sort_values(col + " %", ascending=False).head(n).reset_index(drop=True)
    x.index += 1
    return x


def _m(v):
    return f"{v / 1e6:.1f} M$" if v >= 1e6 else f"{v / 1e3:.0f} k$"


def vtext(R, col, n=20, min_usd=0, now=None):
    t = (now or pd.Timestamp.now(tz="Europe/Paris")).tz_convert("Europe/Paris").strftime("%d/%m %H:%M")
    k = col.replace("vol ", "")
    L = [f"Volume en hausse sur {k} · {t} · {len(R)} cryptos (volume comparé à la période d'avant)"]
    for i, r in vtop(R, col, n, min_usd).iterrows():
        L.append(f"{i:>2}. {r.crypto:<8} volume {k} {_m(r[col + ' $'])} ({r[col + ' %']:+.0f}%) · prix {k} {r[k]:+.1f}%"
                 + (f" · 24 h {r['24 h']:+.1f}%" if k != "24 h" and pd.notna(r["24 h"]) else ""))
    return "\n".join(L)


def by_cap(n=200, progress=None):
    """Classement par capitalisation, avec la variation du prix sur 1 h, 4 h et 24 h.
    1 h / 4 h / 24 h viennent des bougies Binance (ou OKX) ; si la crypto n'y est pas cotée, 1 h et 24 h viennent de
    CoinGecko et 4 h reste vide."""
    M, src = data.market_caps(n)
    C = data.many_candles(list(M.crypto), "5m", n=300, progress=progress)
    now = pd.Timestamp.now(tz="UTC")
    M["4 h"] = np.nan; M["données"] = src
    for k in WINDOWS: M[k] = M[k].astype(float)
    for i, r in M.iterrows():
        if r.crypto in C:
            df, p = C[r.crypto]
            if pd.notna(r.prix) and r.prix > 0 and abs(p / r.prix - 1) > 0.1: continue   # même ticker, autre token
            ch = changes(df, p, now)
            for k in WINDOWS:
                if np.isfinite(ch[k]): M.at[i, k] = ch[k]
            M.at[i, "données"] = "Binance/OKX"
    M["rang"] = np.arange(1, len(M) + 1)
    return M, src, now


def _cap(v):
    return f"{v / 1e9:.1f} Md$" if v >= 1e9 else f"{v / 1e6:.0f} M$"


def cap_text(M, now=None):
    t = (now or pd.Timestamp.now(tz="UTC")).tz_convert("Europe/Paris").strftime("%d/%m %H:%M")
    f = lambda v: "–" if pd.isna(v) else f"{v:+.1f}%"
    L = [f"Classement par market cap · {t} · {len(M)} cryptos"]
    for _, r in M.iterrows():
        L.append(f"{int(r.rang):>3}. {r.crypto:<7} {_cap(r['market cap $']):>9} · 1h {f(r['1 h'])} · 4h {f(r['4 h'])} · 24h {f(r['24 h'])}")
    return "\n".join(L)


# une crypto « sort du lot » si sa hausse est très au-dessus de celle des autres, sur la même durée
STAND = {"1 h": 1.5, "4 h": 3.0, "24 h": 6.0}     # écart minimum à la médiane, en points de %
Z_MIN = 3.0                                      # et au moins 3 « écarts typiques » au-dessus de la médiane


def standouts(M):
    """Cryptos qui font un push haussier nettement plus fort que le reste du classement (écart robuste à la médiane)."""
    out = []
    for k, gap in STAND.items():
        x = M[k].dropna()
        if len(x) < 15: continue
        med = x.median(); mad = (x - med).abs().median() * 1.4826
        if not mad > 0: continue
        for i, v in x.items():
            z = (v - med) / mad
            if z >= Z_MIN and v - med >= gap:
                out.append(dict(crypto=M.at[i, "crypto"], durée=k, hausse=v, médiane=med, z=z,
                                rang=int(M.at[i, "rang"]), cap=M.at[i, "market cap $"]))
    if not out: return pd.DataFrame()
    D = pd.DataFrame(out).sort_values("z", ascending=False)
    # une ligne par crypto : la durée où elle sort le plus du lot, et les autres durées en plus
    g = D.groupby("crypto", sort=False)
    best = g.head(1).copy()
    best["aussi"] = [", ".join(d for d in D[D.crypto == c].durée if d != b) for c, b in zip(best.crypto, best.durée)]
    return best.reset_index(drop=True)
