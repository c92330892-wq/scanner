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
