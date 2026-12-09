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


def ranking(top_n=200, only=None, progress=None):
    U, src = data.universe_for(top_n, only)
    C = data.many_candles(list(U.crypto), "5m", n=300, source=src, progress=progress)
    vol = dict(zip(U.crypto, U["volume 24h $"])) if "volume 24h $" in U else {}
    rank = {c: i + 1 for i, c in enumerate(U.crypto)}
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for s, (df, p) in C.items():
        rows.append(dict(crypto=s, rang=rank.get(s), prix=p, **changes(df, p, now), **{"volume 24h $": vol.get(s, np.nan)}))
    R = pd.DataFrame(rows, columns=["crypto", "rang", "prix", *WINDOWS, "volume 24h $"])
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
