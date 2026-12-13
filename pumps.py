"""💥 Pumps : cryptos du top N (market cap) qui ont fait plus de +X % en moins de 24 h sur l'année écoulée.
Mesure : du plus bas d'une bougie 1 h au plus haut des 23 bougies suivantes (ou à sa clôture), donc toujours le bas AVANT le haut."""
import numpy as np
import pandas as pd

import data

TZ = "Europe/Paris"


def events(df, thr=100.0, skip_h=48):
    """Pumps ≥ thr % en < 24 h d'une crypto (bougies 1 h). Un événement par période de 48 h (le plus fort).
    Les 48 premières heures de cotation sont ignorées (la cotation d'un listing part de n'importe où)."""
    if df is None or len(df) < skip_h + 30: return []
    d = df.iloc[skip_h:]
    lo, hi, cl, ts = d.low.to_numpy(float), d.high.to_numpy(float), d.close.to_numpy(float), d.index
    n = len(d)
    if n < 25: return []
    W = np.lib.stride_tricks.sliding_window_view(np.append(hi, [np.nan] * 23), 23)[1:n + 1]   # bougies i+1 … i+23
    fwd = np.fmax(np.nanmax(np.where(np.isnan(W), -np.inf, W), axis=1), cl)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(lo > 0, (fwd / lo - 1) * 100, np.nan)
    out, taken = [], np.zeros(n, bool)
    for i in np.argsort(-np.nan_to_num(g, nan=-1)):
        if not g[i] >= thr: break
        if taken[i]: continue
        win = hi[i + 1:i + 24]
        j = i + 1 + int(np.nanargmax(win)) if len(win) and np.nanmax(win) >= cl[i] else i
        peak = hi[j] if j > i else cl[i]
        k = i + int(np.flatnonzero(lo[i:j + 1] == np.nanmin(lo[i:j + 1]))[-1])   # départ réel : le dernier plus bas avant le sommet
        if k > i: i_, gi = k, (peak / lo[k] - 1) * 100
        else: i_, gi = i, g[i]
        a7 = d.close[(ts > ts[j] + pd.Timedelta(days=7) - pd.Timedelta(hours=1))]
        out.append(dict(début=ts[i_], sommet_t=ts[j], hausse=gi, durée=(ts[j] - ts[i_]).total_seconds() / 3600 + 1,
                        bas=lo[i_], sommet=peak, après7j=(a7.iloc[0] / peak - 1) * 100 if len(a7) else np.nan,
                        maintenant=(cl[-1] / peak - 1) * 100))
        taken[max(0, i - skip_h):i + skip_h] = True
    return out


def scan(n=300, days=365, thr=100.0, progress=None):
    """Renvoie (DataFrame des pumps triés, nb de cryptos lues, sans données, source market cap)."""
    M, src = data.market_caps(n)
    C = data.many_candles(list(M.crypto), "1h", n=days * 24 + 24, progress=progress)
    rows, miss = [], []
    for _, r in M.iterrows():
        if r.crypto not in C: miss.append(r.crypto); continue
        df, p = C[r.crypto]
        if pd.notna(r.prix) and r.prix > 0 and abs(p / r.prix - 1) > 0.1: miss.append(r.crypto); continue   # autre token, même ticker
        for e in events(df, thr):
            rows.append(dict(crypto=r.crypto, rang=int(r.rang) if pd.notna(r.rang) else None, **e))
    E = pd.DataFrame(rows)
    if len(E):
        E["pumps"] = E.groupby("crypto").crypto.transform("size")
        E = E.sort_values("hausse", ascending=False).reset_index(drop=True)
    return E, len(C), miss, src


def best(E):
    """Le plus gros pump de chaque crypto (classé du plus fort au plus faible)."""
    return E.drop_duplicates("crypto").reset_index(drop=True) if len(E) else E


def text(E, top=20, thr=100, n=300, now=None):
    B = best(E).head(top)
    t = (now or pd.Timestamp.now(tz="UTC")).tz_convert(TZ).strftime("%d/%m %H:%M")
    f = lambda v: "–" if pd.isna(v) else f"{v:+.0f} %"
    L = [f"Pumps de plus de +{thr:.0f} % en moins de 24 h · top {n} market cap · 12 derniers mois · {t}",
         f"{E.crypto.nunique() if len(E) else 0} cryptos concernées · {len(E)} pumps au total"]
    for k, r in enumerate(B.itertuples(), 1):
        L.append(f"{k:>2}. {r.crypto:<8} +{r.hausse:.0f} % en {r.durée:.0f} h · {r.début.tz_convert(TZ):%d/%m/%y %H:%M} "
                 f"({data_fp(r.bas)} → {data_fp(r.sommet)}) · 7 j après le sommet {f(r.après7j)} · aujourd'hui vs sommet "
                 f"{f(r.maintenant)}" + (f" · {r.pumps} pumps sur l'année" if r.pumps > 1 else ""))
    return "\n".join(L)


def data_fp(v):
    return f"{v:.4g}" if v < 1000 else f"{v:,.0f}".replace(",", " ")
