"""💥 Pumps : cryptos du top N (market cap) qui ont fait plus de +X % en moins de 24 h sur l'année écoulée.
Mesure : du plus bas d'une bougie 1 h au plus haut des 23 bougies suivantes (ou à sa clôture), donc toujours le bas AVANT le haut."""
import numpy as np
import pandas as pd

import data
from setups import rsi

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
        up_ = np.flatnonzero(cl[i_:j + 1] >= lo[i_] * 1.10)
        kd = i_ + (int(up_[0]) if len(up_) else 0)                       # départ visible : première clôture à +10 % du plus bas
        a7 = d.close[(ts > ts[j] + pd.Timedelta(days=7) - pd.Timedelta(hours=1))]
        out.append(dict(début=ts[i_], sommet_t=ts[j], hausse=gi, durée=(ts[j] - ts[i_]).total_seconds() / 3600 + 1,
                        bas=lo[i_], sommet=peak, après7j=(a7.iloc[0] / peak - 1) * 100 if len(a7) else np.nan,
                        maintenant=(cl[-1] / peak - 1) * 100, k=i_ + skip_h, kj=j + skip_h, kd=kd + skip_h))
        taken[max(0, i - skip_h):i + skip_h] = True
    return out


FEES = 0.2            # % aller-retour
TRAIL, STOP, TARGET = 15.0, 10.0, 30.0
TRIG = {"E1": "bougie 1 h verte ≥ +5 % avec volume ×5", "E2": "clôture 1 h au-dessus du plus haut 7 j avec volume ×3",
        "E3": "déjà +30 % depuis le plus bas 24 h (on prend le train en marche)"}
EXITS = {"suiveur": f"stop suiveur −{TRAIL:.0f} % sous le plus haut (72 h max)",
         "fixe": f"stop −{STOP:.0f} % / objectif +{TARGET:.0f} % (24 h max)"}


def signals(df):
    """Déclencheurs d'entrée (sur bougie 1 h clôturée), un même déclencheur au plus une fois par 24 h. {nom: [positions]}"""
    o, h, l, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "vol_usd"))
    V = pd.Series(v)
    med = V.shift(1).rolling(168, min_periods=100).median().to_numpy()
    hi7 = pd.Series(h).shift(1).rolling(168, min_periods=100).max().to_numpy()
    lo24 = pd.Series(l).rolling(24).min().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        e3 = c / lo24 - 1 >= 0.30
        raw = {"E1": (v >= 5 * med) & (c / o - 1 >= 0.05), "E2": (c > hi7) & (v >= 3 * med),
               "E3": e3 & ~np.append([True], e3[:-1])}
    out = {}
    for k, m in raw.items():
        m = m & (np.arange(len(c)) >= 48)
        pos, last = [], -10 ** 9
        for p in np.flatnonzero(m):
            if p - last >= 24 and p < len(c) - 1: pos.append(p); last = p
        out[k] = pos
    return out


def sim(df, k):
    """Achat au marché à la clôture de la bougie k. Renvoie {sortie: € pour 10 € risqués}, et la meilleure hausse 24 h (%)."""
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    e, res = c[k], {}
    top, stop, ex = e, e * (1 - TRAIL / 100), None                     # stop suiveur
    for t in range(k + 1, min(k + 73, len(c))):
        if l[t] <= stop: ex = stop; break
        top = max(top, h[t]); stop = max(stop, top * (1 - TRAIL / 100))
    ex = ex if ex is not None else c[min(k + 72, len(c) - 1)]
    res["suiveur"] = ((ex / e - 1) * 100 - FEES) / TRAIL * 10
    ex = None                                                            # stop / objectif fixes
    for t in range(k + 1, min(k + 25, len(c))):
        if l[t] <= e * (1 - STOP / 100): ex = e * (1 - STOP / 100); break
        if h[t] >= e * (1 + TARGET / 100): ex = e * (1 + TARGET / 100); break
    ex = ex if ex is not None else c[min(k + 24, len(c) - 1)]
    res["fixe"] = ((ex / e - 1) * 100 - FEES) / STOP * 10
    up = (np.nanmax(h[k + 1:k + 25]) / e - 1) * 100 if k + 1 < len(c) else np.nan
    return res, up


def features(df, k, kd, btc24):
    """Prémices d'un pump : « avant » = les bougies AVANT le plus bas k (rien du pump lui-même) ; le volume de départ =
    bougies kd−1 à kd+1 (kd = première clôture à +10 % du plus bas). Comparé aux 30 jours d'avant."""
    h, l, c, v = (df[x].to_numpy(float) for x in ("high", "low", "close", "vol_usd"))
    b = df["buy_usd"].to_numpy(float) if "buy_usd" in df else np.full(len(c), np.nan)
    a = max(0, k - 720)
    rng = lambda i: (h[max(0, i - 72):i].max() / l[max(0, i - 72):i].min() - 1) * 100 if i - 72 >= 0 else np.nan
    r72 = rng(k)
    typ = np.nanmedian([rng(i) for i in range(max(72, a + 72), k - 72, 24)]) if k - a > 216 else np.nan
    mv = np.nanmedian(v[a:max(a + 1, k - 6)]) if k - a > 48 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        f = {"compression": r72 / typ if typ else np.nan, "range72": r72,
             "vol_avant": np.nanmean(v[max(0, k - 6):k]) / mv if mv else np.nan,
             "vol_depart": np.nanmax(v[max(0, kd - 1):kd + 2]) / mv if mv else np.nan,
             "achats_avant": np.nansum(b[max(0, k - 6):k]) / np.nansum(v[max(0, k - 6):k]) * 100 if np.isfinite(b[max(0, k - 6):k]).any() else np.nan,
             "rsi": float(rsi(pd.Series(c[max(0, k - 200):k])).iloc[-1]) if k > 20 else np.nan,
             "vs_haut30": (c[k - 1] / h[a:k].max() - 1) * 100 if k > a else np.nan,
             "tendance30": (c[k - 1] / c[a] - 1) * 100 if k > a else np.nan,
             "btc24": btc24.asof(df.index[kd]) if btc24 is not None and len(btc24) else np.nan,
             "heure": df.index[kd].tz_convert(TZ).hour}
    return f


def scan(n=300, days=365, thr=100.0, progress=None):
    """Renvoie (pumps triés, nb de cryptos lues, sans données, source market cap, signaux de toute l'année)."""
    M, src = data.market_caps(n)
    C = data.many_candles(list(M.crypto), "1h", n=days * 24 + 24, progress=progress)
    btc = C["BTC"][0] if "BTC" in C else data.candles("BTC", "1h", days * 24 + 24)[0]
    btc24 = (btc.close.pct_change(24) * 100) if btc is not None else None
    rows, miss, sig = [], [], []
    for _, r in M.iterrows():
        if r.crypto not in C: miss.append(r.crypto); continue
        df, p = C.pop(r.crypto)
        if pd.notna(r.prix) and r.prix > 0 and abs(p / r.prix - 1) > 0.1: miss.append(r.crypto); continue   # autre token, même ticker
        S = signals(df)
        ev = events(df, thr)
        for tname, pos in S.items():
            for q in pos:
                res, up = sim(df, q)
                pump = next((e for e in ev if e["k"] - 6 <= q <= e["kj"]), None)
                sig.append(dict(crypto=r.crypto, trig=tname, t=df.index[q], up24=up, pump=pump is not None, **res))
        for e in ev:
            x = dict(crypto=r.crypto, rang=int(r.rang) if pd.notna(r.rang) else None, **e, **features(df, e["k"], e["kd"], btc24), avant_depart=e["kd"] - e["k"])
            for tname, pos in S.items():         # premier déclencheur entre 6 h avant le départ et le sommet
                q = next((q for q in pos if e["k"] - 6 <= q <= e["kj"]), None)
                if q is None: x[tname] = None; continue
                res, _ = sim(df, q)
                x[tname] = dict(h=(q - e["k"]) + 1, fait=(df.close.iat[q] / e["bas"] - 1) * 100,
                                reste=(e["sommet"] / df.close.iat[q] - 1) * 100, **res)
            rows.append(x)
    E = pd.DataFrame(rows)
    if len(E):
        E["pumps"] = E.groupby("crypto").crypto.transform("size")
        E = E.sort_values("hausse", ascending=False).reset_index(drop=True)
    return E, len(M) - len(miss), miss, src, pd.DataFrame(sig)


def stats(SIG):
    """Par déclencheur : nombre de signaux sur l'année, part suivie d'un pump, résultats moyens des 2 sorties."""
    if not len(SIG): return pd.DataFrame()
    g = SIG.groupby("trig")
    return pd.DataFrame({"signaux": g.size(), "dans un pump": g.pump.mean() * 100, "+50 % en 24 h": g.up24.apply(lambda s: (s >= 50).mean() * 100),
                         "suiveur €": g["suiveur"].mean(), "fixe €": g["fixe"].mean(),
                         "gagnants suiveur %": g["suiveur"].apply(lambda s: (s > 0).mean() * 100),
                         "gagnants fixe %": g["fixe"].apply(lambda s: (s > 0).mean() * 100)}).reindex(list(TRIG)).dropna(how="all")


def study_text(E, SIG, top=20):
    """Prémices + entrée en cours de montée pour les top pumps (le plus gros de chaque crypto), puis bilan des déclencheurs."""
    B = best(E).head(top)
    f = lambda v, d=0: "–" if v is None or pd.isna(v) else f"{v:+.{d}f}"
    g = lambda v, d=1: "–" if v is None or pd.isna(v) else f"{v:.{d}f}"
    L = ["🔬 PRÉMICES ET ENTRÉE EN COURS DE MONTÉE (bougies 1 h ; « avant » = avant le plus bas ; × = comparé à la médiane des 30 jours d'avant)",
         "Déclencheurs : " + " · ".join(f"{k} = {v}" for k, v in TRIG.items()),
         "Sorties : " + " · ".join(f"{k} = {v}" for k, v in EXITS.items()) + f" · frais {FEES} % inclus · résultats en € pour 10 € risqués", ""]
    for i, r in enumerate(B.itertuples(), 1):
        L.append(f"{i:>2}. {r.crypto} +{r.hausse:.0f} % en {r.durée:.0f} h · plus bas {r.début.tz_convert(TZ):%d/%m/%y %H:%M} · "
                 f"départ visible (+10 %) {r.avant_depart:.0f} h plus tard, vers {r.heure:.0f} h")
        L.append(f"    avant : range 72 h {g(r.range72, 0)} % (×{g(r.compression)} du range habituel) · volume 6 h ×{g(r.vol_avant)} · "
                 f"achats spot {g(r.achats_avant, 0)} % · RSI 1 h {g(r.rsi, 0)} · "
                 f"vs plus haut 30 j {f(r.vs_haut30)} % · 30 j {f(r.tendance30)} % · BTC 24 h {f(r.btc24, 1)} %")
        L.append(f"    au départ visible : volume ×{g(r.vol_depart)} (bougie la plus forte autour)")
        for t in TRIG:
            x = getattr(r, t)
            L.append(f"    {t} : " + ("pas déclenché" if not isinstance(x, dict) else
                     f"{'+' if x['h'] >= 0 else ''}{x['h']} h après le plus bas · déjà {x['fait']:+.0f} % · restait {x['reste']:+.0f} % jusqu'au sommet · "
                     f"suiveur {x['suiveur']:+.1f} € · fixe {x['fixe']:+.1f} €"))
    S = stats(SIG)
    if len(S):
        L += ["", f"📊 LES MÊMES DÉCLENCHEURS SUR TOUTE L'ANNÉE ({SIG.crypto.nunique()} cryptos, pumps ou pas)"]
        for t, s in S.iterrows():
            L.append(f"{t} : {s.signaux:.0f} signaux · {s['dans un pump']:.1f} % dans un pump ≥ seuil · +50 % ou plus dans les 24 h : "
                     f"{s['+50 % en 24 h']:.1f} % · suiveur {s['suiveur €']:+.2f} € ({s['gagnants suiveur %']:.0f} % gagnants) · "
                     f"fixe {s['fixe €']:+.2f} € ({s['gagnants fixe %']:.0f} % gagnants)")
    return "\n".join(L)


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
