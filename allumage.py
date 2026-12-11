"""TEST À PART (indépendant des 2 règles retenues) : « allumage spot ».

Idée (cas AT du 11/12) : un gros achat spot arrive d'un coup, sans hausse avant ; le levier et le rachat de shorts
peuvent ensuite emballer la suite. On cherche sur un an, top 200 Binance, toutes les heures où c'est arrivé, on mesure
ce qui s'est passé ensuite, et on regarde si le contexte des futures AU MOMENT DU SIGNAL (open interest, levier qui
arrive, funding, liquidations de shorts, comptes à découvert) sépare les bons cas des mauvais.

Bougies 1 h (un an de M5 sur 200 cryptos serait trop lourd) : le signal est connu à la clôture de l'heure, on entre
à ce prix. Futures : Gate (Binance futures est souvent bloqué), chargés seulement autour de chaque signal.
Rien du futur : chaque mesure du contexte s'arrête à la clôture de l'heure du signal.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import data

SIG = dict(net=20, vol=5, up=3, base=10)   # achats − ventes ≥ 20 % du volume de l'heure · volume ≥ 5 × normal (7 j) · prix +3 % · ≤ +10 % sur les 24 h d'avant
H = 24                                     # suivi 24 h
GAP = 24                                   # une crypto : au plus un signal par 24 h (sinon c'est le même mouvement)
TGT = [5, 10, 20, 40, None]                # objectif % (None : vente à 24 h)
STP = [3, 5, 10]                           # stop %
FEE = 0.002                                # frais aller-retour, comme le test long
BASE_STEP = 7                              # hasard : une heure sur 7
TRAIN = 0.6
EP = "4h"
GATE = "https://api.gateio.ws/api/v4/futures/usdt"


def detect(df):
    """Masque des heures « allumage spot » (connu à la clôture de l'heure)."""
    if "buy_usd" not in df or df.buy_usd.notna().mean() < 0.9: return np.zeros(len(df), bool)
    v, b, c = (df[x].to_numpy(dtype=float) for x in ("vol_usd", "buy_usd", "close"))
    with np.errstate(divide="ignore", invalid="ignore"):
        net = (2 * b - v) / v * 100
        vmed = pd.Series(v).shift(1).rolling(7 * 24, min_periods=48).median().to_numpy()
        up = np.r_[np.nan, c[1:] / c[:-1] - 1] * 100
        base = np.r_[np.full(25, np.nan), c[24:-1] / c[:-25] - 1] * 100        # 24 h AVANT l'heure du signal
        m = (net >= SIG["net"]) & (v >= SIG["vol"] * vmed) & (up >= SIG["up"]) & (base <= SIG["base"])
    return np.nan_to_num(m, nan=0).astype(bool)


def entries(m, gap=GAP):
    e, last = [], -10 ** 9
    for k in np.flatnonzero(m & ~np.r_[False, m[:-1]]):
        if k - last >= gap: e.append(k); last = k
    return np.array(e, dtype=int)


def key(t, s): return f"g_{t}_{s}"


def grid(df, k):
    """Pour chaque entrée (clôture de l'heure k) : R de chaque couple objectif / stop (1 R = le stop, frais compris),
    montée max et baisse max dans les 24 h. Une heure qui touche les deux : stop (prudent)."""
    hi, lo, cl = (df[x].to_numpy(dtype=float) for x in ("high", "low", "close"))
    k = np.asarray(k, dtype=int); k = k[k + H < len(cl)]
    out = {"k": k}
    if not len(k): return out
    e = cl[k][:, None]; j = k[:, None] + np.arange(1, H + 1)[None, :]
    h, l = hi[j], lo[j]; end = cl[k + H] / cl[k] - 1
    out["mfe"] = (h.max(1) / cl[k] - 1) * 100; out["mae"] = (l.min(1) / cl[k] - 1) * 100
    out["h_pic"] = h.argmax(1) + 1.0                                           # heures jusqu'au plus haut
    for s in STP:
        dn = l <= e * (1 - s / 100); fd = np.where(dn.any(1), dn.argmax(1), H)
        for t in TGT:
            if t is None:
                r = np.where(fd < H, -1.0, end / (s / 100))
            else:
                upm = h >= e * (1 + t / 100); fu = np.where(upm.any(1), upm.argmax(1), H)
                r = np.where((fd < H) & (fd <= fu), -1.0, np.where(fu < H, t / s, end / (s / 100)))
            out[key(t, s)] = r - FEE / (s / 100)
    return out


def _ts(t): return int(pd.Timestamp(t).timestamp())


def futures_context(sym, t_open):
    """Contexte des futures (Gate) pour l'heure du signal [t_open, t_open + 1 h], rien après sa clôture."""
    t_close = t_open + pd.Timedelta(hours=1); c = f"{sym}_USDT"
    out = {"futures": False}
    j, _ = data.get_json(GATE + "/candlesticks", dict(contract=c, interval="1h", **{"from": _ts(t_open - pd.Timedelta(days=7)), "to": _ts(t_open)}))
    if isinstance(j, list) and len(j) > 24:
        F = pd.DataFrame(j); F.index = pd.to_datetime(F.t.astype(int), unit="s", utc=True)
        q = pd.to_numeric(F.get("sum", F.get("v")), errors="coerce")
        cur = q[q.index == t_open]
        if len(cur) and q[q.index < t_open].median() > 0:
            out["futures"] = True
            out["fut vol ×"] = float(cur.iat[0] / q[q.index < t_open].median())
    j, _ = data.get_json(GATE + "/contract_stats", dict(contract=c, interval="1h", limit=30, **{"from": _ts(t_open - pd.Timedelta(hours=26))}))
    if isinstance(j, list) and j:
        S = pd.DataFrame(j); S.index = pd.to_datetime(S.pop("time").astype(int), unit="s", utc=True)
        # on ne sait pas si un point Gate décrit l'heure qui commence ou celle qui finit : on ne garde que les points AVANT
        # la clôture du signal (au pire avec une heure de retard, jamais d'information future)
        S = S.apply(pd.to_numeric, errors="coerce").sort_index(); S = S[S.index < t_close]
        if len(S):
            out["futures"] = True
            oi = S.get("open_interest_usd")
            if oi is not None:
                a = oi[oi.index <= t_open - pd.Timedelta(hours=1)]
                if len(a) and a.iat[-1] > 0: out["OI 1h %"] = float((oi.iat[-1] / a.iat[-1] - 1) * 100)
                a24 = oi[oi.index <= t_open - pd.Timedelta(hours=24)]
                if len(a24) and a24.iat[-1] > 0: out["OI 24h %"] = float((oi.iat[-1] / a24.iat[-1] - 1) * 100)
            w = S[S.index >= t_open]
            if {"short_liq_usd", "long_liq_usd"} <= set(S.columns) and len(w):
                out["liq shorts $"], out["liq longs $"] = float(w.short_liq_usd.sum()), float(w.long_liq_usd.sum())
            if "lsr_account" in S: out["L/S comptes"] = float(S.lsr_account.iat[-1])
            if "lsr_taker" in S: out["acheteurs futures (ratio)"] = float(S.lsr_taker.iat[-1])
    j, _ = data.get_json(GATE + "/funding_rate", dict(contract=c, limit=30, **{"from": _ts(t_open - pd.Timedelta(days=3)), "to": _ts(t_close)}))
    if isinstance(j, list) and j:
        f = pd.Series([float(x["r"]) * 100 for x in j], index=pd.to_datetime([int(x["t"]) for x in j], unit="s", utc=True)).sort_index()
        f = f[f.index < t_close]
        if len(f): out["funding %"] = float(f.iat[-1]); out["futures"] = True
    return out


def run(days=365, top_n=200, progress=None, workers=6):
    say = progress or (lambda *a: None)
    say(0.01, "Liste des cryptos…")
    U, src = data.universe_for(top_n)
    syms = [s for s in U.crypto.tolist() if s != "BTC"]
    n = days * 24 + 8 * 24 + H
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    D = data.many_candles(syms, "1h", n, src, progress=lambda i, k: say(0.02 + 0.6 * i / k, f"Bougies 1 h {i}/{k}"))
    S, B, cover = [], [], 0
    for s, (df, _p) in D.items():
        if len(df) < 8 * 24 + H + 50: continue
        ok = (df.index >= start) & (np.arange(len(df)) >= 8 * 24)
        cover += df.buy_usd.notna().mean() > 0.9
        g = grid(df, entries(detect(df) & ok)); k = g.pop("k")
        if len(k):
            c = df.close.to_numpy(); v, b = df.vol_usd.to_numpy(), df.buy_usd.to_numpy()
            S.append(pd.DataFrame({"t": df.index[k], "coin": s, "hausse heure %": (c[k] / c[k - 1] - 1) * 100,
                                   "achats nets %": (2 * b[k] - v[k]) / v[k] * 100, **g}))
        g = grid(df, np.flatnonzero(ok)[::BASE_STEP]); k = g.pop("k")
        B.append(pd.DataFrame({"t": df.index[k], "coin": s, **g}))
    S = pd.concat(S, ignore_index=True) if S else pd.DataFrame(columns=["t", "coin"])
    B = pd.concat(B, ignore_index=True) if B else pd.DataFrame(columns=["t", "coin"])
    if len(S):
        say(0.65, f"Futures autour des {len(S)} signaux…")
        ctx, done = [None] * len(S), 0
        with ThreadPoolExecutor(workers) as pool:
            futs = {pool.submit(futures_context, r.coin, r.t): i for i, r in enumerate(S.itertuples())}
            for f, i in futs.items():
                try: ctx[i] = f.result()
                except Exception: ctx[i] = {"futures": False}
                done += 1; say(0.65 + 0.34 * done / len(S), f"Futures {done}/{len(S)}")
        S = pd.concat([S, pd.DataFrame(ctx, index=S.index)], axis=1)
    say(1.0, "Terminé")
    return dict(S=S, B=B, days=days, top=top_n, n_coins=len(D), cover=cover, start=start)


def _stats(r, b):
    n = len(r); m = r.mean() if n else np.nan
    base = b.mean() if len(b) else np.nan
    se = r.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    if n < 20 or not np.isfinite(se): v = "⚪ trop peu de cas"
    elif m - base >= 2 * se and m > 0: v = "🟢 bat le hasard ET gagne de l'argent"
    elif m - base >= 2 * se: v = "🟡 bat le hasard mais perd quand même"
    elif m > base: v = "⚪ un peu mieux que le hasard, pas prouvé"
    else: v = "🔴 pas mieux que le hasard"
    return n, m, base, se, v


def _col(x, c): return pd.to_numeric(x[c], errors="coerce") if c in x else pd.Series(np.nan, index=x.index)


GROUPS = [
    ("pas de futures sur Gate", lambda x: ~x.futures.astype(bool)),
    ("futures : le levier arrive aussi (volume futures ≥ 3 × normal dans l'heure)", lambda x: _col(x, "fut vol ×") >= 3),
    ("futures : levier calme (volume futures < 3 × normal)", lambda x: _col(x, "fut vol ×") < 3),
    ("open interest +10 % ou plus sur la dernière heure connue", lambda x: _col(x, "OI 1h %") >= 10),
    ("open interest < +10 % sur la dernière heure connue", lambda x: _col(x, "OI 1h %") < 10),
    ("funding négatif (beaucoup de shorts : carburant)", lambda x: _col(x, "funding %") < 0),
    ("funding positif ou nul", lambda x: _col(x, "funding %") >= 0),
    ("comptes majoritairement à découvert (long/short < 1)", lambda x: _col(x, "L/S comptes") < 1),
    ("comptes majoritairement acheteurs (long/short ≥ 1)", lambda x: _col(x, "L/S comptes") >= 1),
    ("shorts liquidés au moins 2 × plus que les longs", lambda x: _col(x, "liq shorts $") > 2 * _col(x, "liq longs $").fillna(0) + 1),
]


def text(R):
    if R is None: return "Échec."
    S, B = R["S"], R["B"]
    f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m/%y")
    L = [f"TEST À PART · ALLUMAGE SPOT · {R['days']} j · top {R['top']} Binance ({R['n_coins']} cryptos, achats/ventes dispo pour {R['cover']}) · bougies 1 h",
         f"Signal (clôture de l'heure) : achats − ventes au marché ≥ +{SIG['net']} % du volume, volume ≥ {SIG['vol']} × la normale (7 j), "
         f"prix ≥ +{SIG['up']} % dans l'heure, et pas plus de +{SIG['base']} % sur les 24 h d'avant (départ frais). Entrée à la clôture de l'heure, "
         "suivi 24 h, € pour 10 € risqués, frais compris. Indépendant de tes 2 règles. Attention : cryptos du top ACTUEL (celles qui ont disparu manquent)."]
    if len(S) < 20:
        return "\n".join(L + [f"Trop peu de signaux ({len(S)}) pour conclure."])
    S = S.assign(ep=S.t.dt.floor(EP)).sort_values("t")
    mf = S.mfe
    L.append(f"\n{len(S)} signaux sur {S.coin.nunique()} cryptos ({f(S.t.min())} → {f(S.t.max())}) · {S.futures.mean() * 100:.0f} % avec futures (Gate)")
    L.append("Après l'entrée, montée max dans les 24 h : " + " · ".join(f"≥ +{v} % : {(mf >= v).mean() * 100:.0f} %" for v in (5, 10, 20, 50, 100))
             + f" · plus haut atteint en {np.nanmedian(S.h_pic):.0f} h (médiane)")
    L.append("Baisse max dans les 24 h : " + " · ".join(f"≤ −{v} % : {(S.mae <= -v).mean() * 100:.0f} %" for v in (3, 5, 10, 20)))

    def st(x, base, c):
        y = x.dropna(subset=[c])
        n, m, b, se, v = _stats(y.groupby("ep")[c].mean().to_numpy(), base[c].dropna().to_numpy())
        if not n: return "aucun cas"
        return (f"{m * 10:+.2f} € ± " + (f"{2 * se * 10:.2f}" if np.isfinite(se) else "?")
                + f" (n {n} épisodes / {len(y)} trades, gagnants {(y[c] > 0).mean() * 100:.0f} %) · hasard {b * 10:+.2f} € · {v}")
    lab = lambda t, s: (f"objectif +{t} %" if t else "vente à 24 h") + f" · stop −{s} %"
    cut = S.t.quantile(TRAIN); a, b_ = S[S.t < cut], S[S.t >= cut]; Bb = B[B.t >= cut]
    res = []
    for t in TGT:
        for s in STP:
            c = key(t, s); ep = a.groupby("ep")[c].mean()
            if len(ep) >= 10: res.append((ep.mean(), t, s, c))
    res.sort(key=lambda r: -r[0])
    L.append(f"\nOBJECTIF / STOP choisis sur {f(a.t.min())} → {f(cut)}, VÉRIFIÉS sur {f(cut)} → {f(b_.t.max())} (jamais vus) :")
    for m, t, s, c in res[:5]:
        L.append(f"  {lab(t, s)} : choix {m * 10:+.2f} € → vérif {st(b_, Bb, c)}")
    if not res: return "\n".join(L + ["  trop peu de signaux pour choisir."])
    best = res[0]; cb = best[3]
    L.append(f"\nCONTEXTE DES FUTURES AU SIGNAL (avec « {lab(best[1], best[2])} », sur TOUTE la période ; descriptif : "
             "un écart ne compte que s'il dépasse nettement les marges ±) :")
    L.append(f"  tous les signaux : {st(S, B, cb)}")
    for name, fn in GROUPS:
        m_ = fn(S).fillna(False).astype(bool) if "futures" in S else pd.Series(False, index=S.index)
        if m_.any(): L.append(f"  {name} ({m_.mean() * 100:.0f} %) : {st(S[m_], B, cb)}")
    L.append("\nLes 10 plus grosses montées après le signal : " + " · ".join(
        f"{r.coin} {r.t.tz_convert('Europe/Paris'):%d/%m %Hh} +{r.mfe:.0f} %" for r in S.nlargest(10, "mfe").itertuples()))
    return "\n".join(L)
