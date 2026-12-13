"""🔬 Étude des départs de hausse : quels critères, mesurables AVANT l'entrée, donnent une espérance positive ?

Méthode (sur 12 mois de bougies 1 h, top N market cap) :
1. Signal de base, large : bougie 1 h clôturée ≥ +3 % avec un volume ≥ 3× la médiane des 30 jours (une fois par 12 h et par crypto).
2. Pour chaque signal, des critères calculés avec le passé seulement (volume avant, force contre BTC, range, plus haut 90 j,
   funding, liquidité, âge de cotation, heure, BTC, nombre de cryptos qui s'allument en même temps…).
3. Résultat d'un trade réaliste : entrée ~10 min après la clôture (dans la bougie suivante), 0,1 % de frais/slippage par ordre,
   stop = 2 × la volatilité (ATR 1 h, entre 3 et 25 %), moitié vendue à +2× le risque puis stop au prix d'entrée et stop
   suiveur sur le reste, 72 h max. Stop touché = vente au prix réel (à l'ouverture si le prix saute sous le stop). Résultat en €
   pour 10 € risqués.
4. Validation : critères choisis sur les 6 premiers mois (A), vérifiés sur les 6 suivants (B). Les signaux d'une même heure
   comptent ensemble pour 1 (le marché qui bouge d'un bloc ne gonfle pas les chiffres). Minimum de cas par groupe."""
import numpy as np
import pandas as pd

import data
import flows
from setups import rsi

TZ = "Europe/Paris"
TFS = {   # unité : (bougies par heure, jours étudiés, hausse min de la bougie %, volume min ×, durée max du trade en h)
    "1h": (1, 365, 3.0, 3.0, 72), "15m": (4, 180, 2.0, 4.0, 24), "5m": (12, 90, 1.5, 5.0, 24)}
VERSION = 4          # à augmenter quand le calcul de l'étude change (l'app signale alors un résultat ancien)
COST = 0.1            # % par ordre (frais + slippage)
MIN_N = 60            # signaux minimum (pondérés) par groupe et par période
FEAT = {   # nom : (libellé, unité)
    "vol6": ("volume des 6 h d'avant", "×"), "vol1": ("volume de l'heure d'avant", "×"), "volk": ("volume de la bougie signal", "×"), "retk": ("hausse de la bougie signal", "%"),
    "rs7": ("force contre BTC sur 7 j", "pts"), "vs90": ("écart au plus haut 90 j", "%"), "comp": ("range 14 j / range habituel", "×"),
    "tend30": ("tendance 30 j", "%"), "atr": ("volatilité d'une bougie (ATR)", "%"), "rsi": ("RSI de l'unité", ""), "achats": ("achats au marché (Binance)", "%"),
    "liq": ("volume moyen par jour (30 j)", "M$"), "age": ("âge de cotation", "j"), "btc24": ("BTC 24 h", "%"), "btc4": ("BTC 4 h", "%"),
    "fund": ("funding Binance (dernier connu)", "%"), "simul": ("cryptos allumées dans l'heure d'avant (signal compris)", ""), "heure": ("heure de Paris", "h")}


FLOWK = list(flows.FLOW_FEATS)          # critères de flux (Gate, Upbit, Hyperliquid, spot Binance)
for _k in FLOWK: FEAT.setdefault(_k, (_k, ""))
FLOW_DAYS = 160                         # recul des stats futures Gate (≈ 4000 heures)
# même mesure sur deux durées = doublon : jamais ensemble dans une combinaison
SAME = {"btc24": "btc", "btc4": "btc", "vs90": "vs90", "famille": "vs90",
        "spot net 1 h %": "spot net", "spot net 4 h %": "spot net", "OI 4 h %": "OI", "OI 24 h %": "OI",
        "prime KR %": "prime KR", "prime KR 4 h (pts)": "prime KR", "prime HL %": "prime HL", "prime HL 8 h %": "prime HL"}


def features(df, btc, bh=1):
    """Critères par bougie (passé seulement, bougie k incluse puisqu'elle est clôturée). bh = bougies par heure."""
    o, h, l, c, v = (df[k] for k in ("open", "high", "low", "close", "vol_usd"))
    H = lambda x: int(x * bh)
    med = v.shift(1).rolling(H(720), min_periods=H(168)).median()
    F = pd.DataFrame(index=df.index)
    F["vol6"] = v.shift(1).rolling(H(6)).mean() / med
    F["vol1"] = v.shift(1).rolling(H(1)).mean() / med if bh > 1 else np.nan       # l'heure juste avant (15 / 5 min)
    F["volk"] = v / med
    F["retk"] = (c / o - 1) * 100
    b = btc.close.reindex(df.index, method="ffill") if btc is not None else pd.Series(np.nan, index=df.index)
    F["rs7"] = (c.pct_change(H(168)) - b.pct_change(H(168))) * 100
    F["vs90"] = (c / h.rolling(H(2160), min_periods=H(336)).max() - 1) * 100
    r14 = h.rolling(H(336)).max() / l.rolling(H(336)).min() - 1
    F["comp"] = r14 / r14.shift(H(336)).rolling(H(2160), min_periods=H(720)).median()
    F["tend30"] = c.pct_change(H(720)) * 100
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    F["atr"] = tr.rolling(14).mean() / c * 100
    F["rsi"] = rsi(c)
    F["achats"] = df["buy_usd"] / v * 100 if "buy_usd" in df else np.nan
    F["liq"] = v.shift(1).rolling(H(720), min_periods=H(168)).mean() * 24 * bh / 1e6
    F["btc24"] = b.pct_change(H(24)) * 100
    F["btc4"] = b.pct_change(H(4)) * 100
    return F


def base(df, F, tf="1h"):
    """Signal de base : bougie ≥ +X % avec volume ≥ ×Y (selon l'unité), une fois par 12 h. Positions dans df."""
    bh, _d, rmin, vmin, hold = TFS[tf]
    m = ((F.retk >= rmin) & (F.volk >= vmin)).to_numpy().copy()
    m[:336 * bh] = False
    pos, last = [], -10 ** 9
    for p in np.flatnonzero(m):
        if p - last >= 12 * bh and p < len(df) - 4: pos.append(p); last = p
    return pos


def manage(o, h, l, c, t0, e, risk, first_bar_up=True, hold=72):
    """Gère un trade ouvert dans la bougie t0 au prix e (frais compris). Le stop est vérifié avant l'objectif (prudent).
    first_bar_up=False : dans la bougie d'entrée, on ne compte pas le haut (il a pu avoir lieu avant le remplissage).
    Renvoie le résultat en % du prix d'entrée."""
    stop, half, top, got = e * (1 - risk / 100), False, e, 0.0
    end = min(t0 + hold, len(c))
    ex = None
    for t in range(t0, end):
        if l[t] <= stop:
            px = min(stop, o[t]) if t > t0 else min(stop, e / (1 + COST / 100))
            ex = px * (1 - COST / 100); break
        if t == t0 and not first_bar_up: continue
        if not half and h[t] >= e * (1 + 2 * risk / 100):
            got = 0.5 * (e * (1 + 2 * risk / 100) * (1 - COST / 100) / e - 1) * 100
            half, stop = True, max(stop, e)
        top = max(top, h[t])
        if half: stop = max(stop, top * (1 - 1.5 * risk / 100))
    if ex is None: ex = c[end - 1] * (1 - COST / 100)
    return got + (0.5 if half else 1.0) * (ex / e - 1) * 100


def trade(df, k, atr, tf="1h"):
    """Achat au marché 10 min après la clôture du signal k. Renvoie (€ pour 10 € risqués, risque %, hausse max 24 h %)."""
    bh, _d, _r, _v, hold = TFS[tf]
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    tfm = 60 // bh
    d, fr = 10 // tfm, (10 % tfm) / tfm          # bougies entières puis fraction de bougie avant l'entrée
    t0 = k + 1 + d
    e = (o[t0] + (h[t0] - o[t0]) * fr) * (1 + COST / 100)
    risk = float(np.clip(2 * atr, 3, 25)) if atr == atr else 10.0
    pnl = manage(o, h, l, c, t0, e, risk, first_bar_up=True, hold=hold * bh)
    up = (np.nanmax(h[t0:min(t0 + 24 * bh, len(c))]) / e - 1) * 100
    return pnl / risk * 10, risk, up


WAIT = 12      # heures pendant lesquelles l'ordre limite reste posé
ENTRIES = {"res": "au marché ~10 min après le signal",
           "r50": f"ordre limite à mi-bougie du signal (repli de 50 %), posé {WAIT} h",
           "r100": f"ordre limite à l'ouverture de la bougie du signal (repli de 100 %), posé {WAIT} h"}


def pullback(df, k, frac, atr, tf="1h"):
    """Ordre limite posé après le signal k, au prix clôture − frac × (clôture − ouverture), pendant WAIT heures.
    Stop sous le plus bas de la bougie du signal (moins ½ ATR), risque borné entre 2 et 25 %.
    Renvoie (€ pour 10 € risqués, heures d'attente) ou (nan, nan) si l'ordre n'est pas rempli."""
    bh, _d, _r, _v, hold = TFS[tf]
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    L = c[k] - frac * (c[k] - o[k])
    a = atr if atr == atr else 2.0
    for t in range(k + 1, min(k + 1 + WAIT * bh, len(c))):
        if l[t] <= L:
            fill = min(L, o[t])                                            # ouverture sous l'ordre : rempli à l'ouverture
            e = fill * (1 + COST / 100)
            stop = l[k] * (1 - a / 200)
            risk = float(np.clip((e - stop) / e * 100, 2, 25))
            return manage(o, h, l, c, t, e, risk, first_bar_up=False, hold=hold * bh) / risk * 10, (t - k) / bh
    return np.nan, np.nan


def funding(sym, start_ms):
    """Historique du funding Binance (perp USDT, ou 1000XXX pour les tokens à petit prix), en %.
    Renvoie (série ou None, état) : « avec futures », « sans futures » (Binance répond que le contrat n'existe pas)
    ou « inconnu » (Binance injoignable, ex. bloqué depuis le serveur)."""
    for pair in (sym + "USDT", "1000" + sym + "USDT"):
        rows, t, st = [], start_ms, ""
        for _ in range(6):
            j, st = data.get_json("https://fapi.binance.com/fapi/v1/fundingRate", dict(symbol=pair, startTime=t, limit=1000), timeout=20)
            if not isinstance(j, list) or not j: break
            rows += j
            if len(j) < 1000: break
            t = int(j[-1]["fundingTime"]) + 1
        if rows:
            s = pd.Series([float(x["fundingRate"]) * 100 for x in rows],
                          index=pd.to_datetime([int(x["fundingTime"]) for x in rows], unit="ms", utc=True))
            return s[~s.index.duplicated()].sort_index(), "avec futures"
        if st != "HTTP 400": return None, "inconnu"          # erreur réseau / blocage : on ne sait pas
    return None, "sans futures"


def _one(r, tf, days, btc, t_start, with_funding, FX=None):
    """Une crypto : bougies, signaux, critères et trades. Renvoie la liste des signaux, ou None si pas de données."""
    bh = TFS[tf][0]
    # en 15 / 5 min, OKX ne donne que 100 bougies par requête (des centaines de requêtes) : Gate passe avant lui
    fx = None if bh == 1 else (data.candles_binance, data.candles_gate, data.candles_okx)
    df, p = data.candles(r.crypto, tf, (days * 24 + 24) * bh, fetchers=fx)
    if df is None: return None
    if pd.notna(r.prix) and r.prix > 0 and abs(p / r.prix - 1) > 0.1: return None     # autre token, même ticker
    F = features(df, btc, bh)
    d1 = df if bh == 1 else None
    if bh > 1:
        # plus haut 90 j, range habituel, tendance 30 j : sur les bougies 1 h (100 jours de plus), sinon ces critères seraient
        # faux au début de la période (3 mois de 5 min ne contiennent pas 90 jours d'avant). Heure CLÔTURÉE seulement.
        d1, _p1 = data.candles(r.crypto, "1h", (days + 100) * 24)
        if d1 is not None and len(d1) > 400:
            F1 = features(d1, btc, 1)[["vs90", "comp", "tend30"]].shift(1)
            F[["vs90", "comp", "tend30"]] = F1.reindex(F.index, method="ffill").to_numpy()
    pos = base(df, F, tf)
    if not pos: return []
    listed = df.index[0] if df.index[0] > t_start + pd.Timedelta(days=2) else None
    fu, fst = funding(r.crypto, int(df.index[0].timestamp() * 1000)) if with_funding else (None, "inconnu")
    Fd = None
    # flux historiques (période FLOW_DAYS), seulement si la crypto a des signaux dans cette période
    if FX is not None and any(df.index[k] >= FX["start"] + pd.Timedelta(days=2) for k in pos):
        sf = FX["start"]
        hc = flows.hl_coin(r.crypto, FX["hl"])
        Fd = {"gate": flows.gate_stats(r.crypto, sf), "fund": flows.gate_funding_hist(r.crypto, sf),
              "up": flows.upbit_hours(f"KRW-{r.crypto}", sf) if r.crypto in FX["kr"] else None, "_usdt": FX["usdt"],
              "hl": flows.hl_candles(hc, sf) if hc else None}
    close_h = d1.close if d1 is not None else None
    rows = []
    for k in pos:
        x = F.iloc[k].to_dict()
        res, risk, up = trade(df, k, x["atr"], tf)
        r50, w50 = pullback(df, k, 0.5, x["atr"], tf)
        r100, w100 = pullback(df, k, 1.0, x["atr"], tf)
        t = df.index[k]
        x.update(crypto=r.crypto, t=t, res=res, r50=r50, r100=r100, w50=w50, w100=w100, risk=risk, up24=up,
                 age=(t - listed).total_seconds() / 86400 if listed is not None else 400.0,
                 fund=(fu.asof(t) if fu is not None and t >= fu.index[0] else np.nan),
                 futures=fst, heure=t.tz_convert(TZ).hour,
                 hist_j=(df.index[-1] - df.index[0]).total_seconds() / 86400)
        if Fd is not None and t >= FX["start"] + pd.Timedelta(days=2):
            x.update(flows.at_signal(Fd, df, k, 60 // bh, close_h))
        rows.append(x)
    return rows


def run(n=300, days=None, progress=None, with_funding=True, tf="1h", workers=8, with_flows=False):
    """Charge les données crypto par crypto (peu de mémoire), calcule signaux, critères et résultats.
    Renvoie (DataFrame des signaux, nb cryptos lues, sans données)."""
    from concurrent.futures import ThreadPoolExecutor
    days = days or TFS[tf][1]
    M, _src = data.market_caps(n)
    btc = data.candles("BTC", "1h", days * 24 + 24 * 8)[0]
    t_start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    rows, miss, done = [], [], 0
    FX = None
    if with_flows:
        sf = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(days=min(days, FLOW_DAYS))
        kr = flows.upbit_markets()
        FX = dict(start=sf, kr=kr, usdt=flows.upbit_hours("KRW-USDT", sf) if kr else None, hl=flows.hl_universe())
    with ThreadPoolExecutor(workers) as pool:
        futs = [(r.crypto, pool.submit(_one, r, tf, days, btc, t_start, with_funding, FX)) for _, r in M.iterrows()]
        for sym, fu_ in futs:
            try:
                out = fu_.result()
            except Exception:
                out = None
            if out is None: miss.append(sym)
            else: rows += out
            done += 1
            if progress: progress(done, len(futs))
    S = pd.DataFrame(rows)
    if len(S):
        # cryptos allumées dans l'heure qui PRÉCÈDE le signal (lui compris) : connu au moment d'entrer, pas de regard vers le futur
        tv = np.sort(S.t.to_numpy())
        S["simul"] = (np.searchsorted(tv, S.t.to_numpy(), side="right")
                      - np.searchsorted(tv, (S.t - pd.Timedelta(minutes=59)).to_numpy(), side="left"))
        hr = S.t.dt.floor("h")
        S["w"] = 1 / hr.map(hr.value_counts())             # une heure de marché = 1, quel que soit le nombre de cryptos
        mid = S.t.min() + (S.t.max() - S.t.min()) / 2
        S["période"] = np.where(S.t < mid, "A", "B")
        S["famille"] = np.select([S.vs90 >= -15, S.vs90 <= -50], ["cassure (≤ 15 % du plus haut 90 j)", "rebond (≥ 50 % sous le plus haut)"],
                                 "entre les deux")
        S.attrs["tf"] = tf
        S.attrs["flows"] = bool(with_flows)
    return S, len(M) - len(miss), miss


def study_flows(S):
    """Critères de flux, sur la période des flux, pour les 3 entrées. {} si pas de flux."""
    X = flow_part(S)
    if not len(X): return {}
    fk = [k for k in FLOWK if k in X and X[k].notna().sum() >= MIN_N]
    return {c: study(X, c, feats=fk) for c in ENTRIES}


def flow_part(S):
    """Signaux qui ont des flux (période des flux seulement), redécoupés en A / B sur cette période."""
    if not S.attrs.get("flows") or not set(FLOWK) & set(S.columns): return S.iloc[0:0]
    X = S[S[[c for c in FLOWK if c in S]].notna().any(axis=1)].copy()
    if len(X):
        mid = X.t.min() + (X.t.max() - X.t.min()) / 2
        X["période"] = np.where(X.t < mid, "A", "B")
    X.attrs = dict(S.attrs)
    return X


def _agg(G):
    w = G.w.sum()
    return pd.Series({"n": len(G), "poids": w, "€": np.average(G.res, weights=G.w) if w else np.nan,
                      "gagnants %": np.average(G.res > 0, weights=G.w) * 100 if w else np.nan,
                      # marge d'erreur à 95 % de la moyenne (n effectif = poids : les signaux d'une même heure comptent pour 1)
                      "marge": 1.96 * G.res.std() / np.sqrt(w) if w > 1 else np.nan})


def table(S, key):
    """Résultat A / B par groupe (key = colonne de groupes)."""
    T = S.groupby([key, "période"], observed=True).apply(_agg, include_groups=False).unstack("période")
    T.columns = [f"{a} {b}" for a, b in T.columns]
    return T


def bins(S, f, q=5):
    """Groupes par quantiles (bornes calculées sur A seulement)."""
    A = S[S["période"] == "A"][f].dropna()
    if A.nunique() < q: return None
    edges = np.unique(np.quantile(A, np.linspace(0, 1, q + 1)))
    if len(edges) < 3: return None
    edges[0], edges[-1] = -np.inf, np.inf
    return pd.cut(S[f], edges)


def _lab(iv, entier=False):
    """Intervalle lisible : « ≤ 5.6 », « > 2.4 », « 4.5 à 5.8 ». Groupes ]a, b] : pour une valeur entière (heure, nombre de
    cryptos), ]10, 14] = 11 à 14 et ]2, 3] = 3."""
    if not isinstance(iv, pd.Interval): return str(iv)
    g = lambda v: f"{v:.3g}"
    if entier and iv.left != -np.inf and float(iv.left).is_integer():
        lo = int(iv.left) + 1
        if iv.right == np.inf: return f"≥ {lo}"
        if float(iv.right).is_integer(): return str(lo) if lo == int(iv.right) else f"{lo} à {int(iv.right)}"
    if iv.left == -np.inf: return f"≤ {g(iv.right)}"
    if iv.right == np.inf: return f"> {g(iv.left)}"
    return f"{g(iv.left)} à {g(iv.right)}"


def study(S, col="res", feats=None):
    """Pour chaque critère : le meilleur groupe sur A, et ce qu'il donne sur B. Puis la meilleure combinaison de 2-3 critères.
    col = mode d'entrée (res, r50, r100) ; seuls les ordres remplis comptent, pondérés par heure entre eux."""
    S = S[S[col].notna()].copy()
    S["res"] = S[col]
    hr = S.t.dt.floor("h")
    S["w"] = 1 / hr.map(hr.value_counts()) if len(S) else 1.0
    if not len(S): return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    base_ = table(S.assign(tous="tous"), "tous")
    out = []
    conds = []
    for f in (feats if feats is not None else [x for x in FEAT if x not in FLOWK] + ["famille", "futures"]):
        if f not in S or S[f].isna().all(): continue
        g = S[f].astype(str) if f in ("famille", "futures") else bins(S, f)
        if g is None or g.nunique() < 2: continue          # un seul groupe (ex. « futures inconnu » partout) = pas un critère
        T = table(S.assign(_g=g), "_g")
        T = T[(T["poids A"] >= MIN_N) & (T["poids B"] >= MIN_N)]
        if not len(T): continue
        bst = T["€ A"].idxmax()
        x_ = S[f].dropna()
        ent = f not in ("famille", "futures") and len(x_) and bool(np.all(np.mod(x_.astype(float), 1) == 0))
        out.append(dict(critère=f, groupe=_lab(bst, ent), **T.loc[bst].to_dict()))
        conds.append((f, g == bst if f in ("famille", "futures") else g.astype(str) == str(bst), _lab(bst, ent)))
    R = pd.DataFrame(out)
    if len(R):
        R["tient"] = ((R["€ A"] > base_["€ A"].iloc[0] + 0.3) & (R["€ B"] > base_["€ B"].iloc[0] + 0.3)
                      & (R["€ A"] > 0) & (R["€ B"] > 0))
        R["solide"] = R.tient & (R["€ B"] - R["marge B"] > 0)          # positif même au bas de la marge d'erreur
        R = R.sort_values("€ A", ascending=False).reset_index(drop=True)
    # combinaisons : les 6 meilleurs critères sur A, par 2 et par 3, choisies sur A, vérifiées sur B
    top = [c for c in conds if len(R) and c[0] != "famille" and c[0] in set(R[R.critère != "famille"].critère.head(6))]   # famille = écart au plus haut 90 j regroupé : doublon
    combos = []
    from itertools import combinations
    for kk in (2, 3):
        for cc in combinations(top, kk):
            fam = [SAME.get(c[0], c[0]) for c in cc]
            if len(set(fam)) < len(fam): continue
            m = np.logical_and.reduce([c[1].to_numpy() for c in cc])
            X = S[m]
            a, b = X[X["période"] == "A"], X[X["période"] == "B"]
            if a.w.sum() < MIN_N / 2 or b.w.sum() < MIN_N / 2: continue
            wst, dd = streak(b.sort_values("t").res)
            combos.append(dict(série_B=wst, baisse_B=dd, règle=" + ".join(f"{FEAT.get(c[0], (c[0],))[0]} {c[2]}" for c in cc),
                               **{f"{k} {p}": v for p, X_ in (("A", a), ("B", b)) for k, v in _agg(X_).items()}))
    K = pd.DataFrame(combos)
    if len(K): K = K.sort_values("€ A", ascending=False).head(10).reset_index(drop=True)
    return base_, R, K


def streak(res):
    """Pire série de pertes et pire baisse cumulée (en €) pour une suite de trades à 10 € de risque."""
    s, worst, cum, peak, dd = 0, 0, 0.0, 0.0, 0.0
    for x in res:
        s = s + 1 if x <= 0 else 0; worst = max(worst, s)
        cum += x; peak = max(peak, cum); dd = min(dd, cum - peak)
    return worst, dd


def report(S, ST, nread, STF=None):
    """ST = {mode: (base_, R, K)}. Texte de l'étude : comparaison des 3 entrées, puis le détail des entrées sur repli.
    STF = même chose pour les critères de flux, sur la période des flux (redécoupée en A / B)."""
    f = lambda v, d=2: "–" if v is None or pd.isna(v) else f"{v:+.{d}f}"
    n0 = lambda v: 0 if v != v else v
    tf = S.attrs.get("tf", "1h")
    bh, days, rmin, vmin, hold = TFS[tf]
    L = [f"🔬 ÉTUDE DES DÉPARTS DE HAUSSE · bougies {tf} · {nread} cryptos · {S.t.min().tz_convert(TZ):%d/%m/%y} → {S.t.max().tz_convert(TZ):%d/%m/%y}",
         f"Signal : bougie {tf} ≥ +{rmin:g} % avec volume ×{vmin:g} (1 fois / 12 h / crypto). "
         f"{COST} % par ordre. Au marché : entrée 10 min après, stop 2 × ATR (3-25 %). Sur repli : stop sous le plus bas de la bougie du signal "
         f"(−½ ATR, 2-25 %). Moitié vendue à +2× le risque (soit au moins +4 à +6 %) puis stop suiveur, {hold} h max. € pour 10 € risqués. "
         f"A = 1re moitié de la période (choix), B = 2de moitié (vérification). Signaux d'une même heure comptés pour 1.",
         "Hausse atteinte après l'entrée au marché, dans les 24 h (avant toute sortie) : "
         + " · ".join(f"+{x} % ou plus : {(S.up24 >= x).mean() * 100:.0f} %" for x in (5, 10, 20)), "",
         "COMPARAISON DES ENTRÉES"]
    if "hist_j" in S:
        hj = S.groupby("crypto").hist_j.first()
        short = int((hj < 0.9 * days).sum())
        nA, nB = int((S["période"] == "A").sum()), int((S["période"] == "B").sum())
        L.insert(-2, f"Données : parmi les {len(hj)} cryptos qui ont des signaux, {short} ont moins de {0.9 * days:.0f} jours d'historique "
                     f"(listing récent, ou historique limité par la plateforme) · "
                     f"signaux A {nA} / B {nB}" + (" ⚠️ B a nettement plus de signaux : marché plus agité, ou historique incomplet au début"
                                                     if nB > 1.5 * nA else ""))
    for col, lab in ENTRIES.items():
        b_ = ST[col][0]
        filled = S[col].notna().mean() * 100
        wt = S["w" + col[1:]].median() if col != "res" else np.nan
        wtxt = "" if wt != wt else f" (attente médiane {wt * 60:.0f} min)" if wt < 1 else f" (attente médiane {wt:.1f} h)"
        L.append(f"• {lab} : rempli {filled:.0f} %" + wtxt + " · "
                 + (f"A {f(b_['€ A'].iloc[0])} € ({b_['gagnants % A'].iloc[0]:.0f} % gagnants) · B {f(b_['€ B'].iloc[0])} ± {b_['marge B'].iloc[0]:.1f} € "
                    f"({b_['gagnants % B'].iloc[0]:.0f} % gagnants)" if len(b_) else "aucun trade"))
    for col in ("r50", "r100"):
        b_, R, K = ST[col]
        if not len(b_): continue
        Sx = S[S[col].notna()].assign(res=lambda d: d[col])
        L += ["", f"━━ ENTRÉE {ENTRIES[col].upper()} ━━",
              "Meilleur groupe de chaque critère (choisi sur A) → B · ✅ = positif sur A ET B et +0,3 € de mieux que toutes les entrées · "
              "⭐ = en plus, positif même au bas de la marge d'erreur (± = marge à 95 %)"]
        for _, r in R.iterrows():
            lab, u = FEAT.get(r.critère, (r.critère, ""))
            L.append(f"{'⭐' if r.solide else '✅' if r.tient else '  '} {lab} {r.groupe}{(' ' + u) if u else ''} : A {f(r['€ A'])} € ({r['n A']:.0f}) · "
                     f"B {f(r['€ B'])} ± {r['marge B']:.1f} € ({r['n B']:.0f}, {r['gagnants % B']:.0f} % gagnants)")
        if len(K):
            L.append("Combinaisons (choisies sur A, vérifiées sur B) :")
            for _, r in K.head(5).iterrows():
                L.append(f"• {r.règle} : A {f(r['€ A'])} € ({r['n A']:.0f}) · B {f(r['€ B'])} ± {r['marge B']:.1f} € ({r['n B']:.0f}, {r['gagnants % B']:.0f} % gagnants) "
                         f"· pire série {r.série_B:.0f} pertes")
        hx = Sx.t.dt.floor("h")
        FA = table(Sx.assign(w=1 / hx.map(hx.value_counts())), "famille")
        L += ["Par famille :"] + [f"• {i} : A {f(r['€ A'])} € ({n0(r['n A']):.0f}) · B {f(r['€ B'])} € ({n0(r['n B']):.0f})" for i, r in FA.iterrows()]
        w, dd = streak(Sx[Sx["période"] == "B"].sort_values("t").res)
        L.append(f"Sur B, toutes les entrées remplies : pire série {w} pertes d'affilée · pire baisse cumulée {dd:.0f} €.")
    if STF:
        X = flow_part(S)
        L += ["", "━━━━ FLUX (futures Gate, Corée Upbit, Hyperliquid, spot Binance) ━━━━"]
        if not len(X):
            L.append("Aucun flux reçu (Gate, Upbit et Hyperliquid injoignables depuis le serveur ?).")
        else:
            cov = {k: X[k].notna().mean() * 100 for k in FLOWK if k in X}
            L.append(f"Période des flux : {X.t.min().tz_convert(TZ):%d/%m/%y} → {X.t.max().tz_convert(TZ):%d/%m/%y} · {len(X)} signaux · "
                     "A / B redécoupés sur cette période. Signaux avec la donnée : "
                     + " · ".join(f"{k} {v:.0f} %" for k, v in cov.items()))
            for col in ENTRIES:
                b_, R, K = STF[col]
                if not len(b_): continue
                L += ["", f"— {ENTRIES[col]} · tous : A {f(b_['€ A'].iloc[0])} € · B {f(b_['€ B'].iloc[0])} ± {b_['marge B'].iloc[0]:.1f} €"]
                for _, r in R.iterrows():
                    L.append(f"{'⭐' if r.solide else '✅' if r.tient else '  '} {r.critère} {r.groupe} : A {f(r['€ A'])} € ({r['n A']:.0f}) · "
                             f"B {f(r['€ B'])} ± {r['marge B']:.1f} € ({r['n B']:.0f}, {r['gagnants % B']:.0f} % gagnants)")
                if len(K):
                    for _, r in K.head(3).iterrows():
                        L.append(f"• {r.règle} : A {f(r['€ A'])} € ({r['n A']:.0f}) · B {f(r['€ B'])} ± {r['marge B']:.1f} € ({r['n B']:.0f}, {r['gagnants % B']:.0f} % gagnants)")
    return "\n".join(L)
