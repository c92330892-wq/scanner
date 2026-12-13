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
from setups import rsi

TZ = "Europe/Paris"
COST = 0.1            # % par ordre (frais + slippage)
MIN_N = 60            # signaux minimum (pondérés) par groupe et par période
FEAT = {   # nom : (libellé, unité)
    "vol6": ("volume des 6 h d'avant", "×"), "volk": ("volume de la bougie signal", "×"), "retk": ("hausse de la bougie signal", "%"),
    "rs7": ("force contre BTC sur 7 j", "pts"), "vs90": ("écart au plus haut 90 j", "%"), "comp": ("range 14 j / range habituel", "×"),
    "tend30": ("tendance 30 j", "%"), "atr": ("volatilité 1 h (ATR)", "%"), "rsi": ("RSI 1 h", ""), "achats": ("achats au marché (Binance)", "%"),
    "liq": ("volume moyen par jour (30 j)", "M$"), "age": ("âge de cotation", "j"), "btc24": ("BTC 24 h", "%"), "btc4": ("BTC 4 h", "%"),
    "fund": ("funding (dernier connu)", "%"), "simul": ("cryptos allumées la même heure", ""), "heure": ("heure de Paris", "h")}


def features(df, btc):
    """Critères par bougie (passé seulement, bougie k incluse puisqu'elle est clôturée)."""
    o, h, l, c, v = (df[k] for k in ("open", "high", "low", "close", "vol_usd"))
    med = v.shift(1).rolling(720, min_periods=168).median()
    F = pd.DataFrame(index=df.index)
    F["vol6"] = v.shift(1).rolling(6).mean() / med
    F["volk"] = v / med
    F["retk"] = (c / o - 1) * 100
    b = btc.close.reindex(df.index, method="ffill") if btc is not None else pd.Series(np.nan, index=df.index)
    F["rs7"] = (c.pct_change(168) - b.pct_change(168)) * 100
    F["vs90"] = (c / h.rolling(2160, min_periods=336).max() - 1) * 100
    r14 = h.rolling(336).max() / l.rolling(336).min() - 1
    F["comp"] = r14 / r14.shift(336).rolling(2160, min_periods=720).median()
    F["tend30"] = c.pct_change(720) * 100
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    F["atr"] = tr.rolling(14).mean() / c * 100
    F["rsi"] = rsi(c)
    F["achats"] = df["buy_usd"] / v * 100 if "buy_usd" in df else np.nan
    F["liq"] = v.shift(1).rolling(720, min_periods=168).mean() * 24 / 1e6
    F["btc24"] = b.pct_change(24) * 100
    F["btc4"] = b.pct_change(4) * 100
    return F


def base(df, F):
    """Signal de base : bougie ≥ +3 % avec volume ≥ ×3, une fois par 12 h. Positions dans df."""
    m = ((F.retk >= 3) & (F.volk >= 3)).to_numpy().copy()
    m[:336] = False
    pos, last = [], -10 ** 9
    for p in np.flatnonzero(m):
        if p - last >= 12 and p < len(df) - 2: pos.append(p); last = p
    return pos


def manage(o, h, l, c, t0, e, risk, first_bar_up=True):
    """Gère un trade ouvert dans la bougie t0 au prix e (frais compris). Le stop est vérifié avant l'objectif (prudent).
    first_bar_up=False : dans la bougie d'entrée, on ne compte pas le haut (il a pu avoir lieu avant le remplissage).
    Renvoie le résultat en % du prix d'entrée."""
    stop, half, top, got = e * (1 - risk / 100), False, e, 0.0
    end = min(t0 + 72, len(c))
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


def trade(df, k, atr):
    """Achat au marché ~10 min après la clôture du signal k. Renvoie (€ pour 10 € risqués, risque %, hausse max 24 h %)."""
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    e = (o[k + 1] + (h[k + 1] - o[k + 1]) / 6) * (1 + COST / 100)        # ~10 min dans la bougie suivante
    risk = float(np.clip(2 * atr, 3, 25)) if atr == atr else 10.0
    pnl = manage(o, h, l, c, k + 1, e, risk)
    up = (np.nanmax(h[k + 1:min(k + 25, len(c))]) / e - 1) * 100
    return pnl / risk * 10, risk, up


WAIT = 12      # heures pendant lesquelles l'ordre limite reste posé
ENTRIES = {"res": "au marché ~10 min après le signal",
           "r50": f"ordre limite à mi-bougie du signal (repli de 50 %), posé {WAIT} h",
           "r100": f"ordre limite à l'ouverture de la bougie du signal (repli de 100 %), posé {WAIT} h"}


def pullback(df, k, frac, atr):
    """Ordre limite posé après le signal k, au prix clôture − frac × (clôture − ouverture), pendant WAIT heures.
    Stop sous le plus bas de la bougie du signal (moins ½ ATR), risque borné entre 2 et 25 %.
    Renvoie (€ pour 10 € risqués, heures d'attente) ou (nan, nan) si l'ordre n'est pas rempli."""
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    L = c[k] - frac * (c[k] - o[k])
    a = atr if atr == atr else 2.0
    for t in range(k + 1, min(k + 1 + WAIT, len(c))):
        if l[t] <= L:
            fill = min(L, o[t])                                            # ouverture sous l'ordre : rempli à l'ouverture
            e = fill * (1 + COST / 100)
            stop = l[k] * (1 - a / 200)
            risk = float(np.clip((e - stop) / e * 100, 2, 25))
            return manage(o, h, l, c, t, e, risk, first_bar_up=False) / risk * 10, t - k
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


def run(n=300, days=365, progress=None, with_funding=True):
    """Charge les données, calcule signaux, critères et résultats. Renvoie (DataFrame des signaux, nb cryptos, sans données)."""
    M, _src = data.market_caps(n)
    C = data.many_candles(list(M.crypto), "1h", n=days * 24 + 24, progress=progress)
    btc = C["BTC"][0] if "BTC" in C else data.candles("BTC", "1h", days * 24 + 24)[0]
    t_start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    rows, miss = [], []
    for _, r in M.iterrows():
        if r.crypto not in C: miss.append(r.crypto); continue
        df, p = C.pop(r.crypto)
        if pd.notna(r.prix) and r.prix > 0 and abs(p / r.prix - 1) > 0.1: miss.append(r.crypto); continue
        F = features(df, btc)
        pos = base(df, F)
        if not pos: continue
        listed = df.index[0] if df.index[0] > t_start + pd.Timedelta(days=2) else None
        fu, fst = funding(r.crypto, int(df.index[0].timestamp() * 1000)) if with_funding else (None, "inconnu")
        for k in pos:
            x = F.iloc[k].to_dict()
            res, risk, up = trade(df, k, x["atr"])
            r50, w50 = pullback(df, k, 0.5, x["atr"])
            r100, w100 = pullback(df, k, 1.0, x["atr"])
            t = df.index[k]
            x.update(crypto=r.crypto, t=t, res=res, r50=r50, r100=r100, w50=w50, w100=w100, risk=risk, up24=up,
                     age=(t - listed).total_seconds() / 86400 if listed is not None else 400.0,
                     fund=(fu.asof(t) if fu is not None and t >= fu.index[0] else np.nan),
                     futures=fst, heure=t.tz_convert(TZ).hour)
            rows.append(x)
    S = pd.DataFrame(rows)
    if len(S):
        S["simul"] = S.groupby("t").t.transform("size")
        S["w"] = 1 / S["simul"]                       # une heure de marché = 1, quel que soit le nombre de cryptos
        mid = S.t.min() + (S.t.max() - S.t.min()) / 2
        S["période"] = np.where(S.t < mid, "A", "B")
        S["famille"] = np.select([S.vs90 >= -15, S.vs90 <= -50], ["cassure (≤ 15 % du plus haut 90 j)", "rebond (≥ 50 % sous le plus haut)"],
                                 "entre les deux")
    return S, len(M) - len(miss), miss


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


def _lab(iv):
    """Intervalle lisible : « ≤ 5.6 », « > 2.4 », « 4.5 à 5.8 »."""
    if not isinstance(iv, pd.Interval): return str(iv)
    g = lambda v: f"{v:.3g}"
    if iv.left == -np.inf: return f"≤ {g(iv.right)}"
    if iv.right == np.inf: return f"> {g(iv.left)}"
    return f"{g(iv.left)} à {g(iv.right)}"


def study(S, col="res"):
    """Pour chaque critère : le meilleur groupe sur A, et ce qu'il donne sur B. Puis la meilleure combinaison de 2-3 critères.
    col = mode d'entrée (res, r50, r100) ; seuls les ordres remplis comptent, pondérés par heure entre eux."""
    S = S[S[col].notna()].copy()
    S["res"] = S[col]
    S["w"] = 1 / S.groupby("t").t.transform("size")
    if not len(S): return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    base_ = table(S.assign(tous="tous"), "tous")
    out = []
    conds = []
    for f in list(FEAT) + ["famille", "futures"]:
        if f not in S or S[f].isna().all(): continue
        g = S[f].astype(str) if f in ("famille", "futures") else bins(S, f)
        if g is None: continue
        T = table(S.assign(_g=g), "_g")
        T = T[(T["poids A"] >= MIN_N) & (T["poids B"] >= MIN_N)]
        if not len(T): continue
        bst = T["€ A"].idxmax()
        out.append(dict(critère=f, groupe=_lab(bst), **T.loc[bst].to_dict()))
        conds.append((f, g == bst if f in ("famille", "futures") else g.astype(str) == str(bst), _lab(bst)))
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


def report(S, ST, nread):
    """ST = {mode: (base_, R, K)}. Texte de l'étude : comparaison des 3 entrées, puis le détail des entrées sur repli."""
    f = lambda v, d=2: "–" if v is None or pd.isna(v) else f"{v:+.{d}f}"
    n0 = lambda v: 0 if v != v else v
    L = [f"🔬 ÉTUDE DES DÉPARTS DE HAUSSE · {nread} cryptos · {S.t.min().tz_convert(TZ):%d/%m/%y} → {S.t.max().tz_convert(TZ):%d/%m/%y}",
         "Signal : bougie 1 h ≥ +3 % avec volume ×3 (1 fois / 12 h / crypto). "
         f"{COST} % par ordre. Au marché : stop 2 × ATR (3-25 %). Sur repli : stop sous le plus bas de la bougie du signal (−½ ATR, 2-25 %). "
         "Moitié vendue à +2× le risque puis stop suiveur, 72 h max. € pour 10 € risqués. "
         "A = 6 premiers mois (choix), B = 6 suivants (vérification). Signaux d'une même heure comptés pour 1.", "",
         "COMPARAISON DES ENTRÉES"]
    for col, lab in ENTRIES.items():
        b_ = ST[col][0]
        filled = S[col].notna().mean() * 100
        wt = S["w" + col[1:]].median() if col != "res" else np.nan
        L.append(f"• {lab} : rempli {filled:.0f} %" + (f" (attente médiane {wt:.0f} h)" if wt == wt else "") + " · "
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
        FA = table(Sx.assign(w=1 / Sx.groupby("t").t.transform("size")), "famille")
        L += ["Par famille :"] + [f"• {i} : A {f(r['€ A'])} € ({n0(r['n A']):.0f}) · B {f(r['€ B'])} € ({n0(r['n B']):.0f})" for i, r in FA.iterrows()]
        w, dd = streak(Sx[Sx["période"] == "B"].sort_values("t").res)
        L.append(f"Sur B, toutes les entrées remplies : pire série {w} pertes d'affilée · pire baisse cumulée {dd:.0f} €.")
    return "\n".join(L)
