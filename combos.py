"""Quelles COMBINAISONS de conditions annoncent une vraie hausse ?

Méthode (pensée pour ne pas se tromper soi-même) :
1. Pour chaque crypto du top et chaque bougie M15 des N derniers jours, on note des conditions simples, toutes connues
   à la clôture de la bougie (rien du futur) : force vs BTC, tendance, cassure, RSI, volume, achats spot,
   compression, double signal, croisement EMA. (Funding, foule long/short, positions ouvertes et tendances H1/H4 ont été
   testés les 9-10/12 puis retirés : rien de mieux que le hasard, ou pas assez d'historique pour être jugés.)
2. Résultat d'une entrée à la clôture : objectif +X % ou stop −X/2 % (gain/risque 2), dans les 12 h ; sinon sortie au
   bout de 12 h. X est adapté à chaque crypto (3 × son mouvement habituel en 1 h sur les 7 jours d'avant). Frais compris.
   Résultat exprimé pour 10 € risqués (stop touché = −10 €, objectif = +20 €).
3. Une « entrée » = la 1re bougie où la combinaison devient vraie (pas toutes les bougies où elle reste vraie),
   au plus une toutes les 4 h par crypto.
4. On teste les conditions seules, par 2 et par 3 (jamais deux conditions du même groupe : pas « RSI > 60 » avec
   « RSI < 35 »). On CHOISIT sur les 60 % les plus anciens de l'historique, puis on VÉRIFIE sur les 40 % les plus
   récents, jamais vus pendant le choix. Seul le résultat de vérification compte.
5. Comparaison au hasard : entrer à n'importe quelle bougie de la même période, sur les cryptos où les données existent.
"""
from itertools import combinations

import numpy as np
import pandas as pd

import setups
from monsetup import FEE, detect_cross, detect_double, double_exit, double_line

TRAIN = 0.6
# stop « serré » : X ≥ 1 % (stop ≥ 0,5 %), suivi 12 h · « large » : X ≥ 4 % (stop ≥ 2 %, les frais pèsent 4 × moins), suivi 24 h
STOPS = {"serré": dict(xmin=1.0, hours=12), "large": dict(xmin=4.0, hours=24)}


def params(tf, stop="serré"):
    """Durées en nombre de bougies pour l'unité tf (5m ou 15m)."""
    bar = {"5m": 5, "15m": 15}[tf]; k = 60 // bar
    return dict(tf=tf, bar=bar, H1=k, H4=4 * k, D1=24 * k, GAP=4 * k, H=STOPS[stop]["hours"] * k,
                xmin=STOPS[stop]["xmin"], stop=stop)

# (groupe, nom, description) : deux conditions d'un même groupe ne sont jamais combinées
CONDS = [
    ("force4", "plus fort que BTC 4 h", "variation sur 4 h ≥ celle de BTC + 2 points"),
    ("force24", "plus fort que BTC 24 h", "variation sur 24 h ≥ celle de BTC + 5 points"),
    ("btc", "BTC en hausse 4 h", "BTC a monté sur les 4 dernières heures"),
    ("btc", "BTC en baisse 4 h", "BTC a baissé de plus de 1 % sur 4 h"),
    ("ema200", "au-dessus de l'EMA200", "clôture au-dessus de l'EMA200 (unité d'entrée)"),
    ("ema2050", "EMA20 > EMA50", "EMA20 au-dessus de l'EMA50 (unité d'entrée)"),
    ("cassure", "cassure du plus haut 4 h", "clôture au-dessus du plus haut des 4 h précédentes"),
    ("cassure", "cassure du plus haut 24 h", "clôture au-dessus du plus haut des 24 h précédentes"),
    ("rsi", "RSI > 60", "RSI (unité d'entrée) au-dessus de 60"),
    ("rsi", "RSI < 35", "RSI (unité d'entrée) sous 35 (survendu)"),
    ("vol", "volume ×3", "volume de la bougie ≥ 3 × la normale"),
    ("vol", "volume 4 h ×2", "volume des 4 dernières heures ≥ 2 × la normale"),
    ("comp", "compression EMA", "EMA 20/50/100/200 resserrées (écart ≤ 2 ATR)"),
    ("setup", "double signal", "ton setup double signal vient de se déclencher"),
    ("setup", "croisement EMA", "ton setup EMA serrées + croisement (EMA20 au-dessus des 50/100/200) vient de se déclencher"),
    ("spot", "spot acheteur 1 h", "achats − ventes au marché ≥ +10 % du volume sur 1 h (Binance)"),
    ("spot", "spot acheteur 4 h", "achats − ventes au marché ≥ +5 % du volume sur 4 h (Binance)"),
    ("spot", "spot vendeur 4 h", "achats − ventes au marché ≤ −5 % sur 4 h"),
]
GROUP = {n: g for g, n, _ in CONDS}
DATA = {"spot": "spot"}     # conditions qui demandent des données en plus (achats au marché : Binance seulement)


def outcome(df, X, H):
    """Pour une entrée à chaque clôture : (R net de frais, issue). 1 R = le stop. Issue 1 = objectif +X % atteint avant
    le stop −X/2 % (R = +2), −1 = stop (R = −1), 0 = ni l'un ni l'autre en 12 h (R = résultat à 12 h).
    Bougie qui touche les deux : stop (prudent). NaN si le suivi de 12 h n'est pas complet ou X inconnu."""
    hi, lo, cl = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    X = np.asarray(X, dtype=float)
    n = len(cl); R = np.full(n, np.nan); W = np.full(n, np.nan)
    m = n - H
    if m <= 0: return R, W
    idx = np.arange(m)[:, None] + np.arange(1, H + 1)[None, :]
    c = cl[:m, None]; x = X[:m, None] / 100
    up = hi[idx] >= c * (1 + x); dn = lo[idx] <= c * (1 - x / 2)
    fu = np.where(up.any(1), up.argmax(1), H); fd = np.where(dn.any(1), dn.argmax(1), H)
    w = np.where(fu < fd, 1.0, np.where(fd < H, -1.0, 0.0))
    stop = X[:m] / 200                                 # taille du stop en fraction du prix
    r = np.where(w == 1, 2.0, np.where(w == -1, -1.0, (cl[np.arange(m) + H] / cl[:m] - 1) / stop))
    R[:m], W[:m] = r - FEE / stop, w
    bad = ~np.isfinite(X) | (X <= 0)
    R[bad], W[bad] = np.nan, np.nan
    return R, W


def features(df, btc, p):
    """Conditions (booléens) et disponibilité des données pour une crypto. df enrichi (EMA, RSI, ATR)."""
    n = len(df); cl = df.close.to_numpy(); hi = df.high.to_numpy(); vol = df.volume.to_numpy()
    H1, H4, D1 = p["H1"], p["H4"], p["D1"]
    E = {q: df[f"EMA{q}"].to_numpy() for q in (20, 50, 100, 200)}
    A = df.ATR.to_numpy(); r = df.RSI.to_numpy()
    ret = lambda a, k: np.r_[np.full(k, np.nan), a[k:] / a[:-k] - 1] * 100
    b = btc.close.reindex(df.index).ffill().to_numpy() if btc is not None else np.full(n, np.nan)
    c4, c24, b4, b24 = ret(cl, H4), ret(cl, D1), ret(b, H4), ret(b, D1)
    hh4 = pd.Series(hi).shift(1).rolling(H4).max().to_numpy(); hh24 = pd.Series(hi).shift(1).rolling(D1).max().to_numpy()
    vmed = pd.Series(vol).shift(1).rolling(50).median().to_numpy()
    v4 = pd.Series(vol).rolling(H4).sum(); v4med = v4.shift(H4).rolling(7 * D1).median().to_numpy()
    spread = (np.max(list(E.values()), axis=0) - np.min(list(E.values()), axis=0)) / A
    dbl = np.zeros(n, bool)
    for s in detect_double(df): dbl[s["conf"]] = True
    crs = np.zeros(n, bool)
    for s in detect_cross(df): crs[s["conf"]] = True
    C = {
        "plus fort que BTC 4 h": c4 - b4 >= 2, "plus fort que BTC 24 h": c24 - b24 >= 5,
        "BTC en hausse 4 h": b4 > 0, "BTC en baisse 4 h": b4 < -1,
        "au-dessus de l'EMA200": cl > E[200], "EMA20 > EMA50": E[20] > E[50],
        "cassure du plus haut 4 h": cl > hh4, "cassure du plus haut 24 h": cl > hh24,
        "RSI > 60": r > 60, "RSI < 35": r < 35,
        "volume ×3": vol >= 3 * vmed, "volume 4 h ×2": v4.to_numpy() >= 2 * v4med,
        "compression EMA": spread <= 2, "double signal": dbl, "croisement EMA": crs,
    }
    have = {"spot": False}
    if "buy_usd" in df and df.buy_usd.notna().mean() > 0.9:
        bv, vv = df.buy_usd.rolling(H1).sum(), df.vol_usd.rolling(H1).sum()
        n1 = ((2 * bv - vv) / vv * 100).to_numpy()
        bv, vv = df.buy_usd.rolling(H4).sum(), df.vol_usd.rolling(H4).sum()
        n4 = ((2 * bv - vv) / vv * 100).to_numpy()
        C.update({"spot acheteur 1 h": n1 >= 10, "spot acheteur 4 h": n4 >= 5, "spot vendeur 4 h": n4 <= -5})
        have["spot"] = np.isfinite(n4)
    for _, name, _ in CONDS:
        C.setdefault(name, np.zeros(n, bool))
        C[name] = np.nan_to_num(np.asarray(C[name], dtype=float), nan=0).astype(bool)
    if have["spot"] is False: have["spot"] = np.zeros(n, bool)
    return C, have


def collect(top_n=100, days=60, progress=None, only=None, tf="15m", stop="serré"):
    import data
    p = params(tf, stop); H, H1, D1 = p["H"], p["H1"], p["D1"]
    say = progress or (lambda *a: None)
    say(0.02, "Liste des cryptos…")
    U, src = data.universe_for(top_n, only)
    syms = U.crypto.tolist()
    need = syms + (["BTC"] if "BTC" not in syms else [])
    warm = 7 * D1 + 300
    D = data.many_candles(need, tf, days * D1 + warm + H, src,
                          progress=lambda i, k: say(0.03 + 0.85 * i / k, f"Historique {tf} {i}/{k}"))
    btc = D["BTC"][0] if "BTC" in D else None
    say(0.92, "Calcul des conditions…")
    parts = []
    for cid, s in enumerate(syms):
        if s not in D: continue
        df = D[s][0]
        if len(df) < warm + 200: continue
        df = setups.enrich(df)
        h1 = (df.close / df.close.shift(H1) - 1).abs() * 100
        X = np.maximum(p["xmin"], 3 * h1.shift(1).rolling(7 * D1, min_periods=3 * D1).median()).to_numpy()
        R, W = outcome(df, X, H)
        C, have = features(df, btc, p)
        keep = np.arange(len(df)) >= warm                  # indicateurs « chauds » (EMA200, médianes sur 7 jours)
        keep &= df.index >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
        P = pd.DataFrame({k: v[keep] for k, v in C.items()})
        P["_spot"] = have["spot"][keep]
        P["R"], P["W"], P["X"], P["t"], P["coin"] = R[keep], W[keep], X[keep], df.index[keep], cid
        parts.append(P)
    say(1.0, "Terminé")
    if not parts: return dict(rows=pd.DataFrame(), syms=syms, days=days, p=p)
    rows = pd.concat(parts, ignore_index=True)
    cut = rows.t.quantile(TRAIN)
    rows["train"] = rows.t < cut
    return dict(rows=rows, syms=syms, days=days, cut=cut, n_coins=rows.coin.nunique(), p=p)


def _entries(m, coin, GAP):
    """Indices des entrées : 1re bougie où m devient vrai, au plus une toutes les GAP bougies par crypto."""
    prev = np.r_[False, m[:-1]] & (np.r_[-1, coin[:-1]] == coin)
    e = np.flatnonzero(m & ~prev)
    if len(e) < 2: return e
    keep = np.ones(len(e), bool)
    last = {}
    for j, i in enumerate(e):                       # boucle courte : les entrées sont rares
        c = coin[i]
        if c in last and i - last[c] < GAP: keep[j] = False
        else: last[c] = i
    return e[keep]


EP = "4h"     # des entrées de plusieurs cryptos dans la même tranche de 4 h = un seul épisode (souvent le même mouvement de BTC)


def _episodes(e, R, ep):
    """Résultat moyen par épisode (les entrées e regroupées par tranche de 4 h, toutes cryptos confondues)."""
    if not len(e): return np.array([])
    _u, inv = np.unique(ep[e], return_inverse=True)
    return np.bincount(inv, R[e]) / np.bincount(inv)


def _stats(r, b):
    """moyenne, marge (1 SE) et verdict d'un groupe d'entrées r face au hasard b (R)."""
    n = len(r); m = r.mean() if n else np.nan
    base = float(b) if np.isscalar(b) else (b.mean() if len(b) else np.nan)
    se = r.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    if n < 20 or not np.isfinite(se): v = "⚪ trop peu de cas"
    elif m - base >= 2 * se and m > 0: v = "🟢 bat le hasard ET gagne de l'argent"
    elif m - base >= 2 * se: v = "🟡 bat le hasard mais perd quand même"
    elif m > base: v = "⚪ un peu mieux que le hasard, pas prouvé"
    else: v = "🔴 pas mieux que le hasard"
    return n, m, base, se, v


def evaluate(V, max_k=3, min_train=40, top=15):
    """Toutes les combinaisons cohérentes (1 à max_k conditions de groupes différents). Classement sur la période de
    choix uniquement ; la période de vérification ne sert qu'à juger."""
    x = V["rows"]
    if not len(x): return dict(table=pd.DataFrame(), tested=0, kept=0)
    R = x.R.to_numpy(); ok = np.isfinite(R)
    coin = x.coin.to_numpy(); tr = x.train.to_numpy(); W = x.W.to_numpy()
    day = x.t.dt.tz_convert("Europe/Paris").dt.date.to_numpy()
    ep = x.t.dt.floor(EP).astype("int64").to_numpy()
    names = [n for _, n, _ in CONDS]
    M = {n: x[n].to_numpy() & ok for n in names}
    combos = [c for k in range(1, max_k + 1) for c in combinations(names, k) if len({GROUP[n] for n in c}) == k]
    res, BASE = [], {}
    for c in combos:
        m = M[c[0]].copy()
        for n in c[1:]: m &= M[n]
        # « hasard » = toutes les bougies où les données de la combinaison existent ; ne dépend que des sources
        # utilisées : calculé une fois par jeu de sources (garder un masque par combinaison saturait la mémoire)
        key = frozenset(DATA[GROUP[n]] for n in c if GROUP[n] in DATA)
        if key not in BASE:
            av = ok.copy()
            for d in key: av &= x["_" + d].to_numpy()
            BASE[key] = (R[av & tr].mean() if (av & tr).any() else np.nan, R[av & ~tr].mean() if (av & ~tr).any() else np.nan)
        e = _entries(m, coin, V["p"]["GAP"])
        et, ev = e[tr[e]], e[~tr[e]]
        if len(et) < min_train: continue
        rt = _episodes(et, R, ep); bt, bv = BASE[key]
        if len(rt) < 20: continue
        se = rt.std(ddof=1) / np.sqrt(len(rt))
        t = (rt.mean() - bt) / se if np.isfinite(bt) and se > 0 else np.nan
        res.append(dict(c=c, et=et, ev=ev, bv=bv, t=t, rt=rt.mean(), bt=bt))
    if not res: return dict(table=pd.DataFrame(), tested=len(combos), kept=0)
    # sur TOUTES les combinaisons retenues : combien battent le hasard en vérification (le hasard seul en donnerait ~2-3 %)
    good = 0
    for r in res:
        n, m, b, se, _ = _stats(_episodes(r["ev"], R, ep), r["bv"])
        r["vt"] = bool(n >= 20 and np.isfinite(se) and m - b >= 2 * se)
        r["win"] = r["vt"] and m > 0
        good += r["vt"]
    kept = len(res)
    strong = [r for r in res if np.isfinite(r["t"]) and r["t"] >= 2]     # battaient nettement le hasard au choix
    res_all = res
    res = sorted(res, key=lambda r: -np.nan_to_num(r["t"], nan=-1e9))[:top]
    def row(r):
        ev = r["ev"]
        n, m, b, se, v = _stats(_episodes(ev, R, ep), r["bv"])
        return {"verdict": v, "combinaison": " + ".join(r["c"]), "n choix": len(r["et"]), "ép choix": len(set(ep[r["et"]])),
                "€ choix": r["rt"] * 10, "trades vérif": len(ev),
                    "hasard choix €": r["bt"] * 10, "n vérif": n, "€ vérif": m * 10, "marge ±€": 2 * se * 10,
                    "hasard vérif €": b * 10, "objectif atteint %": (W[ev] == 1).mean() * 100 if n else np.nan,
                    "stop %": (W[ev] == -1).mean() * 100 if n else np.nan,
                    "cryptos": len(set(coin[ev])), "jours": len(set(day[ev]))}
    both = sorted([r for r in strong if r["vt"]], key=lambda r: -_episodes(r["ev"], R, ep).mean())[:10]
    return dict(table=pd.DataFrame([row(r) for r in res]), both=pd.DataFrame([row(r) for r in both]), tested=len(combos), kept=kept, good=good, strong=len(strong),
                strong_ok=sum(r["vt"] for r in strong), strong_win=sum(r["win"] for r in strong),
                win=sum(r["win"] for r in res_all), 
                base_train=R[ok & tr].mean() * 10, base_test=R[ok & ~tr].mean() * 10)


def text(V, E):
    x = V["rows"]
    if not len(x) or not len(E["table"]): return "Aucune donnée ou aucune combinaison avec assez de cas."
    T = E["table"]
    f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m %Hh")
    exp = max(1, round(E["kept"] * 0.025))
    p = V["p"]
    L = [f"Combinaisons · {p['tf']} · stop {p['stop']} (≥ {p['xmin'] / 2:g} %, suivi {p['H'] // p['H1']} h) · {V['days']} j · {V['n_coins']} cryptos · {len(x):,} bougies".replace(f"{len(x):,}", f"{len(x):,}".replace(",", " ")),
         f"Choix sur {f(x.t.min())} → {f(V['cut'])} · vérification sur {f(V['cut'])} → {f(x.t.max())} (jamais vue pendant le choix)",
         f"Règle testée : achat à la clôture, objectif +X % (2 × le risque), stop −X/2 %, {p['H'] // p['H1']} h max ; X adapté à chaque crypto. "
         "€ = gain moyen pour 10 € risqués, frais compris. Plusieurs cryptos dans la même tranche de 4 h = UN épisode "
         "(souvent le même mouvement de BTC) : n = nombre d'épisodes, c'est lui qui compte pour la marge d'erreur.",
         f"Entrer au hasard : {E['base_train']:+.2f} € (choix) / {E['base_test']:+.2f} € (vérif).",
         f"{E['tested']} combinaisons cohérentes, {E['kept']} avec assez de cas. En vérification, {E['good']} battent le hasard "
         f"(la chance seule en donnerait ~{exp}), dont {E['win']} gagnent de l'argent.",
         f"LE TEST QUI COMPTE : {E['strong']} battaient nettement le hasard au choix ; {E['strong_ok']} le battent encore en "
         f"vérification (la chance seule : ~{max(1, round(E['strong'] * 0.025))}), dont {E['strong_win']} gagnent de l'argent.",
         ""]
    B = E.get("both", pd.DataFrame())
    blocks = [(f"✅ Celles qui battent le hasard SUR LES DEUX PÉRIODES ({len(B)}, meilleures d'abord) :", B),
              (f"Les {len(T)} meilleures sur la période de choix, et ce qu'elles ont donné ensuite :", T)]
    for title, D_ in blocks:
        L.append(title if len(D_) else "✅ Aucune combinaison ne bat le hasard sur les deux périodes.")
        for _, r in D_.iterrows():
                L.append(f"{r.verdict} · {r.combinaison} : choix {r['€ choix']:+.2f} € (n {r['ép choix']} épisodes / {r['n choix']} trades, "
                     f"hasard {r['hasard choix €']:+.2f}) → vérif {r['€ vérif']:+.2f} € ± {r['marge ±€']:.2f} (n {r['n vérif']} épisodes / "
                     f"{r['trades vérif']} trades, {r.cryptos} cryptos, {r.jours} jours, "
                     f"objectif {r['objectif atteint %']:.0f} %, stop {r['stop %']:.0f} %) · hasard {r['hasard vérif €']:+.2f} €")
        L.append("")
    return "\n".join(L)


# ---------------- règles RETENUES (validées sur un an de M5 jamais vu, test long du 10/12) ----------------
# Seules ces deux règles sont utilisées dans 🧩 Candidats. FIGÉES : on ne les change plus, pour juger honnêtement
# leur résultat sur les jours qui suivent (FROZEN).
FROZEN = pd.Timestamp("2026-12-10 10:30", tz="UTC")
RULES_TF, RULES_STOP = "5m", "large"
RULES = [
    ("plus fort que BTC 24 h", "RSI < 35", "volume ×3"),           # +1,20 € ± 1,04 sur 11 mois jamais vus, positive chaque trimestre
    ("plus fort que BTC 24 h", "BTC en baisse 4 h", "RSI < 35"),   # +1,14 € ± 1,63, positive chaque trimestre
]
# MACD (12, 26, 9) à la place du RSI < 35 ou avec lui, testé le 11/12 sur un an : perd dans les 6 variantes (−2,13 à −0,55 €) → abandonné.
# Les règles « funding négatif » du 10/12 matin ont été jugées sur un an (top 50 et top 100) : au niveau du hasard → abandonnées.
LIVE_TOP = 50      # test long : +1,1 € (top 50) contre ≈ 0 € pour les cryptos 51 à 100 → on ne scanne que le top 50
assert all(n in GROUP for r in RULES for n in r)
assert all(len({GROUP[n] for n in r}) == len(r) for r in RULES)


# Force vs BTC 24 h ≥ +4 au lieu de +5, testé le 11/12 sur un an : trades ajoutés +0,11 € (règle 1) et −0,70 € (règle 2) → on garde +5.


# Marché haussier (BTC en hausse 4 h), testé le 12/12 sur un an : 4 idées (règle 1 quand BTC monte, miroir règle 2, repli RSI < 40
# en tendance, cassure 24 h + volume) → −1,97 à −0,19 €, aucune positive → abandonné.


def _rule_mask(C, r):
    m = C[r[0]].copy()
    for n in r[1:]: m = m & C[n]
    return m


def forward(V):
    """Résultat des règles figées sur les bougies postérieures au choix (FROZEN) : le vrai test."""
    x = V["rows"]; p = V.get("p", {})
    if not len(x) or p.get("tf") != RULES_TF or p.get("stop") != RULES_STOP: return None
    R = x.R.to_numpy(); ok = np.isfinite(R); new = (x.t >= FROZEN).to_numpy() & ok
    coin = x.coin.to_numpy(); W = x.W.to_numpy(); ep = x.t.dt.floor(EP).astype("int64").to_numpy()
    out, alle = [], []
    for r in RULES:
        m = np.ones(len(x), bool)
        for n in r: m &= x[n].to_numpy()
        e = _entries(m & ok, coin, p["GAP"]); e = e[new[e]]
        alle.append(e)
        out.append({"règle": " + ".join(r), "n": len(e), "ép": len(set(ep[e])), "€": _episodes(e, R, ep).mean() * 10 if len(e) else np.nan,
                    "objectif %": (W[e] == 1).mean() * 100 if len(e) else np.nan})
    e = np.unique(np.concatenate(alle)) if alle else np.array([], int)
    n, m, b, se, v = _stats(_episodes(e, R, ep), R[new])
    return dict(table=pd.DataFrame(out), n=n, trades=len(e), m=m * 10, base=b * 10, marge=2 * se * 10, verdict=v,
                win=(W[e] == 1).mean() * 100 if n else np.nan, since=FROZEN, last=x.t[new].max() if new.any() else None)


def forward_text(Fw):
    if Fw is None: return "Suivi des règles retenues : relance le test en M5, stop large, pour le voir."
    f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m %Hh")
    if not Fw["n"]: return f"Suivi des règles retenues : aucune alerte depuis {f(Fw['since'])} (ou suivi de 24 h pas encore terminé)."
    L = [f"SUIVI DES 2 RÈGLES RETENUES, FIGÉES LE 10/12 (données neuves {f(Fw['since'])} → {f(Fw['last'])}, suivi 24 h terminé) :",
         f"{Fw['verdict']} · toutes règles : {Fw['m']:+.2f} € ± {Fw['marge']:.2f} pour 10 € risqués (n {Fw['n']} épisodes / {Fw['trades']} trades, objectif {Fw['win']:.0f} %) "
         f"· hasard {Fw['base']:+.2f} €"]
    for _, r in Fw["table"].iterrows():
        L.append(f"  {r['règle']} : " + (f"{r['€']:+.2f} € ({r['ép']} épisodes / {r.n} trades, objectif {r['objectif %']:.0f} %)" if r.n else "aucune alerte"))
    return "\n".join(L)


MARKET_N = 5                         # « à prendre » : on montre TOUT (en cacher prêtait à confusion)
TAKE_H, FOLLOW_H, FOLLOW_MAX = 2, 24, 20     # « à prendre » : signal de moins de 2 h ; suivi : tous les signaux des 24 h


WATCH_MIN = 3        # « à surveiller » : déjà au moins +3 points plus forte que BTC sur 24 h (la règle demande +5)


def rsi_drop(close, n=14, level=35):
    """Baisse de prix (en prix) qu'il faudrait sur UNE bougie pour que le RSI (Wilder, comme TradingView) passe sous `level`.
    RSI' < L  <=>  dn' > up' * (100 - L) / L, avec up' = up (n-1)/n et dn' = (dn (n-1) + d) / n."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().iat[-1]
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().iat[-1]
    return max(0.0, (n - 1) * (up * (100 - level) / level - dn))


def live(top_n=100, progress=None, only=None, fresh_h=FOLLOW_H, no_memes=False):
    """Cryptos où une règle retenue s'est allumée dans les `fresh_h` dernières heures (bougies M5 clôturées).
    « à prendre » : signal de moins de TAKE_H heures, prix encore proche de l'entrée ; les autres sont suivis
    (en cours, objectif atteint, stop touché) pour qu'un trade ouvert ne disparaisse jamais de la liste."""
    import data
    say = progress or (lambda *a: None)
    p = params(RULES_TF, RULES_STOP)
    U, src = data.universe_for(top_n, only)
    syms = U.crypto.tolist()
    memes = data.meme_coins()[0] if no_memes else set()
    gone = [x for x in syms if x in memes]
    syms = [x for x in syms if x not in memes]
    need = syms + (["BTC"] if "BTC" not in syms else [])
    n = 7 * p["D1"] + 400
    D = data.many_candles(need, RULES_TF, n, src, progress=lambda i, k: say(0.05 + 0.9 * i / k, f"Bougies M5 {i}/{k}"))
    btc = D["BTC"][0] if "BTC" in D else None
    rows, watch = [], []
    b4_now = (btc.close.iat[-1] / btc.close.iat[-1 - p["H4"]] - 1) * 100 if btc is not None and len(btc) > p["H4"] else np.nan
    for s in syms:
        if s not in D or s == "BTC" and "BTC" not in U.crypto.values: continue
        df, price = D[s]
        if len(df) < 4 * p["D1"]: continue
        df = setups.enrich(df)
        h1 = (df.close / df.close.shift(p["H1"]) - 1).abs() * 100
        X = np.maximum(p["xmin"], 3 * h1.shift(1).rolling(7 * p["D1"], min_periods=3 * p["D1"]).median()).to_numpy()
        C, _ = features(df, btc, p)
        cl = df.close.to_numpy(); last = len(df) - 1
        bc = btc.close.reindex(df.index).ffill().to_numpy() if btc is not None else np.full(len(df), np.nan)
        # force contre BTC À LA BOUGIE DU SIGNAL (et non maintenant : une crypto qui a rechuté depuis reste un vrai signal)
        rel = lambda h: np.r_[np.full(h, np.nan), (cl[h:] / cl[:-h] - bc[h:] / bc[:-h]) * 100]
        F4, F24 = rel(p["H4"]), rel(p["D1"]); lo = last - fresh_h * p["H1"] + 1
        # 👀 à surveiller : la base des 2 règles (plus forte que BTC 24 h) est là, il manque le déclencheur (RSI < 35 + volume ou BTC)
        if np.isfinite(F24[last]) and F24[last] >= WATCH_MIN and np.isfinite(bc[last - p["D1"] + 1]):
            dd = rsi_drop(df.close); alert = cl[last] - dd
            b24 = bc[last] / bc[last - p["D1"] + 1] - 1                    # BTC supposé inchangé pendant la chute
            f_after = ((alert / cl[last - p["D1"] + 1] - 1) - b24) * 100 if alert > 0 else np.nan
            watch.append({"crypto": s, "vs BTC 24 h": F24[last], "RSI M5": df.RSI.iat[-1], "prix": price,
                          "alerte RSI < 35": alert if alert > 0 else np.nan, "chute %": dd / cl[last] * 100,
                          "force après chute": f_after, "objectif %": X[last]})
        for r in RULES:
            m = _rule_mask(C, r)
            # PAS besoin que la règle soit encore vraie maintenant : comme dans le test, l'entrée est la bougie où elle
            # s'allume (volume ×3 ne dure souvent qu'une bougie). La ligne reste 2 h, avec son état (objectif, stop…).
            on = np.flatnonzero(m[lo:last + 1] & ~np.r_[False, m[:-1]][lo:last + 1])
            if not len(on): continue                            # allumée avant la fenêtre : trop tard
            k = lo + on[-1]
            if not np.isfinite(X[k]): continue
            e = df.close.iat[k]; x = X[k]
            # comme dans le test : le PREMIER touché compte (même bougie : stop, prudent) ; après, le trade est fini
            aft = df.iloc[k + 1:k + 1 + p["H"]]
            up_ = np.flatnonzero(aft.high.to_numpy() >= e * (1 + x / 100)); dn_ = np.flatnonzero(aft.low.to_numpy() <= e * (1 - x / 200))
            fu_, fd_ = (up_[0] if len(up_) else np.inf), (dn_[0] if len(dn_) else np.inf)
            etat = ("❌ stop déjà touché" if np.isfinite(fd_) and fd_ <= fu_ else
                  "✅ objectif déjà atteint" if np.isfinite(fu_) else
                  "⚠️ déjà parti" if price > e * (1 + x / 400) else "🟢 encore valable")
            fv = _fvg_target(df, X, [k], p)              # l'objectif tombe-t-il dans un gros FVG (vu à l'entrée) ?
            f5, f15 = fv["fvg5_1"][0] == 1, fv["fvg15_1"][0] == 1
            fvg = "5 + 15 min" if f5 and f15 else "5 min" if f5 else "15 min" if f15 else ""
            rows.append({"état": etat, "crypto": s, "règle": " + ".join(r), "allumée": df.index[k] + pd.Timedelta(minutes=p["bar"]),
                         "FVG": fvg, "bas FVG": fv["fvgb"][0],
                         "entrée": e, "objectif": e * (1 + x / 100), "stop": e * (1 - x / 200), "objectif %": x,
                         "prix": price, "écart %": (price / e - 1) * 100, "vs BTC 4 h": F4[k], "vs BTC 24 h": F24[k]})
    say(1.0, "Terminé")
    W = pd.DataFrame(watch)
    if len(W):
        W["note"] = np.where(W["vs BTC 24 h"] < 5, "presque (force < +5)",
                    np.where(W["force après chute"] < 5, "la chute lui ferait perdre la force", "prête"))
        W["_o"] = W["note"].map({"prête": 0, "presque (force < +5)": 1}).fillna(2)
        W = W.sort_values(["_o", "chute %"]).drop(columns="_o").reset_index(drop=True)
    if len(W) and rows:
        # pas de doublon avec les candidats : une crypto déjà signalée n'est surveillée que si son trade est TERMINÉ
        # (objectif ou stop) ET que le signal a plus de 4 h (dans le test, une crypto n'a qu'une entrée toutes les 4 h)
        R_ = pd.DataFrame(rows).sort_values("allumée").drop_duplicates("crypto", keep="last").set_index("crypto")
        gap = pd.Timedelta(minutes=p["GAP"] * p["bar"])
        def _keep(c):
            if c not in R_.index: return True
            r = R_.loc[c]
            return r["état"].startswith(("✅", "❌")) and pd.Timestamp.now(tz="UTC") - r["allumée"] >= gap
        W = W[W.crypto.map(_keep)].reset_index(drop=True)
        for i in W.index[W.crypto.isin(R_.index)]:
            r = R_.loc[W.at[i, "crypto"]]
            quoi = "STOP touché" if r["état"].startswith("❌") else "objectif atteint"
            W.at[i, "note"] += f" · trade précédent ({r['allumée'].tz_convert('Europe/Paris'):%H:%M}) : {quoi}"
    if not rows:
        E_ = pd.DataFrame(); E_.attrs = dict(memes_out=gone, watch=W, btc4=b4_now); return E_
    T = pd.DataFrame(rows).sort_values("allumée", ascending=False, kind="stable")   # même bougie : la règle 1 d'abord, toujours
    # une ligne par crypto : la règle la plus récente, avec le nombre de règles allumées
    T["règles"] = T.groupby("crypto").règle.transform("count")
    T = T.drop_duplicates("crypto")
    # signal de marché : beaucoup de cryptos allumées à la même bougie = c'est BTC qui a bougé, pas elles
    T["marché"] = T.groupby("allumée").crypto.transform("count") >= MARKET_N
    # les 2 règles exigent déjà « plus fort que BTC 24 h » à la bougie du signal : rien à écarter, on signale seulement
    # quand beaucoup de cryptos s'allument ensemble (même pari sur BTC)
    n_all, drop = len(T), 0
    age = pd.Timestamp.now(tz="UTC") - T["allumée"]
    T["à prendre"] = T["état"].str.startswith("🟢") & (age <= pd.Timedelta(hours=TAKE_H))
    T.loc[~T["à prendre"] & T["état"].str.startswith("🟢"), "état"] = "⏳ en cours (ni objectif ni stop)"
    take = T[T["à prendre"]].sort_values("allumée", ascending=False)        # le plus récent d'abord : le plus proche de l'entrée testée
    follow = T[~T["à prendre"]].sort_values("allumée", ascending=False)
    # un trade possiblement ouvert (ni objectif ni stop) n'est JAMAIS caché ; on ne coupe que les trades déjà terminés
    done_ = follow["état"].str.startswith(("✅", "❌"))
    keep_done = max(0, FOLLOW_MAX - int((~done_).sum()))
    follow = pd.concat([follow[~done_], follow[done_].head(keep_done)]).sort_values("allumée", ascending=False)
    take_ = take
    out = pd.concat([take_, follow]).reset_index(drop=True)
    out.attrs = dict(total=n_all, market_drop=drop, memes_out=gone, hidden=n_all - len(out), n_take=len(take_), watch=W, btc4=b4_now)
    return out


def watch_text(T, fmt=lambda v: f"{v:.6g}"):
    W = T.attrs.get("watch")
    if W is None: return ""
    b4 = T.attrs.get("btc4", np.nan)
    L = [f"\n👀 À SURVEILLER (déjà plus fortes que BTC sur 24 h, il manque le déclencheur) · BTC 4 h {b4:+.1f} %"
         + (" → déclencheur « BTC en baisse » déjà là" if b4 < -1 else " (règle 2 : il faut BTC < −1 % sur 4 h)")]
    if not len(W): return L[0] + "\n   aucune en ce moment."
    for _, r in W.iterrows():
        al = (f"alarme TradingView : prix sous {fmt(r['alerte RSI < 35'])} (≈ −{r['chute %']:.1f} % d'un coup → RSI M5 < 35)"
              if r["chute %"] > 0 and np.isfinite(r["alerte RSI < 35"]) else "RSI M5 déjà sous 35 : il manque volume ×3 ou BTC en baisse")
        L.append(f"   {'👀' if r.note.startswith('prête') else '·'} {r.crypto} · vs BTC 24 h {np.floor(r['vs BTC 24 h'] * 10) / 10:+.1f} pts · RSI M5 {r['RSI M5']:.0f} · "
                 f"prix {fmt(r.prix)} · {al}" + ("" if r.note == "prête" else f" · {r.note.replace('prête · ', '')}"))
    return "\n".join(L)


def live_text(T, fmt=lambda v: f"{v:.6g}"):
    now = pd.Timestamp.now(tz="Europe/Paris").strftime("%d/%m %H:%M")
    if not len(T): return f"Candidats {now} : aucune des 2 règles allumée dans les {FOLLOW_H} dernières heures." + watch_text(T, fmt)
    a = T.attrs
    line = lambda r: (f"{r['état']} · {r.crypto} · {r['règle']} · allumée {r['allumée'].tz_convert('Europe/Paris'):%d/%m %H:%M} · "
                      f"entrée {fmt(r['entrée'])} · objectif {fmt(r.objectif)} (+{r['objectif %']:.1f} %) · stop {fmt(r.stop)} "
                      f"(−{r['objectif %'] / 2:.1f} %) · prix {fmt(r.prix)} ({r['écart %']:+.1f} %) · vs BTC 24 h {r['vs BTC 24 h']:+.1f} pts"
                      + (" · ⚠️ allumée avec le marché" if r["marché"] else "")
                      + (f" · ⚠️ objectif dans un gros FVG {r['FVG']} (bas {fmt(r['bas FVG'])}) : passe ton tour" if r.get("FVG") else ""))
    L = [f"Candidats {now} (2 règles retenues, M5, stop large) : {a.get('total', len(T))} signaux sur {FOLLOW_H} h"
         + (f", dont {a['market_drop']} écartés (signal de marché, pas plus forts que BTC)" if a.get("market_drop") else "")
         + (f" · {a['hidden']} non affichés (déjà terminés : objectif ou stop)" if a.get("hidden") else "") + "."
         + (f" Meme coins écartés : {len(a['memes_out'])}." if a.get("memes_out") else "")]
    tk, fo = T[T["à prendre"]], T[~T["à prendre"]]
    L.append(f"\n🟢 À PRENDRE (signal de moins de {TAKE_H} h, prix encore proche de l'entrée) :" if len(tk)
             else f"\n🟢 À PRENDRE : rien en ce moment (aucun signal récent de moins de {TAKE_H} h encore valable).")
    L += [line(r) for _, r in tk.iterrows()]
    if len(fo):
        L.append(f"\nSUIVI des signaux des {FOLLOW_H} dernières heures (ne pas entrer : trop tard) :")
        L += [line(r) for _, r in fo.iterrows()]
    return "\n".join(L) + watch_text(T, fmt)


# ---------------- test long des règles retenues (sans les re-choisir) ----------------
CHOICE = (pd.Timestamp("2026-11-10", tz="UTC"), FROZEN)   # période où elles ont été choisies
BASE_STEP = 6          # hasard : une bougie M5 sur 6 (toutes les 30 min), assez pour une moyenne fiable


def outcome_at(df, X, idx, H, with_exit=False):
    """Comme outcome(), mais seulement aux bougies idx (beaucoup moins de mémoire sur un an de M5).
    with_exit : renvoie aussi le nombre de bougies jusqu'à la sortie (objectif, stop ou fin des H bougies)."""
    hi, lo, cl = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    idx = np.asarray(idx, dtype=int); idx = idx[idx + H < len(cl)]
    R = np.full(len(idx), np.nan); W = np.full(len(idx), np.nan); OUT = np.full(len(idx), H)
    for a in range(0, len(idx), 5000):                         # par paquets : 5000 × 288 bougies au plus en mémoire
        k = idx[a:a + 5000]; x = X[k][:, None] / 100; c = cl[k][:, None]
        j = k[:, None] + np.arange(1, H + 1)[None, :]
        up = hi[j] >= c * (1 + x); dn = lo[j] <= c * (1 - x / 2)
        fu = np.where(up.any(1), up.argmax(1), H); fd = np.where(dn.any(1), dn.argmax(1), H)
        w = np.where(fu < fd, 1.0, np.where(fd < H, -1.0, 0.0)); stop = X[k] / 200
        r = np.where(w == 1, 2.0, np.where(w == -1, -1.0, (cl[k + H] / cl[k] - 1) / stop))
        R[a:a + 5000], W[a:a + 5000] = r - FEE / stop, w
        OUT[a:a + 5000] = np.where(w == 1, fu + 1, np.where(w == -1, fd + 1, H))
    bad = ~np.isfinite(X[idx]); R[bad] = np.nan; W[bad] = np.nan
    return (idx, R, W, OUT) if with_exit else (idx, R, W)


# ---- sorties à comparer ----
# Objectifs et stops en multiples de X (l'objectif actuel, ≥ 4 %), et en ZONES du graphique, définies sur la montée des
# 24 h (plus bas L → plus haut H, avant l'entrée) et la chute qui a donné le signal (H → entrée e) :
TGT_KEYS = [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, None,          # None = pas d'objectif : vente au bout de 24 h
            "fib50", "fib618", "h24", "ext1272", "fvg"]
STP_KEYS = [0.25, 0.5, 0.75, 1.0, "creux24h", "fib618", "fib786", "fvg"]
TGT_NAMES = {"fib50": "retour à 50 % de la chute (Fibonacci)", "fib618": "retour à 61,8 % de la chute (Fibonacci)",
             "h24": "retour au plus haut 24 h", "ext1272": "extension 1,272 de la montée",
             "fvg": "comblement du FVG baissier laissé par la chute"}
STP_NAMES = {"creux24h": "sous le plus bas 24 h", "fib618": "sous le 61,8 % de la montée (Fibonacci)",
             "fib786": "sous le 78,6 % de la montée (Fibonacci)", "fvg": "sous le FVG haussier non comblé de la montée"}
STP_MIN, TGT_MIN = 0.5, 0.6        # un stop est au moins à 0,5 % sous l'entrée ; un objectif au moins à +0,6 % (les frais)
# Zone absente (pas de FVG, objectif trop près, niveau déjà sous le prix…) : objectif actuel / niveau suivant / plus bas 24 h.
# La part des trades où la zone existait vraiment est affichée.


def _gname(t, sm):
    return f"g_{t}_{sm}"


def _zones(hi, lo, e, j, D1, X):
    """Prix des objectifs et des stops « zones » pour une entrée à e (clôture de la bougie j), et s'ils existaient vraiment."""
    a = j - D1 + 1
    ih = a + int(np.argmax(hi[a:j + 1])); Hh = hi[ih]
    il = a + int(np.argmax(-lo[a:ih + 1])); Ll = lo[il]
    tmin, smax = e * (1 + TGT_MIN / 100), e * (1 - STP_MIN / 100)
    fallback_t = e * (1 + X / 100)
    T, Tok = {}, {}
    drop = Hh - e
    for kk, v in (("fib50", e + .5 * drop), ("fib618", e + .618 * drop), ("h24", Hh), ("ext1272", Ll + 1.272 * (Hh - Ll))):
        Tok[kk] = bool(drop > 0 and v >= tmin); T[kk] = v if Tok[kk] else fallback_t
    # FVG baissier pendant la chute (entre le plus haut et l'entrée) : bas[i-2] > haut[i] ; comblé quand le prix remonte au bas[i-2]
    top = np.inf
    for i in range(max(ih + 2, a + 2), j + 1):
        z = lo[i - 2]
        if z > hi[i] and z >= tmin and (i == j or hi[i + 1:j + 1].max() < z): top = min(top, z)
    Tok["fvg"] = bool(np.isfinite(top)); T["fvg"] = top if Tok["fvg"] else fallback_t
    S, Sok = {}, {}
    low24 = min(lo[a:j + 1].min() * 0.998, smax)
    S["creux24h"], Sok["creux24h"] = low24, True
    rng = Hh - Ll
    f786 = (Hh - .786 * rng) * 0.998
    Sok["fib786"] = bool(rng > 0 and f786 <= smax); S["fib786"] = f786 if Sok["fib786"] else low24
    f618 = (Hh - .618 * rng) * 0.998
    Sok["fib618"] = bool(rng > 0 and f618 <= smax); S["fib618"] = f618 if Sok["fib618"] else S["fib786"]
    # FVG haussier pendant la montée (entre le plus bas et le plus haut) : bas[i] > haut[i-2], jamais revisité jusqu'à l'entrée
    best = -np.inf
    for i in range(max(il + 2, a + 2), ih + 1):
        z = hi[i - 2]
        if i < j and lo[i] > z and lo[i + 1:j + 1].min() > z and z * 0.998 <= smax: best = max(best, z * 0.998)
    Sok["fvg"] = bool(np.isfinite(best)); S["fvg"] = best if Sok["fvg"] else low24
    return T, Tok, S, Sok


def _exit_grid(df, X, k, H, p):
    """Pour chaque entrée k, le résultat (R net de frais, 1 R = la distance du stop) de chaque couple objectif / stop.
    Même règle que le test : bougie qui touche les deux = stop ; sinon vente à la clôture au bout de H bougies.
    Aussi : montée max (mfe) et baisse max (mae) en % pendant les 24 h, sans tenir compte d'aucun stop ;
    distance (%) de chaque zone (dt_*, ds_*) et si elle existait vraiment (ft_*, fs_*)."""
    hi, lo, cl = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    nan = lambda: np.full(len(k), np.nan)
    out = {_gname(t, sm): nan() for t in TGT_KEYS for sm in STP_KEYS}
    out.update(mfe=nan(), mae=nan(), **{f"dt_{z}": nan() for z in TGT_NAMES}, **{f"ft_{z}": nan() for z in TGT_NAMES},
               **{f"ds_{z}": nan() for z in STP_NAMES}, **{f"fs_{z}": nan() for z in STP_NAMES})
    for i, j in enumerate(k):
        if j + H >= len(cl) or j < p["D1"] or not np.isfinite(X[j]): continue
        e = cl[j]; h = hi[j + 1:j + H + 1]; l = lo[j + 1:j + H + 1]; end = cl[j + H]
        out["mfe"][i] = (h.max() / e - 1) * 100; out["mae"][i] = (l.min() / e - 1) * 100
        T, Tok, S, Sok = _zones(hi, lo, e, j, p["D1"], X[j])
        for z in TGT_NAMES: out[f"dt_{z}"][i] = (T[z] / e - 1) * 100; out[f"ft_{z}"][i] = Tok[z]
        for z in STP_NAMES: out[f"ds_{z}"][i] = (1 - S[z] / e) * 100; out[f"fs_{z}"][i] = Sok[z]
        tp = {t: (None if t is None else T[t] if isinstance(t, str) else e * (1 + X[j] * t / 100)) for t in TGT_KEYS}
        sp_ = {sm: (S[sm] if isinstance(sm, str) else e * (1 - X[j] * sm / 100)) for sm in STP_KEYS}
        ft_ = {}
        for t, v in tp.items():
            if v is None: ft_[t] = H
            else: w = np.flatnonzero(h >= v); ft_[t] = w[0] if len(w) else H
        for sm, sp in sp_.items():
            frac = 1 - sp / e
            w = np.flatnonzero(l <= sp); fs = w[0] if len(w) else H
            for t, v in tp.items():
                ft = ft_[t]
                if fs < H and fs <= ft: r = -1.0                                   # stop d'abord (ou même bougie : prudent)
                elif ft < H: r = (v / e - 1) / frac
                else: r = (end / e - 1) / frac
                out[_gname(t, sm)][i] = r - FEE / frac
    return out


# ---------------- objectif dans un FVG ? (11/12) ----------------
# FVG baissier (le prix est descendu en laissant un trou) AU-DESSUS du prix : bas de la bougie i-2 > haut de la bougie i.
# « Non comblé » : depuis sa formation, aucun haut n'a atteint le haut du trou. Entamé par une mèche : il compte EN ENTIER.
# « Gros » : trou ≥ 1 ATR (14) de SA propre unité (5 min ou 15 min) ; « très gros » : ≥ 2 ATR. Formé dans les 48 h avant l'entrée.
FVG_LOOK_H = 48
FVG_SIZES = (1.0, 2.0)


def _fvg_bear(hi, lo, A):
    """Indices i des FVG baissiers (bougie i close), bas et haut du trou, taille en ATR de l'unité."""
    i = np.flatnonzero(lo[:-2] > hi[2:]) + 2
    bot, top = hi[i], lo[i - 2]
    return i, bot, top, (top - bot) / A[i]


def _in_fvg(hi, i, bot, top, size, j, look, T, m):
    """T (prix objectif) dans un FVG baissier non comblé, formé dans les `look` bougies jusqu'à j (inclus), taille ≥ m ATR ?
    Renvoie le bas du plus bas de ces FVG (le premier mur que le prix rencontre), NaN si aucun."""
    sel = (i <= j) & (i > j - look) & (size >= m) & (top > T) & (bot <= T)
    b = np.nan
    for q in np.flatnonzero(sel):
        mh = hi[i[q] + 1:j + 1].max() if j > i[q] else -np.inf          # plus haut atteint depuis le trou, jusqu'à l'entrée
        if mh < top[q]: b = bot[q] if not np.isfinite(b) else min(b, bot[q])   # pas comblé (même méché) : compte en entier
    return b


FVG_BELOW = 0.998       # vente limite « juste sous le bas du FVG » : 0,2 % en dessous
FVG_MIN_GAIN = 0.5      # bas du FVG à moins de +0,5 % de l'entrée : pas la place de gagner → pas de trade


def _fvg_target(df, X, k, p, H=None):
    """Pour chaque entrée k (clôture de la bougie M5 k) : l'objectif +X % tombe-t-il dans un gros FVG baissier non comblé
    en 5 min, en 15 min ? Uniquement avec les bougies terminées à l'entrée. fvgb : bas du FVG (gros, 5 ou 15 min).
    Avec H : R_fb = résultat si la vente limite est mise juste sous ce bas (même stop, 24 h), 0 si pas la place."""
    hi, lo, cl = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    A5 = df.ATR.to_numpy()
    # bougies 15 min (heure d'ouverture), avec seulement les bougies 5 min présentes
    g = df[["open", "high", "low", "close"]].resample("15min", label="left", closed="left")
    d15 = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last()}).dropna()
    h15, l15 = d15.high.to_numpy(), d15.low.to_numpy()
    A15 = setups.atr(d15).to_numpy()
    F5, F15 = _fvg_bear(hi, lo, A5), _fvg_bear(h15, l15, A15)
    # dernière bougie 15 min TERMINÉE à la clôture de la bougie 5 min k : ouverture + 15 min ≤ ouverture(k) + 5 min
    t_close = df.index + pd.Timedelta(minutes=p["bar"])
    last15 = np.searchsorted(d15.index + pd.Timedelta(minutes=15), t_close, side="right") - 1
    L5, L15 = FVG_LOOK_H * p["H1"], FVG_LOOK_H * 4
    out = {f"fvg{u}_{m:g}": np.full(len(k), np.nan) for u in (5, 15) for m in FVG_SIZES}
    out.update(fvgb=np.full(len(k), np.nan), R_fb=np.full(len(k), np.nan))
    for n_, j in enumerate(k):
        T = cl[j] * (1 + X[j] / 100); j15 = last15[j]
        for m in FVG_SIZES:
            b5 = _in_fvg(hi, *F5, j, L5, T, m)
            b15 = _in_fvg(h15, *F15, j15, L15, T, m) if j15 >= 2 else np.nan
            out[f"fvg5_{m:g}"][n_] = np.isfinite(b5)
            out[f"fvg15_{m:g}"][n_] = np.isfinite(b15) if j15 >= 2 else np.nan
            if m == FVG_SIZES[0]: out["fvgb"][n_] = np.nanmin([b5, b15]) if np.isfinite([b5, b15]).any() else np.nan
        b = out["fvgb"][n_]
        if H is None or not np.isfinite(b) or j + H >= len(cl): continue
        e = cl[j]; frac = X[j] / 200; stop = e * (1 - frac); tgt = b * FVG_BELOW
        if tgt < e * (1 + FVG_MIN_GAIN / 100): out["R_fb"][n_] = 0.0; continue
        r = (cl[j + H] / e - 1) / frac
        for q in range(j + 1, j + H + 1):
            if lo[q] <= stop: r = -1.0; break                                  # stop d'abord (même bougie : prudent)
            if hi[q] >= tgt: r = (tgt / e - 1) / frac; break
        out["R_fb"][n_] = r - FEE / frac
    return out


def _buy_share(df, k):
    """Part des achats au marché (taker buy, Binance) dans le volume de la bougie du signal, en %. NaN sans données."""
    if "buy_usd" not in df: return np.full(len(k), np.nan)
    b, v = df.buy_usd.to_numpy(dtype=float)[k], df.vol_usd.to_numpy(dtype=float)[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, b / v * 100, np.nan)


CONF_WAIT = 24          # entrée « confirmée » : 1re clôture au-dessus de l'EMA20 dans les 2 h qui suivent le signal


def _extras(df, X, k, H, bc, p):
    """Pour chaque entrée k : indices « annonce / sell the news », position vs EMA, et résultats d'autres sorties/entrées
    (ta méthode EMA). Tout est calculé avec les bougies jusqu'à k (entrée) ; les sorties regardent après k, comme le test."""
    hi, lo, cl = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    e20, e50 = df.EMA20.to_numpy(), df.EMA50.to_numpy()
    d20, d50, dlow = double_line(df)
    D1, H1 = p["D1"], p["H1"]
    out = {c: np.full(len(k), np.nan) for c in ("f24", "spike", "dd24", "up", "R_ema", "R_mix", "R_conf", "btc_b4", "btc_a4")}
    for i, j in enumerate(k):
        if j < D1 + 1: continue
        stop_pct = X[j] / 200; e = cl[j]; stop = e * (1 - stop_pct); tgt = e * (1 + X[j] / 100)
        c24 = cl[j] / cl[j - D1] - 1
        out["f24"][i] = (c24 - (bc[j] / bc[j - D1] - 1)) * 100
        h1 = cl[j - D1 + H1:j + 1] / cl[j - D1:j + 1 - H1] - 1                    # variations sur 1 h des 24 dernières heures
        out["spike"][i] = h1.max() / c24 if c24 > 0 else -1.0                   # part de la hausse 24 h faite en une seule heure (-1 : en baisse sur 24 h)
        out["dd24"][i] = (hi[j - D1:j + 1].max() / e - 1) * 100                  # chute depuis le plus haut 24 h
        out["up"][i] = float(e20[j] > e50[j])
        # BTC sur les 4 h avant l'entrée, et les 4 h après (description du marché seulement, ne sert à aucune décision)
        out["btc_b4"][i] = (bc[j] / bc[j - 4 * H1] - 1) * 100
        out["btc_a4"][i] = (bc[min(len(bc) - 1, j + 4 * H1)] / bc[j] - 1) * 100
        # ta sortie EMA (EMA20 < EMA50 et clôture sous les deux), stop de sécurité identique, 24 h max
        r = double_exit(lo, cl, d20, d50, dlow, j, e, stop, H)
        if r: out["R_ema"][i] = r[0]
        # objectif conservé, mais sortie EMA si elle arrive avant
        end = min(len(cl) - 1, j + H); rr = None
        for q in range(j + 1, end + 1):
            if lo[q] <= stop: rr = -1 - FEE / stop_pct; break
            if hi[q] >= tgt: rr = 2 - FEE / stop_pct; break
            if d20[q] < d50[q] and cl[q] < dlow[q]: rr = (cl[q] / e - 1) / stop_pct - FEE / stop_pct; break
        out["R_mix"][i] = rr if rr is not None else (cl[end] / e - 1) / stop_pct - FEE / stop_pct
        # entrée confirmée : 1re clôture au-dessus de l'EMA20 (la bougie du signal comprise, puis ≤ 2 h), même objectif / stop depuis ce prix
        w = np.flatnonzero(cl[j:j + 1 + CONF_WAIT] > e20[j:j + 1 + CONF_WAIT])
        if len(w):
            jc = j + w[0]
            kk, Rc, _ = outcome_at(df, X, [jc], H)
            if len(kk): out["R_conf"][i] = Rc[0]
    return out


def longtest(days=365, top_n=50, progress=None, only=None, batch=8, light=False):
    """Rejoue les règles retenues sur `days` jours de M5, crypto par crypto (mémoire faible).
    Aucune règle n'est re-choisie : la période d'avant le 10/11 n'a jamais servi à les choisir.
    light : sans les détails (autres sorties, FVG…) ni le hasard : seulement les trades, pour le test agitation (plus rapide)."""
    import data
    from rsidiv import nervosite
    say = progress or (lambda *a: None)
    p = params(RULES_TF, RULES_STOP); H, D1 = p["H"], p["D1"]
    rules = [("retenue", r) for r in RULES]
    U, src = data.universe_for(top_n, only)
    syms = [s for s in U.crypto.tolist() if s != "BTC"]
    warm = 7 * D1 + 300; n = days * D1 + warm + H
    say(0.01, "BTC M5 sur toute la période…")
    btc, _ = data.candles("BTC", RULES_TF, n, src)
    if btc is None: return None
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    E, B, cover, done = [], [], {"spot": 0, "n": 0}, 0
    for b0 in range(0, len(syms), batch):
        part = syms[b0:b0 + batch]
        D = data.many_candles(part, RULES_TF, n, src, workers=batch)
        for s in part:
            done += 1
            say(0.02 + 0.96 * done / len(syms), f"{s} ({done}/{len(syms)}) : bougies M5, règles…")
            if s not in D: continue
            df = D[s][0]
            if len(df) < warm + 500: continue
            df = setups.enrich(df)
            h1 = (df.close / df.close.shift(p["H1"]) - 1).abs() * 100
            X = np.maximum(p["xmin"], 3 * h1.shift(1).rolling(7 * D1, min_periods=3 * D1).median()).to_numpy()
            C, have = features(df, btc, p)
            ok = (np.arange(len(df)) >= warm) & (df.index >= start)
            cover["n"] += 1; cover["spot"] += have["spot"][ok].mean() > 0.5
            bc = btc.close.reindex(df.index).ffill().to_numpy()
            NV, V24 = nervosite(df, p["H1"])                   # connues à la clôture de chaque bougie (l'achat se fait à cette clôture)
            for ri, (_v, r) in enumerate(rules):
                av = ok.copy()
                for c in r:
                    if GROUP.get(c) in DATA: av &= have[DATA[GROUP[c]]]
                e = _entries(_rule_mask(C, r) & av, np.zeros(len(df), int), p["GAP"])
                k, R, W, OUT = outcome_at(df, X, e, H, with_exit=True)
                more = ({**_extras(df, X, k, H, bc, p), **_exit_grid(df, X, k, H, p), **_fvg_target(df, X, k, p, H), "buy": _buy_share(df, k)}
                        if _v == "retenue" and not light else {})       # détail : règles retenues seulement
                E.append(pd.DataFrame({"règle": ri, "t": df.index[k], "coin": s, "R": R, "W": W, "X": X[k],
                                       "t_out": df.index[np.minimum(k + OUT, len(df) - 1)], "nerv": NV[k], "vol24": V24[k], **more}))
            if light: continue
            k, R, _ = outcome_at(df, X, np.flatnonzero(ok)[::BASE_STEP], H)
            B.append(pd.DataFrame({"t": df.index[k], "R": R, "spot": have["spot"][k], "coin": s}))
        del D
    say(1.0, "Terminé")
    E = pd.concat(E, ignore_index=True).dropna(subset=["R"]) if E else pd.DataFrame(columns=["règle", "t", "coin", "R", "W"])
    B = pd.concat(B, ignore_index=True).dropna(subset=["R"]) if B else pd.DataFrame(columns=["t", "R", "spot", "coin"])
    memes, msrc = data.meme_coins()
    E["meme"] = E.coin.isin(memes); B["meme"] = B.coin.isin(memes)
    return dict(E=E, B=B, rules=rules, days=days, cover=cover, start=start, n_coins=cover["n"],
                memes=sorted(set(E.coin[E.meme]) | set(B.coin[B.meme])), meme_src=msrc)


def _period(t):
    return np.where(t < CHOICE[0], "avant", np.where(t < CHOICE[1], "choix", "après"))


def longtest_table(L):
    """Par règle : résultat AVANT la période de choix (jamais vu), pendant, et par trimestre."""
    E, B = L["E"], L["B"]
    if not len(E): return pd.DataFrame()
    E = E.assign(per=_period(E.t), ep=E.t.dt.floor(EP), q=E.t.dt.tz_convert("Europe/Paris").dt.to_period("Q").astype(str))
    B = B.assign(per=_period(B.t), q=B.t.dt.tz_convert("Europe/Paris").dt.to_period("Q").astype(str))
    out = []
    for ri, (v, r) in enumerate(L["rules"]):
        x = E[E["règle"] == ri]
        need = {DATA[GROUP[c]] for c in r if GROUP.get(c) in DATA}
        b = B
        for d in need: b = b[b[d]]
        row = {"série": v, "règle": " + ".join(r)}
        a = x[x.per == "avant"]
        ep = a.groupby("ep").R.mean().to_numpy()
        nn, m, base, se, verdict = _stats(ep, b[b.per == "avant"].R.to_numpy())
        row.update({"verdict": verdict, "épisodes avant": nn, "trades avant": len(a), "€ avant": m * 10, "marge ±€": 2 * se * 10,
                    "hasard avant €": base * 10, "objectif avant %": (a.W == 1).mean() * 100 if len(a) else np.nan})
        for per in ("choix", "après"):
            y = x[x.per == per]; row[f"€ {per}"] = y.groupby("ep").R.mean().mean() * 10 if len(y) else np.nan; row[f"n {per}"] = len(y)
        qs = []
        for q, y in x.groupby("q"):
            bq = b[b.q == q].R.mean() * 10
            qs.append(f"{q} {y.groupby('ep').R.mean().mean() * 10:+.1f} (hasard {bq:+.1f}, n {len(y)})")
        row["trimestres"] = " · ".join(qs)
        # avec / sans meme coins (période « avant », jamais vue) : chacun contre son propre hasard
        for lab, sel in (("sans memes", False), ("memes", True)):
            y = a[a.meme == sel]
            nn2, m2, b2, se2, v2 = _stats(y.groupby("ep").R.mean().to_numpy(), b[(b.per == "avant") & (b.meme == sel)].R.to_numpy())
            row.update({f"€ {lab}": m2 * 10, f"marge {lab}": 2 * se2 * 10, f"hasard {lab}": b2 * 10, f"n {lab}": nn2,
                        f"trades {lab}": len(y), f"verdict {lab}": v2})
        out.append(row)
    return pd.DataFrame(out)


def longtest_text(L, T):
    if L is None: return "Échec : pas de données BTC."
    if not len(T): return "Aucune entrée sur la période."
    f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m/%y")
    c = L["cover"]
    L_ = [f"Test long des règles · M5 · stop large · {L['days']} j ({f(L['start'])} → aujourd'hui) · {L['n_coins']} cryptos",
          f"Les règles ont été CHOISIES entre le {f(CHOICE[0])} et le {f(CHOICE[1])}. Tout ce qui est AVANT n'a jamais servi : "
          "c'est le vrai test. € pour 10 € risqués, frais compris, n = épisodes de 4 h.",
          f"Données : achats spot sur ≥ la moitié de la période pour {c['spot']}/{c['n']} cryptos. "
          "Attention : les cryptos testées sont celles du top ACTUEL (celles qui ont disparu ne sont pas dedans).",
          f"Meme coins ({L.get('meme_src', '?')}) dans le test : {', '.join(L.get('memes', [])) or 'aucun'}.", ""]
    for _, r in T.iterrows():
        if "épisodes avant" not in r or pd.isna(r.get("épisodes avant")):
            L_.append(f"[{r['série']}] {r['règle']} : {r['verdict']}"); continue
        if not r["trades avant"] and not r["n choix"] and not r["n après"]:
            L_.append(f"⚪ [{r['série']}] {r['règle']} : aucune entrée sur la période"); continue
        L_.append(f"{r['verdict']} · [{r['série']}] {r['règle']}")
        L_.append(f"   AVANT (jamais vu) : {r['€ avant']:+.2f} € ± {r['marge ±€']:.2f} (n {r['épisodes avant']:.0f} épisodes / "
                  f"{r['trades avant']:.0f} trades, objectif {r['objectif avant %']:.0f} %) · hasard {r['hasard avant €']:+.2f} €")
        eu = lambda v: f"{v:+.2f} €" if pd.notna(v) else "–"
        L_.append(f"   choix {eu(r['€ choix'])} (n {r['n choix']:.0f} trades) · après le 10/12 {eu(r['€ après'])} (n {r['n après']:.0f} trades)")
        L_.append(f"   par trimestre : {r['trimestres']}")
        for lab, nom in (("sans memes", "SANS meme coins"), ("memes", "meme coins seuls")):
            if r.get(f"trades {lab}"):
                L_.append(f"   {nom} : {r[f'€ {lab}']:+.2f} € ± {r[f'marge {lab}']:.2f} (n {r[f'n {lab}']:.0f} épisodes / "
                          f"{r[f'trades {lab}']:.0f} trades) · hasard {r[f'hasard {lab}']:+.2f} € · {r[f'verdict {lab}']}")
    return "\n".join(L_)


def _exits_text(x, st):
    """5) objectif / stop : choisis sur les 60 % les plus anciens des trades, vérifiés sur les 40 % récents."""
    x = x.dropna(subset=[_gname(1.0, 0.5)])
    if len(x) < 40: return ["  5) Objectif / stop : trop peu de trades."]
    xm = float(np.nanmedian(x.X)); f1 = lambda v: f"{v:.1f}".replace(".0", "").replace(".", ",")
    def tl(t):
        if t is None: return "pas d'objectif (vente à 24 h)"
        if isinstance(t, str):
            return (f"{TGT_NAMES[t]} (≈ +{f1(np.nanmedian(x[f'dt_{t}']))} %, existe {x[f'ft_{t}'].mean() * 100:.0f} %)")
        return f"objectif +{f1(t * xm)} %"
    def sl(sm):
        if isinstance(sm, str):
            return f"stop {STP_NAMES[sm]} (≈ −{f1(np.nanmedian(x[f'ds_{sm}']))} %" + (
                "" if sm == "creux24h" else f", existe {x[f'fs_{sm}'].mean() * 100:.0f} %") + ")"
        return f"stop −{f1(sm * xm)} %"
    cut = x.t.quantile(TRAIN); a, b = x[x.t < cut], x[x.t >= cut]
    f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m/%y")
    res = []
    for t in TGT_KEYS:
        for sm in STP_KEYS:
            c = _gname(t, sm); ep = a.groupby("ep")[c].mean()
            if len(ep) >= 20: res.append((ep.mean(), t, sm, c))
    res.sort(key=lambda r: -r[0])
    cur = _gname(1.0, 0.5)
    L = [f"  5) Meilleurs objectif et stop ? (valeurs typiques de ces trades ; choisis sur {f(x.t.min())} → {f(cut)}, "
         f"vérifiés sur {f(cut)} → {f(x.t.max())}, jamais vus pendant le choix ; {len(res)} couples testés)"]
    L.append(f"     ACTUEL · {tl(1.0)} · {sl(0.5)} : choix {a.groupby('ep')[cur].mean().mean() * 10:+.2f} € → vérif {st(b, cur)}")
    for m, t, sm, c in res[:6]:
        if c == cur: continue
        L.append(f"     {tl(t)} · {sl(sm)} : choix {m * 10:+.2f} € → vérif {st(b, c)}")
    L.append(f"     le moins bon au choix : {tl(res[-1][1])} · {sl(res[-1][2])} : choix {res[-1][0] * 10:+.2f} €")
    L.append("     TES ZONES, une à la fois (l'autre réglage reste l'actuel), sur la période de vérification :")
    for z in TGT_NAMES: L.append(f"        {tl(z)} · stop −{f1(.5 * xm)} % : {st(b, _gname(z, 0.5))}")
    for z in STP_NAMES: L.append(f"        objectif +{f1(xm)} % · {sl(z)} : {st(b, _gname(1.0, z))}")
    mf, ma = x.mfe, x.mae
    L.append("     montée max dans les 24 h après l'entrée (part des trades) : "
             + " · ".join(f"≥ +{v} % : {(mf >= v).mean() * 100:.0f} %" for v in (2, 3, 4, 6, 10)))
    L.append(f"     monté à +3 % mais jamais à +4 % : {((mf >= 3) & (mf < 4)).mean() * 100:.0f} % des trades")
    L.append("     baisse max dans les 24 h : " + " · ".join(f"≤ −{v} % : {(ma <= -v).mean() * 100:.0f} %" for v in (1, 2, 3, 5)))
    return L


def _hours_text(x, p_min, st):
    """8) Heure d'entrée (Paris, clôture de la bougie du signal), heure par heure : nombre de signaux et résultat."""
    if not len(x): return []
    h = (x.t + pd.Timedelta(minutes=p_min)).dt.tz_convert("Europe/Paris").dt.hour.to_numpy()
    cnt = np.bincount(h, minlength=24); avg = len(x) / 24
    out = [f"  8) Signaux heure par heure (heure de Paris, entrée) · moyenne {avg:.0f} signaux par heure :"]
    for hh in range(24):
        m = h == hh
        out.append(f"     {hh:02d} h : {cnt[hh]} signaux ({cnt[hh] / len(x) * 100:.0f} %, {cnt[hh] / avg:.1f} × la moyenne) · {st(x[m])}")
    top = np.argsort(-cnt, kind="stable")[:3]
    out.append("     le plus de signaux : " + " · ".join(f"{t:02d} h ({cnt[t]})" for t in top))
    return out


CLUSTERS = [("1 crypto seule", 1, 1), ("2 cryptos", 2, 2), ("3 à 4 cryptos", 3, 4), ("5 cryptos ou plus", 5, 10 ** 9)]


def _clusters_text(E, p_min, st):
    """9) Plusieurs cryptos qui donnent le signal dans la même heure (les 2 règles, une crypto comptée une fois) :
    est-ce un mouvement de tout le marché (BTC) ? et ces trades gagnent-ils plus ?"""
    if not len(E) or "btc_b4" not in E: return []
    y = E.assign(hr=(E.t + pd.Timedelta(minutes=p_min)).dt.floor("1h")).sort_values("t").drop_duplicates(["hr", "coin"])
    n = y.groupby("hr").coin.transform("size")
    y = y.assign(n=n)
    H = y.groupby("hr").agg(n=("coin", "size"), b4=("btc_b4", "mean"), a4=("btc_a4", "mean"), R=("R", "mean"),
                            coins=("coin", lambda s: " ".join(s)))
    f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m/%y %H h")
    out = [f"■ 9) Plusieurs signaux dans la même heure (les 2 règles, chaque crypto comptée une fois) · {len(H)} heures avec au moins un signal",
           "   heures avec … : nombre d'heures · BTC 4 h avant / 4 h après (moyenne) · résultat des trades"]
    for lab, a, b in CLUSTERS:
        mh = (H.n >= a) & (H.n <= b); my = (y.n >= a) & (y.n <= b)
        if not mh.any(): continue
        out.append(f"     {lab} : {int(mh.sum())} heures · BTC {H.b4[mh].mean():+.2f} % avant / {H.a4[mh].mean():+.2f} % après · {st(y[my])}")
    out.append("   Les 10 heures avec le plus de signaux :")
    for t, r in H.sort_values(["n", "b4"], ascending=[False, False]).head(10).iterrows():
        out.append(f"     {f(t)} : {r.n} cryptos ({r.coins}) · BTC {r.b4:+.1f} % les 4 h avant, {r.a4:+.1f} % les 4 h après · "
                   f"résultat moyen {r.R * 10:+.2f} €")
    return out


def longtest_extra(L):
    """Deux vérifications sur la période jamais vue (avant le choix), sans meme coins (comme 🔎 Candidats) :
    1. « effet d'annonce / sell the news » : force très forte, hausse faite d'un seul pic, prix déjà loin sous le plus haut 24 h ;
    2. ta méthode EMA : position vs EMA à l'entrée, entrée confirmée (clôture au-dessus de l'EMA20), sortie EMA ; … 8. signaux heure par heure ; 9. signaux simultanés."""
    if not L: return "Pas de détail (pas de données BTC)."
    E, B = L["E"], L["B"]
    if not len(E) or "f24" not in E: return "Pas de détail (relance le test long)."
    if "t_out" in E:                                        # trade précédent sur la même crypto (même règle), sur TOUT l'historique
        E = E.sort_values(["règle", "coin", "t"])
        g = E.groupby(["règle", "coin"])
        pt, pw = g.t_out.shift(), g.W.shift()
        recent = (E.t - pt) <= pd.Timedelta(hours=24)
        E = E.assign(prev=np.select([pt > E.t, (pw == -1) & recent, (pw == 1) & recent], ["ouvert", "stop", "objectif"], "première"))
    E = E[(_period(E.t) == "avant") & ~E.meme].assign(ep=lambda d: d.t.dt.floor(EP))
    base = B[(_period(B.t) == "avant") & ~B.meme].R.to_numpy()
    hz = base.mean() * 10 if len(base) else np.nan

    def st(x, col="R"):
        y = x.dropna(subset=[col])
        if not len(y): return "aucun cas"
        n, m, b, se, v = _stats(y.groupby("ep")[col].mean().to_numpy(), base)
        tail = f"objectif {(y.W == 1).mean() * 100:.0f} %" if col == "R" else f"trades gagnants {(y[col] > 0).mean() * 100:.0f} %"
        return f"{m * 10:+.2f} € ± " + (f"{2 * se * 10:.2f}" if np.isfinite(se) else "? (1 seul cas)") + f" (n {n} épisodes / {len(y)} trades, {tail})"

    import macro
    import data
    p_min = data.TF_MIN[RULES_TF]
    f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m/%y")
    out = [f"DÉTAIL · période jamais vue ({f(L['start'])} → {f(CHOICE[0])}) · sans meme coins · hasard {hz:+.2f} € pour 10 € risqués",
           "Attention : on découpe en beaucoup de groupes ; un écart ne compte que s'il dépasse nettement les marges (±).", ""]
    for ri, (v, r) in enumerate(L["rules"]):
        x = E[E["règle"] == ri]
        if v != "retenue" or not len(x): continue
        out.append(f"■ {' + '.join(r)} · tous : {st(x)}")
        out.append("  1) Effet d'annonce / sell the news ?")
        for lab, m in (("force vs BTC 24 h +5 à +10 pts", x.f24 < 10), ("force +10 à +20 pts", (x.f24 >= 10) & (x.f24 < 20)),
                       ("force ≥ +20 pts (grosse nouvelle probable)", x.f24 >= 20)):
            out.append(f"     {lab} : {st(x[m])}")
        for lab, m in (("montée régulière", (x.spike >= 0) & (x.spike < 0.5)), ("hausse faite d'UN pic d'1 h (≥ la moitié)", x.spike >= 0.5),
                       ("en baisse sur 24 h (mais moins que BTC)", x.spike < 0)):
            out.append(f"     {lab} : {st(x[m])}")
        for lab, m in (("prix < 5 % sous le plus haut 24 h", x.dd24 < 5), ("5 à 10 % sous", (x.dd24 >= 5) & (x.dd24 < 10)),
                       ("≥ 10 % sous (sell the news en cours)", x.dd24 >= 10)):
            out.append(f"     {lab} : {st(x[m])}")
        out.append("  2) Ta méthode EMA (M5)")
        for lab, m in (("à l'entrée EMA20 > EMA50 (creux dans une tendance)", x.up == 1), ("EMA20 < EMA50", x.up == 0)):
            out.append(f"     {lab} : {st(x[m])}")
        out.append(f"     sortie actuelle (objectif +X % / stop −X/2) : {st(x)}")
        out.append(f"     ta sortie EMA (EMA20 < EMA50 et clôture sous les deux), même stop : {st(x, 'R_ema')}")
        out.append(f"     objectif + sortie EMA si elle vient avant : {st(x, 'R_mix')}")
        # comparaison honnête PAR SIGNAL : on ne sait pas à l'avance lesquels seront confirmés ; sans confirmation = pas de trade (0 €)
        xc = x.assign(R_c0=x.R_conf.fillna(0.0))
        out.append(f"     entrée confirmée (clôture au-dessus de l'EMA20 au signal ou dans les 2 h ; sinon pas de trade) : "
                   f"{int(x.R_conf.notna().sum())}/{len(x)} signaux confirmés")
        out.append(f"        par signal, entrée confirmée (0 € si pas de confirmation) : {st(xc, 'R_c0')}")
        out.append(f"        par signal, entrée au signal (actuelle) : {st(x)}")
        # 3) annonces US (CPI, emploi, FOMC, PIB) : entrée à la clôture de la bougie M5
        nr = macro.near(x.t + pd.Timedelta(minutes=p_min))
        out.append("  3) Annonces US (CPI, emploi, FOMC, PIB)")
        for lab, m in (("entrée dans les 4 h AVANT une annonce", nr == "avant"), ("entrée dans les 4 h APRÈS une annonce", nr == "après"),
                       ("loin des annonces", nr == "")):
            out.append(f"     {lab} : {st(x[m])}")
        if "prev" in x:
            out.append("  4) Re-entrer sur une crypto qui vient de donner un trade ?")
            for lab, k in (("1er signal (aucun trade terminé sur elle dans les 24 h)", "première"),
                           ("re-entrée après un STOP de moins de 24 h", "stop"), ("re-entrée après un OBJECTIF de moins de 24 h", "objectif"),
                           ("nouveau signal alors que le trade précédent est encore ouvert", "ouvert")):
                out.append(f"     {lab} : {st(x[x.prev == k])}")
        if _gname(1.0, 0.5) in x: out += _exits_text(x, st)
        if "fvg5_1" in x:
            y = x.dropna(subset=["fvg5_1", "fvg15_1"])
            a5, a15 = y.fvg5_1 == 1, y.fvg15_1 == 1
            out.append(f"  6) L'objectif +X % tombe-t-il dans un gros FVG non comblé (trou laissé par une baisse, au-dessus du prix, "
                       f"formé dans les {FVG_LOOK_H} h avant l'entrée, compté en entier même s'il est méché ; gros = ≥ 1 ATR de son unité, très gros = ≥ 2 ATR) ?")
            for lab, m in (("dans un gros FVG 5 min ET 15 min", a5 & a15), ("5 min seulement", a5 & ~a15),
                           ("15 min seulement", ~a5 & a15), ("dans aucun gros FVG", ~a5 & ~a15),
                           ("très gros FVG 5 min ET 15 min", (y.fvg5_2 == 1) & (y.fvg15_2 == 1))):
                out.append(f"     {lab} ({m.mean() * 100:.0f} % des trades) : {st(y[m])}")
            if "R_fb" in y:
                f_ = a5 | a15
                z = y.assign(R_skip=np.where(f_, 0.0, y.R), R_fbx=np.where(f_, y.R_fb, y.R))
                nz = int((f_ & (y.R_fb == 0)).sum())
                out.append(f"     QUE FAIRE quand l'objectif tombe dans un gros FVG 5 ou 15 min ({f_.mean() * 100:.0f} % des trades) ?")
                out.append(f"        sur CES trades · garder +X % : {st(z[f_])}")
                out.append(f"        sur CES trades · vente limite juste sous le bas du FVG (−0,2 %) : {st(z[f_], 'R_fbx')}"
                           + (f" (dont {nz} sans la place de gagner : pas de trade, 0 €)" if nz else ""))
                out.append(f"        sur TOUS les trades de la règle · actuel : {st(z)}")
                out.append(f"        sur TOUS · passer son tour quand l'objectif est dans un FVG (0 €) : {st(z, 'R_skip')}")
                out.append(f"        sur TOUS · vente sous le bas du FVG quand il y en a un : {st(z, 'R_fbx')}")
        if "buy" in x and x.buy.notna().any():
            bs = x.buy
            out.append(f"  7) Dans le volume de la bougie du signal, qui domine ? (achats au marché / volume total, Binance ; "
                       f"médiane {np.nanmedian(bs):.0f} % d'achats)")
            for lab, m in (("acheteurs dominent (≥ 55 % d'achats)", bs >= 55), ("équilibré (45 à 55 %)", (bs >= 45) & (bs < 55)),
                           ("vendeurs dominent (< 45 % d'achats)", bs < 45), ("sans données acheteurs / vendeurs", bs.isna())):
                if m.any(): out.append(f"     {lab} ({m.mean() * 100:.0f} % des trades) : {st(x[m])}")
        out += _hours_text(x, p_min, st)
        out.append("")
    out += _clusters_text(E[E["règle"] < len(RULES)], p_min, st)
    return "\n".join(out)


# ---------------- suivi réel : les 2 règles rejouées depuis leur mise en place ----------------
def suivi(since=FROZEN, top_n=LIVE_TOP, progress=None, no_memes=True):
    """Rejoue les 2 règles du scanner depuis `since` (le 10/12, règles figées), comme le test long : entrée à la clôture de la
    bougie M5 où la règle s'allume (au plus une entrée toutes les 4 h par crypto et par règle ; les 2 règles à la même bougie
    = un seul trade), objectif +X %, stop −X/2 %, 24 h max, frais compris. Renvoie un DataFrame (une ligne par trade)."""
    import data
    say = progress or (lambda *a: None)
    p = params(RULES_TF, RULES_STOP); H, D1 = p["H"], p["D1"]
    U, src = data.universe_for(top_n)
    memes = data.meme_coins()[0] if no_memes else set()
    syms = [s for s in U.crypto.tolist() if s != "BTC" and s not in memes]
    now = pd.Timestamp.now(tz="UTC")
    n = int((now - since) / pd.Timedelta(minutes=p["bar"])) + 8 * D1 + 400      # + 7 jours pour l'objectif X et la force 24 h
    say(0.02, "BTC M5…")
    btc, _ = data.candles("BTC", RULES_TF, n, src)
    if btc is None: raise RuntimeError("BTC M5 indisponible : réessaie dans une minute.")
    D = data.many_candles(syms, RULES_TF, n, src, progress=lambda i, k: say(0.05 + 0.9 * i / k, f"Bougies M5 {i}/{k}"))
    rows = []
    for s in syms:
        if s not in D: continue
        df = D[s][0]
        if len(df) < 4 * D1: continue
        df = setups.enrich(df)
        h1 = (df.close / df.close.shift(p["H1"]) - 1).abs() * 100
        X = np.maximum(p["xmin"], 3 * h1.shift(1).rolling(7 * D1, min_periods=3 * D1).median()).to_numpy()
        C, _ = features(df, btc, p)
        hi, lo, cl = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        ok = np.asarray(df.index + pd.Timedelta(minutes=p["bar"]) >= since)      # bougies clôturées depuis la mise en place
        seen = set()
        for ri, r in enumerate(RULES):
            for k in _entries(_rule_mask(C, r) & ok, np.zeros(len(df), int), p["GAP"]):
                if not np.isfinite(X[k]) or k in seen: continue
                seen.add(k)
                e, x = cl[k], X[k]; tg, st = e * (1 + x / 100), e * (1 - x / 200)
                end = min(k + H, len(cl) - 1); res, out, R = "en cours", np.nan, np.nan
                for q in range(k + 1, end + 1):
                    if lo[q] <= st: res, out, R = "❌ stop", q, -1.0; break          # même bougie : stop d'abord (prudent)
                    if hi[q] >= tg: res, out, R = "✅ objectif", q, 2.0; break
                else:
                    if k + H <= len(cl) - 1: res, out, R = "⏱️ 24 h", k + H, (cl[k + H] / e - 1) / (x / 200)
                if np.isfinite(R): R -= FEE / (x / 200)
                fv = _fvg_target(df, X, [k], p)
                f5, f15 = fv["fvg5_1"][0] == 1, fv["fvg15_1"][0] == 1
                rows.append({"allumée": df.index[k] + pd.Timedelta(minutes=p["bar"]), "crypto": s, "règle": ri + 1,
                             "entrée": e, "objectif %": x, "résultat": res,
                             "sortie": df.index[int(out)] + pd.Timedelta(minutes=p["bar"]) if np.isfinite(out) else pd.NaT,
                             "€": R * 10, "FVG": "5 + 15 min" if f5 and f15 else "5 min" if f5 else "15 min" if f15 else ""})
    say(1.0, "Terminé")
    T = pd.DataFrame(rows)
    if len(T):
        # une seule position à la fois par crypto (comme en vrai) : un signal pendant qu'un trade est ouvert sur la même crypto
        # (l'autre règle, ou la même 4 h après) est un doublon, ignoré dans les totaux
        T = _une_position(T)
    T.attrs = dict(since=since, n=len(syms), top=top_n, src=src, memes=len(memes & set(U.crypto)))
    return T


def _une_position(T):
    """Marque « doublon » un signal arrivé pendant qu'un trade gardé est encore ouvert sur la même crypto (sortie NaT = ouvert).
    Entrée à la clôture de la bougie où l'autre trade est sorti : permise (la sortie a eu lieu pendant cette bougie)."""
    T = T.sort_values(["crypto", "allumée"]).reset_index(drop=True)
    T["doublon"] = False; busy = {}
    for i, r in T.iterrows():
        if r.crypto in busy and (pd.isna(busy[r.crypto]) or r["allumée"] < busy[r.crypto]):
            T.at[i, "doublon"] = True; continue
        busy[r.crypto] = r["sortie"]
    return T.sort_values("allumée", ascending=False).reset_index(drop=True)


def suivi_text(T, fmt=lambda v: f"{v:.6g}"):
    a = T.attrs; tz = "Europe/Paris"
    head = (f"📒 SUIVI RÉEL des 2 règles du scanner depuis le {a['since'].tz_convert(tz):%d/%m %H:%M} (règles figées ce jour-là) · "
            f"top {a['top']} par volume d'aujourd'hui ({a['n']} cryptos sans BTC ni meme coins) · € = gagnés ou perdus pour 10 € risqués, frais compris "
            "(objectif = +20 €, stop = −10 €) · entrée au prix de clôture de la bougie du signal.")
    if not len(T): return head + "\nAucun signal depuis."
    D_ = T[T.doublon]; T_ = T[~T.doublon]

    def tot(X, lab):
        d = X[X["€"].notna()]
        if not len(d): return f"{lab} : aucun trade terminé"
        return (f"{lab} : {len(d)} trades terminés · total {d['€'].sum():+.1f} € · {d['€'].mean():+.2f} € par trade · "
                f"objectif {(d.résultat == '✅ objectif').mean() * 100:.0f} %, stop {(d.résultat == '❌ stop').mean() * 100:.0f} %")
    P = T_[T_["€"].notna()].groupby("crypto")["€"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    L = [head, tot(T_, "Tous les signaux (une position à la fois par crypto)"),
         tot(T_[T_.FVG == ""], "Sans ceux à objectif dans un FVG (ceux que le scanner disait de prendre)"),
         f"Doublons ignorés : {len(D_)} (signal pendant un trade déjà ouvert sur la même crypto)" if len(D_) else "Doublons : aucun",
         "Par crypto (trop peu de trades pour en tirer une règle) : " + " · ".join(f"{c} {v['sum']:+.0f} € ({v['count']:.0f})" for c, v in P.iterrows()),
         f"En cours : {(T_.résultat == 'en cours').sum()} · test sur un an : environ +1,1 € par trade (sur "
         f"{(pd.Timestamp.now(tz='UTC') - a['since']).days} jours, l'écart peut être grand)", ""]
    for r in T.itertuples():
        L.append(f"{r.allumée.tz_convert(tz):%d/%m %H:%M} · {r.crypto} · règle {r.règle} · entrée {fmt(r.entrée)} · objectif +{r._5:.1f} % · "
                 f"{r.résultat}" + (f" ({r.sortie.tz_convert(tz):%d/%m %H:%M})" if pd.notna(r.sortie) else "")
                 + (f" · {r._8:+.1f} €" if np.isfinite(r._8) else "") + (f" · ⚠️ FVG {r.FVG} : passé" if r.FVG else "")
                 + (" · doublon (déjà en position sur cette crypto) : ignoré" if r.doublon else ""))
    return "\n".join(L)


NERV_VERSION = 2


def nerv_text(L):
    """Test agitation (20/12) sur les règles du Scanner : trades d'un an (top 50, sans meme coins, comme le scan) coupés en 3
    groupes de même taille selon l'agitation AVANT l'entrée (24 h ÷ 7 jours). € pour 10 € risqués par épisode de 4 h, avec un
    glissement selon le volume. Règle fixée avant les résultats : plus agitées − moins agitées > sa marge, et même sens sur les
    deux moitiés de l'année."""
    from rsidiv import NERV_LAB, slip_of
    if L is None: return "Échec : pas de données BTC."
    E = L["E"]
    E = E[~E.meme & E.nerv.notna() & np.isfinite(E.R)].sort_values("t").drop_duplicates(["coin", "t"])   # 2 règles, même bougie : 1 trade
    f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m/%y")
    out = [f"🧪 TEST AGITATION · SCANNER · règles du Scanner (M5, stop large) · {L['days']} j ({f(L['start'])} → aujourd'hui) · "
           f"{L['n_coins']} cryptos (top {LIVE_TOP} par volume, sans BTC) · meme coins écartés comme dans le scan · {len(E)} trades",
           "Agitation = amplitude moyenne d'une heure (plus haut − plus bas) sur les 24 h AVANT l'entrée ÷ la même sur les 7 jours "
           "avant (×1,5 = 50 % plus agitée que d'habitude). Objectif du Scanner : presque toujours +4 % (stop −2 %). "
           "Glissement par ordre : 0,1 % si volume 24 h ≥ 50 M$, 0,2 % de 10 à 50 M$, 0,4 % sous 10 M$. "
           "€ = moyenne par épisode de 4 h (plusieurs cryptos au même moment = souvent le même mouvement de BTC). "
           "Règle fixée avant les résultats : plus agitées − moins agitées (avec glissement) plus grand que sa marge d'erreur, et positif "
           "sur les deux moitiés de l'année.", ""]
    if len(E) < 30: return "\n".join(out + [f"Trop peu de trades ({len(E)})."])
    E = E.assign(_g=pd.qcut(E.nerv.rank(method="first"), 3, labels=NERV_LAB), ep=E.t.dt.floor(EP),
                 Rs=E.R - 2 * slip_of(E.vol24) / (E.X / 200))
    mid = E.t.min() + (E.t.max() - E.t.min()) / 2

    def agg(Y, col="Rs"):
        e = Y.groupby("ep")[col].mean().to_numpy() * 10
        if not len(e): return dict(n=0, m=np.nan, marge=np.nan)
        return dict(n=len(e), m=e.mean(), marge=1.96 * e.std() / np.sqrt(len(e)) if len(e) > 1 else np.nan)
    G, H_ = {}, {}
    for g, Y in E.groupby("_g", observed=True):
        a, b = agg(Y, "R"), agg(Y); G[g] = b
        H_[g] = [agg(Y[Y.t < mid])["m"], agg(Y[Y.t >= mid])["m"]]
        out.append(f"• {g} (24 h ÷ 7 jours : ×{Y.nerv.min():.2f} à ×{Y.nerv.max():.2f}, objectif médian +{Y.X.median():.1f} %, "
                   f"volume 24 h médian {Y.vol24.median() / 1e6:.0f} M$) : {a['m']:+.2f} ± {a['marge']:.2f} € · avec glissement "
                   f"{b['m']:+.2f} ± {b['marge']:.2f} € · {len(Y)} trades ({b['n']} épisodes), {(Y.W == 1).mean() * 100:.0f} % objectif, "
                   f"{(Y.W == -1).mean() * 100:.0f} % stoppés · 1re moitié {H_[g][0]:+.2f} €, 2de moitié {H_[g][1]:+.2f} €")
    d = G["plus agitées"]["m"] - G["moins agitées"]["m"]
    mg = float(np.hypot(G["plus agitées"]["marge"], G["moins agitées"]["marge"]))
    dA, dB = (H_["plus agitées"][i] - H_["moins agitées"][i] for i in (0, 1))
    vd = ("✅ plus agitées MEILLEURES : au-delà de la marge et sur les deux moitiés" if d - mg > 0 and dA > 0 and dB > 0 else
          "❌ plus agitées MOINS bonnes, au-delà de la marge" if d + mg < 0 else
          "≈ pas de différence nette : critère pas rempli")
    out.append(f"➜ plus agitées − moins agitées (avec glissement) : {d:+.2f} ± {mg:.2f} € par trade (1re moitié {dA:+.2f}, 2de moitié {dB:+.2f}) · {vd}")
    return "\n".join(out)
