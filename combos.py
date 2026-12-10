"""Quelles COMBINAISONS de conditions annoncent une vraie hausse ?

Méthode (pensée pour ne pas se tromper soi-même) :
1. Pour chaque crypto du top et chaque bougie M15 des N derniers jours, on note des conditions simples, toutes connues
   à la clôture de la bougie (rien du futur) : force vs BTC, tendance, cassure, RSI, volume, achats spot, funding,
   foule long/short, open interest, compression, double signal.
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

import flows
import setups
from monsetup import FEE, detect_double

TF, BAR = "15m", 15
H = 48            # 12 h de suivi
GAP = 16          # 4 h minimum entre deux entrées d'une même crypto et d'une même combinaison
TRAIN = 0.6
H1, H4, D1 = 4, 16, 96

# (groupe, nom, description) : deux conditions d'un même groupe ne sont jamais combinées
CONDS = [
    ("force4", "plus fort que BTC 4 h", "variation sur 4 h ≥ celle de BTC + 2 points"),
    ("force24", "plus fort que BTC 24 h", "variation sur 24 h ≥ celle de BTC + 5 points"),
    ("btc", "BTC en hausse 4 h", "BTC a monté sur les 4 dernières heures"),
    ("btc", "BTC en baisse 4 h", "BTC a baissé de plus de 1 % sur 4 h"),
    ("ema200", "au-dessus de l'EMA200", "clôture M15 au-dessus de l'EMA200"),
    ("ema2050", "EMA20 > EMA50", "EMA20 au-dessus de l'EMA50 (M15)"),
    ("cassure", "cassure du plus haut 4 h", "clôture au-dessus du plus haut des 4 h précédentes"),
    ("cassure", "cassure du plus haut 24 h", "clôture au-dessus du plus haut des 24 h précédentes"),
    ("rsi", "RSI > 60", "RSI M15 au-dessus de 60"),
    ("rsi", "RSI < 35", "RSI M15 sous 35 (survendu)"),
    ("vol", "volume ×3", "volume de la bougie ≥ 3 × la normale"),
    ("vol", "volume 4 h ×2", "volume des 4 dernières heures ≥ 2 × la normale"),
    ("comp", "compression EMA", "EMA 20/50/100/200 resserrées (écart ≤ 2 ATR)"),
    ("setup", "double signal", "ton setup double signal vient de se déclencher"),
    ("spot", "spot acheteur 1 h", "achats − ventes au marché ≥ +10 % du volume sur 1 h (Binance)"),
    ("spot", "spot acheteur 4 h", "achats − ventes au marché ≥ +5 % du volume sur 4 h (Binance)"),
    ("spot", "spot vendeur 4 h", "achats − ventes au marché ≤ −5 % sur 4 h"),
    ("fund", "funding négatif", "funding Gate ≤ −0,01 % (les vendeurs à découvert paient)"),
    ("fund", "funding très négatif", "funding Gate ≤ −0,05 %"),
    ("foule", "foule vendeuse", "plus de comptes vendeurs qu'acheteurs sur Gate (L/S < 1)"),
    ("foule", "foule acheteuse", "L/S Gate > 1,5"),
    ("oi", "OI en hausse 4 h", "positions ouvertes + 3 % sur 4 h"),
    ("oi", "OI en baisse 4 h", "positions ouvertes − 3 % sur 4 h"),
]
GROUP = {n: g for g, n, _ in CONDS}
DATA = {"spot": "spot", "fund": "fund", "foule": "gate", "oi": "gate"}     # conditions qui demandent des données en plus


def _asof(s, t):
    """Valeurs de la série s connues à chaque instant de t (NaN avant le début)."""
    if s is None or not len(s): return np.full(len(t), np.nan)
    i = s.index.searchsorted(t, side="right") - 1
    v = s.to_numpy(dtype=float)[np.clip(i, 0, None)]
    v[i < 0] = np.nan
    return v


def outcome(df, X):
    """Pour une entrée à chaque clôture : (R net de frais, issue). 1 R = le stop. Issue 1 = objectif +X % atteint avant
    le stop −X/2 % (R = +2), −1 = stop (R = −1), 0 = ni l'un ni l'autre en 12 h (R = résultat à 12 h).
    Bougie qui touche les deux : stop (prudent). NaN si le suivi de 12 h n'est pas complet ou X inconnu."""
    hi, lo, cl = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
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


def features(df, btc, F):
    """Conditions (booléens) et disponibilité des données pour une crypto. df enrichi (EMA, RSI, ATR)."""
    n = len(df); cl = df.close.to_numpy(); hi = df.high.to_numpy(); vol = df.volume.to_numpy()
    E = {p: df[f"EMA{p}"].to_numpy() for p in (20, 50, 100, 200)}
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
    C = {
        "plus fort que BTC 4 h": c4 - b4 >= 2, "plus fort que BTC 24 h": c24 - b24 >= 5,
        "BTC en hausse 4 h": b4 > 0, "BTC en baisse 4 h": b4 < -1,
        "au-dessus de l'EMA200": cl > E[200], "EMA20 > EMA50": E[20] > E[50],
        "cassure du plus haut 4 h": cl > hh4, "cassure du plus haut 24 h": cl > hh24,
        "RSI > 60": r > 60, "RSI < 35": r < 35,
        "volume ×3": vol >= 3 * vmed, "volume 4 h ×2": v4.to_numpy() >= 2 * v4med,
        "compression EMA": spread <= 2, "double signal": dbl,
    }
    have = {"spot": False, "fund": np.zeros(n, bool), "gate": np.zeros(n, bool)}
    if "buy_usd" in df and df.buy_usd.notna().mean() > 0.9:
        bv, vv = df.buy_usd.rolling(H1).sum(), df.vol_usd.rolling(H1).sum()
        n1 = ((2 * bv - vv) / vv * 100).to_numpy()
        bv, vv = df.buy_usd.rolling(H4).sum(), df.vol_usd.rolling(H4).sum()
        n4 = ((2 * bv - vv) / vv * 100).to_numpy()
        C.update({"spot acheteur 1 h": n1 >= 10, "spot acheteur 4 h": n4 >= 5, "spot vendeur 4 h": n4 <= -5})
        have["spot"] = np.isfinite(n4)
    T = df.index + pd.Timedelta(minutes=BAR)            # clôture de la bougie
    fu = _asof(F.get("fund") if F else None, T)
    C.update({"funding négatif": fu <= -0.01, "funding très négatif": fu <= -0.05})
    have["fund"] = np.isfinite(fu)
    g = F.get("gate") if F else None
    if g is not None and len(g):
        tg = T - flows.LAG                                # stats futures arrêtées 1 h avant (pas de triche)
        ls = _asof(g.lsr_account[g.lsr_account > 0], tg) if "lsr_account" in g else np.full(n, np.nan)
        oi_s = g["open_interest"] if "open_interest" in g else g.get("open_interest_usd")
        if oi_s is not None:
            oi_s = oi_s[oi_s > 0]; o = _asof(oi_s, tg); o4 = _asof(oi_s, tg - pd.Timedelta(hours=4))
            doi = (o / o4 - 1) * 100
        else:
            doi = np.full(n, np.nan)
        C.update({"foule vendeuse": ls < 1, "foule acheteuse": ls > 1.5, "OI en hausse 4 h": doi >= 3, "OI en baisse 4 h": doi <= -3})
        have["gate"] = np.isfinite(ls) & np.isfinite(doi)
    for _, name, _ in CONDS:
        C.setdefault(name, np.zeros(n, bool))
        C[name] = np.nan_to_num(np.asarray(C[name], dtype=float), nan=0).astype(bool)
    if have["spot"] is False: have["spot"] = np.zeros(n, bool)
    return C, have


def collect(top_n=100, days=60, progress=None, only=None):
    import data
    say = progress or (lambda *a: None)
    say(0.02, "Liste des cryptos…")
    U, src = data.universe_for(top_n, only)
    syms = U.crypto.tolist()
    need = syms + (["BTC"] if "BTC" not in syms else [])
    warm = 7 * D1 + 300
    D = data.many_candles(need, TF, days * D1 + warm + H, src,
                          progress=lambda i, k: say(0.03 + 0.45 * i / k, f"Historique M15 {i}/{k}"))
    t0 = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days + 9)
    FL = flows.fetch_all([s for s in syms if s in D], t0, korea=False,
                         progress=lambda i, k: say(0.5 + 0.4 * i / k, f"Futures Gate (funding, long/short, OI) {i}/{k}"))
    btc = D["BTC"][0] if "BTC" in D else None
    say(0.92, "Calcul des conditions…")
    parts = []
    for cid, s in enumerate(syms):
        if s not in D: continue
        df = D[s][0]
        if len(df) < warm + 200: continue
        df = setups.enrich(df)
        h1 = (df.close / df.close.shift(H1) - 1).abs() * 100
        X = np.maximum(1.0, 3 * h1.shift(1).rolling(7 * D1, min_periods=3 * D1).median()).to_numpy()
        R, W = outcome(df, X)
        C, have = features(df, btc, FL.get(s))
        keep = np.arange(len(df)) >= warm                  # indicateurs « chauds » (EMA200, médianes sur 7 jours)
        keep &= df.index >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
        P = pd.DataFrame({k: v[keep] for k, v in C.items()})
        P["_spot"], P["_fund"], P["_gate"] = have["spot"][keep], have["fund"][keep], have["gate"][keep]
        P["R"], P["W"], P["X"], P["t"], P["coin"] = R[keep], W[keep], X[keep], df.index[keep], cid
        parts.append(P)
    say(1.0, "Terminé")
    if not parts: return dict(rows=pd.DataFrame(), syms=syms, days=days)
    rows = pd.concat(parts, ignore_index=True)
    cut = rows.t.quantile(TRAIN)
    rows["train"] = rows.t < cut
    return dict(rows=rows, syms=syms, days=days, cut=cut, n_coins=rows.coin.nunique())


def _entries(m, coin):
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


def _stats(r, b):
    """moyenne, marge (1 SE) et verdict d'un groupe d'entrées r face au hasard b (R)."""
    n = len(r); m = r.mean() if n else np.nan; base = b.mean() if len(b) else np.nan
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
    names = [n for _, n, _ in CONDS]
    M = {n: x[n].to_numpy() & ok for n in names}
    need = {n: (x["_" + DATA[GROUP[n]]].to_numpy() if GROUP[n] in DATA else np.ones(len(x), bool)) & ok for n in names}
    combos = [c for k in range(1, max_k + 1) for c in combinations(names, k) if len({GROUP[n] for n in c}) == k]
    res = []
    for c in combos:
        m = M[c[0]].copy(); av = need[c[0]].copy()
        for n in c[1:]: m &= M[n]; av &= need[n]
        e = _entries(m, coin)
        et, ev = e[tr[e]], e[~tr[e]]
        if len(et) < min_train: continue
        rt, bt = R[et], R[av & tr]
        se = rt.std(ddof=1) / np.sqrt(len(rt))
        t = (rt.mean() - bt.mean()) / se if len(bt) and se > 0 else np.nan
        res.append(dict(c=c, et=et, ev=ev, av=av, t=t, rt=rt.mean(), bt=bt.mean() if len(bt) else np.nan))
    if not res: return dict(table=pd.DataFrame(), tested=len(combos), kept=0)
    # sur TOUTES les combinaisons retenues : combien battent le hasard en vérification (le hasard seul en donnerait ~2-3 %)
    good = 0
    for r in res:
        n, m, b, se, _ = _stats(R[r["ev"]], R[r["av"] & ~tr])
        r["vt"] = n >= 20 and np.isfinite(se) and m - b >= 2 * se
        good += r["vt"]
    kept = len(res)
    res = sorted(res, key=lambda r: -np.nan_to_num(r["t"], nan=-1e9))[:top]
    out = []
    for r in res:
        ev = r["ev"]
        n, m, b, se, v = _stats(R[ev], R[r["av"] & ~tr])
        out.append({"verdict": v, "combinaison": " + ".join(r["c"]), "n choix": len(r["et"]), "€ choix": r["rt"] * 10,
                    "hasard choix €": r["bt"] * 10, "n vérif": n, "€ vérif": m * 10, "marge ±€": 2 * se * 10,
                    "hasard vérif €": b * 10, "objectif atteint %": (W[ev] == 1).mean() * 100 if n else np.nan,
                    "stop %": (W[ev] == -1).mean() * 100 if n else np.nan,
                    "cryptos": len(set(coin[ev])), "jours": len(set(day[ev]))})
    return dict(table=pd.DataFrame(out), tested=len(combos), kept=kept, good=good,
                base_train=R[ok & tr].mean() * 10, base_test=R[ok & ~tr].mean() * 10)


def text(V, E):
    x = V["rows"]
    if not len(x) or not len(E["table"]): return "Aucune donnée ou aucune combinaison avec assez de cas."
    T = E["table"]
    f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m %Hh")
    exp = max(1, round(E["kept"] * 0.025))
    L = [f"Combinaisons · M15 · {V['days']} j · {V['n_coins']} cryptos · {len(x):,} bougies".replace(",", " "),
         f"Choix sur {f(x.t.min())} → {f(V['cut'])} · vérification sur {f(V['cut'])} → {f(x.t.max())} (jamais vue pendant le choix)",
         "Règle testée : achat à la clôture, objectif +X % (2 × le risque), stop −X/2 %, 12 h max ; X adapté à chaque crypto. "
         "€ = gain moyen par trade pour 10 € risqués, frais compris.",
         f"Entrer au hasard : {E['base_train']:+.2f} € (choix) / {E['base_test']:+.2f} € (vérif).",
         f"{E['tested']} combinaisons cohérentes, {E['kept']} avec assez de cas. En vérification, {E['good']} battent le hasard "
         f"(la chance seule en donnerait ~{exp}).",
         f"Les {len(T)} meilleures sur la période de choix, et ce qu'elles ont donné ensuite :"]
    for _, r in T.iterrows():
        L.append(f"{r.verdict} · {r.combinaison} : choix {r['€ choix']:+.2f} € (n {r['n choix']}, hasard {r['hasard choix €']:+.2f}) "
                 f"→ vérif {r['€ vérif']:+.2f} € ± {r['marge ±€']:.2f} (n {r['n vérif']}, {r.cryptos} cryptos, {r.jours} jours, "
                 f"objectif {r['objectif atteint %']:.0f} %, stop {r['stop %']:.0f} %) · hasard {r['hasard vérif €']:+.2f} €")
    return "\n".join(L)
