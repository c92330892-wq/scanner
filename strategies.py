"""Trois stratégies testées sur plusieurs années (bougies journalières, achat au comptant seulement) puis déployées aujourd'hui.

1. Tendance de fond : achat d'une clôture au plus haut de 50 jours (si BTC au-dessus de sa moyenne 200 j), sortie quand la
   clôture passe sous le plus bas des 20 derniers jours. Taille = risque fixe en % du capital.
2. Rotation hebdomadaire : chaque lundi, les K cryptos les plus fortes (moyenne des hausses sur 4 et 12 semaines, au-dessus de
   leur moyenne 50 j), parts égales ; tout en liquide si BTC est sous sa moyenne 200 j.
3. Achat de panique : après une journée à −15 % ou pire avec volume ×2, ordre limite 3 % plus bas pour le lendemain ;
   revente à +12 % (ordre limite), stop à la clôture −15 %, sinon après 5 jours.

Pas de regard vers le futur : décisions à la clôture du jour J (00 h UTC), exécution à l'ouverture de J+1 (ou ordres limites
dans la journée J+1). 0,1 % par ordre (frais + glissement). Univers : à chaque date, les 100 cryptos les plus échangées
(volume moyen 30 j) parmi le top 300 actuel ayant ≥ 90 jours de cotation.
Biais connu : le top 300 actuel exclut les cryptos mortes ou retirées de la cote (résultats un peu trop optimistes)."""
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

import data

VERSION = 3
COST = 0.001          # 0,1 % par ordre
DAYS = 2400           # ~6,5 ans de bougies journalières (200 j de chauffe pour la moyenne 200 j de BTC)
TOP_LIQ = 100         # univers à chaque date : les 100 plus gros volumes moyens 30 j
MIN_HIST = 90         # jours de cotation minimum (évite les premiers jours après un listing)
START = 1000.0        # capital de départ du test ($)
W6 = 182              # fenêtre « 6 mois » en jours
NAMES = {"s1": "1. Tendance de fond", "s2": "2. Rotation hebdomadaire", "s3": "3. Achat de panique",
         "s4": "4. Rotation saison des altcoins"}
# répartitions du portefeuille combiné (tendance / rotation / panique), sans rééquilibrage
ALLOCS = {"40/40/20": {"s1": 0.4, "s2": 0.4, "s3": 0.2}, "50/0/50": {"s1": 0.5, "s2": 0.0, "s3": 0.5},
          "30/0/70": {"s1": 0.3, "s2": 0.0, "s3": 0.7}, "0/0/100": {"s1": 0.0, "s2": 0.0, "s3": 1.0},
          # rotation = 4. saison des altcoins
          "30/30/40 (rotation saison alt)": {"s1": 0.3, "s4": 0.3, "s3": 0.4},
          "20/20/60 (rotation saison alt)": {"s1": 0.2, "s4": 0.2, "s3": 0.6}}
ALT_TOP, ALT_HIST, ALT_SMA = 50, 365, 100      # 4. : 50 plus gros volumes, cotées depuis ≥ 365 j, ETH/BTC > moyenne 100 j


# ---------- données ----------
def load(n=300, days=DAYS, progress=None, workers=8):
    """Bougies journalières du top n (CoinGecko) + BTC. Renvoie (panneaux {open, high, low, close, vol_usd}, cryptos sans données)."""
    M, _src = data.market_caps(n)
    syms = list(dict.fromkeys(["BTC"] + M.crypto.tolist()))
    fx = (data.candles_binance, data.candles_gate, data.candles_okx)     # OKX en dernier : 100 bougies par requête
    out, miss, done = {}, [], 0
    with ThreadPoolExecutor(workers) as pool:
        futs = {s: pool.submit(data.candles, s, "1d", days, "binance", fx) for s in syms}
        for s, f in futs.items():
            try:
                df, _ = f.result()
            except Exception:
                df = None
            if df is None or len(df) < 60: miss.append(s)
            else:
                df.index = df.index.floor("D")             # certaines plateformes coupent la journée à une autre heure
                out[s] = df[~df.index.duplicated(keep="last")]
            done += 1
            if progress: progress(done, len(futs))
    if "BTC" not in out: raise RuntimeError("Bougies journalières de BTC indisponibles : réessaie dans une minute.")
    idx = out["BTC"].index
    P = {k: pd.DataFrame({s: d[k] for s, d in out.items()}).reindex(idx) for k in ("open", "high", "low", "close", "vol_usd")}
    return P, miss


def indicators(P):
    C, V = P["close"], P["vol_usd"]
    liq = V.rolling(30, min_periods=20).mean()
    rk = liq.rank(axis=1, ascending=False)
    elig = (rk <= TOP_LIQ) & (C.notna().cumsum() >= MIN_HIST) & C.notna()
    btc = C["BTC"]
    regime = (btc > btc.rolling(200, min_periods=200).mean()).to_numpy()
    return elig.to_numpy(), regime


def indicators_alt(P, I):
    """4. Rotation saison des altcoins : univers plus sûr (50 plus gros volumes, cotées depuis ≥ 1 an) et régime
    « BTC > moyenne 200 j ET ETH/BTC > moyenne 100 j » (l'argent passe de BTC aux altcoins). Règle fixée avant le test."""
    C, V = P["close"], P["vol_usd"]
    liq = V.rolling(30, min_periods=20).mean()
    rk = liq.rank(axis=1, ascending=False)
    # âge de cotation : une crypto présente dès le 1er jour des données était cotée AVANT (âge réel inconnu mais ≥ 0) :
    # on ne la bloque pas pendant la 1re année des données (sinon toute la saison des altcoins 2021 serait exclue)
    age = C.notna().cumsum() + np.where(C.iloc[0].notna(), ALT_HIST, 0)
    elig = (rk <= ALT_TOP) & (age >= ALT_HIST) & C.notna()
    if "ETH" in C:
        eb = C["ETH"] / C["BTC"]
        alt = (eb > eb.rolling(ALT_SMA, min_periods=ALT_SMA).mean()).to_numpy()
    else:
        alt = np.zeros(len(C), bool)
    return elig.to_numpy(), I[1] & alt, alt


# ---------- carnet d'ordres simulé ----------
class Book:
    def __init__(self, cash, cols):
        self.cash, self.cols, self.pos, self.trades = cash, cols, {}, []

    def buy(self, j, px, usd, d, **meta):
        usd = min(usd, self.cash)
        if not (np.isfinite(px) and px > 0) or usd < 1e-6 * START: return False
        self.cash -= usd
        self.pos[j] = dict(qty=usd * (1 - COST) / px, cost=usd, px=px, d=d, days=0, **meta)
        return True

    def sell(self, j, px, d, why):
        p = self.pos.pop(j)
        got = p["qty"] * px * (1 - COST)
        self.cash += got
        self.trades.append(dict(crypto=self.cols[j], entrée=p["d"], prix_entrée=p["px"], sortie=d, prix_sortie=px,
                                résultat_pct=(got / p["cost"] - 1) * 100, gain=got - p["cost"], mise=p["cost"], motif=why))

    def value(self, cf):
        return self.cash + sum(p["qty"] * cf[j] for j, p in self.pos.items() if np.isfinite(cf[j]))

    def invested(self, cf):
        return sum(p["qty"] * cf[j] for j, p in self.pos.items() if np.isfinite(cf[j]))


def _arrays(P):
    O, H, L, C = (P[k].to_numpy() for k in ("open", "high", "low", "close"))
    Cf = P["close"].ffill().to_numpy()
    nn = ~np.isnan(C)
    last = np.where(nn.any(0), len(C) - 1 - np.argmax(nn[::-1], axis=0), -1)    # dernière bougie de chaque crypto
    return O, H, L, C, Cf, last


def _gone(B, i, Cf, last, d):
    """Crypto qui n'a plus de bougies (retirée de la cote) : vendue au dernier prix connu."""
    for j in [j for j in B.pos if i > last[j]]:
        B.sell(j, Cf[last[j], j], d, "plus coté")


def _result(B, P, eq, inv, i0, state):
    dates = P["close"].index[i0:]
    E = pd.Series(eq, index=dates)
    T = pd.DataFrame(B.trades)
    return dict(eq=E, expo=pd.Series(inv, index=dates) / E, trades=T, state=state)


# ---------- 1. tendance de fond ----------
def s1(P, I, entry=50, exit_=20, risk=0.02, maxpos=6, cap=0.25, i0=200):
    C = P["close"]
    hi = C.shift(1).rolling(entry, min_periods=entry).max().to_numpy()
    lo = C.shift(1).rolling(exit_, min_periods=exit_).min().to_numpy()
    lo_now = C.rolling(exit_, min_periods=exit_).min().to_numpy()        # niveau de sortie pour le jour suivant (alarme)
    mom = (C / C.shift(90) - 1).to_numpy()
    O, H, L, Cc, Cf, last = _arrays(P)
    elig, regime = I
    brk = (Cc > hi) & elig & regime[:, None]
    dates, cols = C.index, list(C.columns)
    B = Book(START, cols)
    ps, pb, eq, inv = [], [], [], []
    for i in range(i0, len(dates)):
        d = dates[i]
        for j in list(ps):
            if j in B.pos and np.isfinite(O[i, j]): B.sell(j, O[i, j], d, f"clôture sous le plus bas {exit_} j"); ps.remove(j)
        for j, usd in pb:
            if j not in B.pos and np.isfinite(O[i, j]): B.buy(j, O[i, j], usd, d)
        pb = []
        _gone(B, i, Cf, last, d)
        e = B.value(Cf[i]); eq.append(e); inv.append(B.invested(Cf[i]))
        for j in B.pos:
            if np.isfinite(Cc[i, j]) and Cc[i, j] < lo[i, j] and j not in ps: ps.append(j)
        free = maxpos - (len(B.pos) - len(ps))
        cand = [j for j in np.flatnonzero(brk[i]) if j not in B.pos]
        cand.sort(key=lambda j: -np.nan_to_num(mom[i, j], nan=-9))
        cash = B.cash
        for j in cand[:max(0, free)]:
            dist = (Cc[i, j] - lo_now[i, j]) / Cc[i, j]
            if not np.isfinite(dist): continue
            usd = min(e * risk / max(dist, 0.05), e * cap, cash)
            if usd > 0.01 * e: pb.append((j, usd)); cash -= usd
    state = dict(kind="s1", pos=[dict(crypto=cols[j], entrée=p["d"], prix=p["px"], dernier=Cf[-1, j],
                                      résultat_pct=(Cf[-1, j] / p["px"] - 1) * 100, part=p["qty"] * Cf[-1, j] / eq[-1] * 100,
                                      alarme=lo_now[-1, j], vendre=j in ps) for j, p in B.pos.items()],
                 buy=[dict(crypto=cols[j], part=usd / eq[-1] * 100, prix=Cc[-1, j], alarme=lo_now[-1, j]) for j, usd in pb],
                 regime=bool(regime[-1]))
    return _result(B, P, eq, inv, i0, state)


# ---------- 2. rotation hebdomadaire ----------
def s2(P, I, k=5, buffer=2, i0=200):
    C = P["close"]
    score = ((C / C.shift(28) - 1 + C / C.shift(84) - 1) / 2).to_numpy()
    above = (C > C.rolling(50, min_periods=50).mean()).to_numpy()
    O, H, L, Cc, Cf, last = _arrays(P)
    elig, regime = I
    ok = elig & above & np.isfinite(score)
    dates, cols = C.index, list(C.columns)
    B = Book(START, cols)
    ps, pb, eq, inv, top_last = [], [], [], [], []
    for i in range(i0, len(dates)):
        d = dates[i]
        for j in list(ps):
            if j in B.pos and np.isfinite(O[i, j]): B.sell(j, O[i, j], d, "sortie du classement"); ps.remove(j)
        for j, usd in pb:
            if j not in B.pos and np.isfinite(O[i, j]): B.buy(j, O[i, j], usd, d)
        pb = []
        _gone(B, i, Cf, last, d)
        e = B.value(Cf[i]); eq.append(e); inv.append(B.invested(Cf[i]))
        rank = [j for j in np.argsort(-np.where(ok[i], score[i], -np.inf)) if ok[i, j]]
        top_last = rank[:k]
        if dates[i].weekday() != 6: continue          # bougie du dimanche : clôture lundi 00 h UTC → décision hebdomadaire
        keep = set(rank[:k * buffer]) if regime[i] else set()
        for j in B.pos:
            if j not in keep and j not in ps: ps.append(j)
        n_after = len(B.pos) - len(ps)
        cash = B.cash + sum(B.pos[j]["qty"] * Cf[i, j] * (1 - COST) for j in ps)
        if regime[i]:
            for j in rank[:k]:
                if n_after >= k: break
                if j in B.pos: continue
                usd = min(e / k, cash)
                if usd > 0.01 * e: pb.append((j, usd)); cash -= usd; n_after += 1
    state = dict(kind="s2", pos=[dict(crypto=cols[j], entrée=p["d"], prix=p["px"], dernier=Cf[-1, j],
                                      résultat_pct=(Cf[-1, j] / p["px"] - 1) * 100, part=p["qty"] * Cf[-1, j] / eq[-1] * 100,
                                      vendre=j in ps) for j, p in B.pos.items()],
                 buy=[dict(crypto=cols[j], part=usd / eq[-1] * 100, prix=Cc[-1, j]) for j, usd in pb],
                 top=[dict(crypto=cols[j], score=score[-1, j] * 100) for j in top_last],
                 regime=bool(regime[-1]), next=dates[-1] + pd.Timedelta(days=(6 - dates[-1].weekday()) % 7 or 7))
    return _result(B, P, eq, inv, i0, state)


# ---------- 3. achat de panique ----------
def s3(P, I, drop=0.15, volx=2.0, dip=0.03, target=0.12, stop=0.15, hold=5, risk=0.02, maxpos=5, cap=0.25, i0=200):
    C, V = P["close"], P["vol_usd"]
    r1 = (C / C.shift(1) - 1).to_numpy()
    vm = V.shift(1).rolling(20, min_periods=15).mean().to_numpy()
    O, H, L, Cc, Cf, last = _arrays(P)
    elig, regime = I
    sig = (r1 <= -drop) & (V.to_numpy() >= volx * vm) & elig
    dates, cols = C.index, list(C.columns)
    B = Book(START, cols)
    ps, lim, eq, inv = [], [], [], []
    for i in range(i0, len(dates)):
        d = dates[i]
        for j in list(ps):
            if j in B.pos and np.isfinite(O[i, j]):
                B.sell(j, O[i, j], d, "stop clôture −15 %" if B.pos[j]["stop_hit"] else f"{hold} jours écoulés"); ps.remove(j)
        # revente à l'objectif (ordre limite posé dès le lendemain de l'achat) ; touché franchement (+0,2 %) pour être rempli
        for j in [j for j in B.pos if B.pos[j]["d"] < d]:
            t = B.pos[j]["px"] * (1 + target)
            if np.isfinite(O[i, j]) and O[i, j] >= t: B.sell(j, O[i, j], d, f"objectif +{target * 100:.0f} %")
            elif np.isfinite(H[i, j]) and H[i, j] >= t * 1.002: B.sell(j, t, d, f"objectif +{target * 100:.0f} %")
        # ordres limites d'achat posés la veille
        for j, px, usd in lim:
            if j in B.pos or not np.isfinite(L[i, j]): continue
            if np.isfinite(O[i, j]) and O[i, j] <= px: B.buy(j, O[i, j], usd, d, stop_hit=False)
            elif L[i, j] <= px * 0.998: B.buy(j, px, usd, d, stop_hit=False)
        lim = []
        _gone(B, i, Cf, last, d)
        e = B.value(Cf[i]); eq.append(e); inv.append(B.invested(Cf[i]))
        for j, p in B.pos.items():
            p["days"] += 1
            if j in ps: continue
            if np.isfinite(Cc[i, j]) and Cc[i, j] < p["px"] * (1 - stop): p["stop_hit"] = True; ps.append(j)
            elif p["days"] >= hold: ps.append(j)
        free = maxpos - len(B.pos)
        cand = sorted(np.flatnonzero(sig[i]), key=lambda j: r1[i, j])
        cash = B.cash
        for j in [j for j in cand if j not in B.pos][:max(0, free)]:
            usd = min(e * risk / stop, e * cap, cash)
            if usd > 0.01 * e: lim.append((j, Cc[i, j] * (1 - dip), usd)); cash -= usd
    state = dict(kind="s3", pos=[dict(crypto=cols[j], entrée=p["d"], prix=p["px"], dernier=Cf[-1, j],
                                      résultat_pct=(Cf[-1, j] / p["px"] - 1) * 100, part=p["qty"] * Cf[-1, j] / eq[-1] * 100,
                                      objectif=p["px"] * (1 + target), stop=p["px"] * (1 - stop), jours=p["days"],
                                      vendre=j in ps) for j, p in B.pos.items()],
                 buy=[dict(crypto=cols[j], part=usd / eq[-1] * 100, limite=px, objectif=px * (1 + target), stop=px * (1 - stop),
                           baisse=r1[-1, j] * 100) for j, px, usd in lim],
                 regime=bool(regime[-1]))
    return _result(B, P, eq, inv, i0, state)


# ---------- statistiques ----------
def stats(E, T=None, expo=None):
    """Résultat d'une courbe de capital : multiple final, pire baisse, fenêtres de 6 mois, années, moitiés A / B."""
    E = E.dropna()
    r6 = (E.shift(-W6) / E).dropna()
    mid = E.index[0] + (E.index[-1] - E.index[0]) / 2
    a, b = E[E.index < mid], E[E.index >= mid]
    yr = E.resample("YE").last()
    yr = (yr / pd.concat([pd.Series([E.iloc[0]], index=[E.index[0]]), yr.iloc[:-1]]).to_numpy() - 1) * 100
    out = dict(final=E.iloc[-1], mult=E.iloc[-1] / E.iloc[0], dd=(E / E.cummax() - 1).min() * 100,
               A=(a.iloc[-1] / a.iloc[0] - 1) * 100, B=(b.iloc[-1] / a.iloc[-1] - 1) * 100,
               med6=r6.median(), p10=r6.quantile(0.1), p90=r6.quantile(0.9), max6=r6.max(), min6=r6.min(),
               x2=(r6 >= 2).mean() * 100, x5=(r6 >= 5).mean() * 100, neg=(r6 < 1).mean() * 100,
               years={y.year: v for y, v in yr.items()})
    if T is not None:
        out.update(n=len(T), win=(T.résultat_pct > 0).mean() * 100 if len(T) else np.nan,
                   gain=T[T.résultat_pct > 0].résultat_pct.mean() if len(T) else np.nan,
                   perte=T[T.résultat_pct <= 0].résultat_pct.mean() if len(T) else np.nan)
    if expo is not None: out["expo"] = expo.mean() * 100
    return out


VARIANTS = {"s1": [("plus haut 20 j / sortie 10 j", dict(entry=20, exit_=10)), ("plus haut 50 j / sortie 20 j", {}),
                   ("plus haut 100 j / sortie 50 j", dict(entry=100, exit_=50))],
            "s2": [("top 3", dict(k=3)), ("top 5", {}), ("top 10", dict(k=10))],
            "s3": [("chute −10 %", dict(drop=0.10)), ("chute −15 %", {}), ("chute −20 %", dict(drop=0.20))]}
FUN = {"s1": s1, "s2": s2, "s3": s3, "s4": s2}       # 4. = même rotation, univers et régime de saison des altcoins
VARIANTS["s4"] = VARIANTS["s2"]


def run_all(P, risk=0.02):
    """Les 4 stratégies (réglages fixés à l'avance), leurs variantes (solidité), le portefeuille combiné et BTC conservé."""
    I = indicators(P)
    Ia = indicators_alt(P, I)
    R = {}
    for s, f in FUN.items():
        kw = dict(risk=risk) if s in ("s1", "s3") else {}
        Ix = Ia[:2] if s == "s4" else I
        R[s] = f(P, Ix, **kw)
        R[s]["stats"] = stats(R[s]["eq"], R[s]["trades"], R[s]["expo"])
        R[s]["var"] = []
        for lab, v in VARIANTS[s]:
            r = R[s] if not v else f(P, Ix, **kw, **v)
            R[s]["var"].append((lab, stats(r["eq"], r["trades"])))
    R["s4"]["state"]["ethbtc"] = bool(Ia[2][-1])
    R["s4"]["state"]["btc200"] = bool(I[1][-1])
    E = R["s1"]["eq"]
    btc = P["close"]["BTC"].reindex(E.index).ffill()
    R["btc"] = dict(eq=btc / btc.iloc[0] * START, stats=stats(btc / btc.iloc[0] * START))
    R["period"] = (E.index[0], E.index[-1])
    R["n"] = P["close"].shape[1]
    R["risk"] = risk
    return R


def mix(R, alloc="40/40/20"):
    """Portefeuille combiné : chaque stratégie gère sa part du capital, sans rééquilibrage."""
    E = sum(ALLOCS[alloc].get(s, 0) * R[s]["eq"] for s in FUN)
    return dict(eq=E, stats=stats(E))


# ---------- texte ----------
def _px(v):
    return "–" if not np.isfinite(v) else np.format_float_positional(v, precision=4, unique=False, fractional=False, trim="-") if v < 1 else f"{v:,.2f}".replace(",", " ")


def _eur(v):
    return f"{v:,.0f}".replace(",", " ")


def _m(x):
    return f"x{x:.2f}"


def report(R, capital=1000.0, miss=(), alloc="40/40/20"):
    a, b = R["period"]
    L = [f"💼 BILAN DES 4 STRATÉGIES · bougies journalières · {R['n']} cryptos · {a:%d/%m/%y} → {b:%d/%m/%y}",
         f"Départ 1000 $ · 0,1 % par ordre · décisions à la clôture journalière (00 h UTC = 1 h / 2 h Paris), exécution à l'ouverture suivante "
         f"ou par ordre limite · risque par trade (stratégies 1 et 3) : {R['risk'] * 100:.0f} % du capital. "
         "Univers à chaque date : 100 plus gros volumes du top 300 actuel. ⚠️ Les cryptos mortes depuis ne sont pas dans le test : "
         "résultats un peu trop beaux, surtout pour la rotation. 4. = rotation seulement en saison des altcoins (BTC > moyenne 200 j "
         "ET ETH/BTC > moyenne 100 j), parmi les 50 plus gros volumes cotés depuis ≥ 1 an : règle fixée AVANT ce test.", ""]
    rows = [(NAMES[s], R[s]["stats"]) for s in FUN] + [(f"Portefeuille {alloc} (tendance / rotation / panique)", mix(R, alloc)["stats"]), ("BTC acheté et gardé", R["btc"]["stats"])]
    L.append("RÉSULTAT SUR TOUTE LA PÉRIODE (1000 $ au départ)")
    for n, st in rows:
        L.append(f"• {n} : {_eur(st['final'])} $ ({_m(st['mult'])}) · pire baisse {st['dd']:.0f} % · 1re moitié {st['A']:+.0f} % · "
                 f"2de moitié {st['B']:+.0f} %"
                 + (f" · {st['n']} trades, {st['win']:.0f} % gagnants (gain moyen {st['gain']:+.1f} %, perte moyenne {st['perte']:+.1f} %), "
                    f"investi {st['expo']:.0f} % du temps" if "n" in st and st["n"] else ""))
    L += ["", "SUR 6 MOIS (toutes les fenêtres de 6 mois de la période, une par jour de départ)"]
    for n, st in rows:
        L.append(f"• {n} : médiane {_m(st['med6'])} · 1 fois sur 10 moins de {_m(st['p10'])} · 1 fois sur 10 plus de {_m(st['p90'])} · "
                 f"meilleure {_m(st['max6'])} · pire {_m(st['min6'])} · x2 atteint {st['x2']:.0f} % du temps · x5 {st['x5']:.0f} % · "
                 f"en perte {st['neg']:.0f} %")
    yrs = sorted(set().union(*[st["years"] for _, st in rows]))
    L += ["", "PAR ANNÉE (%)  " + " · ".join(str(y) + ("*" if y in (a.year, b.year) else "") for y in yrs) + "   (* année incomplète)"]
    for n, st in rows:
        L.append(f"• {n} : " + " · ".join(f"{st['years'][y]:+.0f}" if y in st["years"] else "–" for y in yrs))
    L += ["", "SOLIDITÉ : mêmes règles, réglages voisins (si un seul réglage gagne, c'est de la chance)"]
    for s in FUN:
        L.append(f"• {NAMES[s]} : " + " · ".join(f"{lab} {_m(st['mult'])} (pire baisse {st['dd']:.0f} %)" for lab, st in R[s]["var"]))
    L += ["", f"À FAIRE AUJOURD'HUI (selon les règles, pour {_eur(capital)} € répartis {alloc.replace("/", " / ")}). « En cours » = ce que la stratégie "
               "détient déjà ; si tu démarres, suis la ligne « Démarrage »."]
    for s in FUN:
        stt, part = R[s]["state"], capital * ALLOCS[alloc].get(s, 0)
        if part <= 0:
            L.append(f"{NAMES[s]} : non utilisée dans cette répartition"); continue
        if s == "s4":
            L.append(f"{NAMES[s]} ({_eur(part)} €) · BTC {'au-dessus de' if stt['btc200'] else 'SOUS'} sa moyenne 200 j · "
                     f"ETH/BTC {'au-dessus de' if stt['ethbtc'] else 'SOUS'} sa moyenne 100 j → saison des altcoins : {'OUI' if stt['regime'] else 'non'}")
        else:
            L.append(f"{NAMES[s]} ({_eur(part)} €) · BTC {'au-dessus de' if stt['regime'] else 'SOUS'} sa moyenne 200 j")
        for p in stt["pos"]:
            x = f"  – en cours : {p['crypto']} depuis le {p['entrée']:%d/%m/%y} à {_px(p['prix'])}, dernier {_px(p['dernier'])} ({p['résultat_pct']:+.0f} %)"
            if s == "s1":
                dist = (p["dernier"] - p["alarme"]) / p["dernier"]
                x += f" · alarme clôture journalière sous {_px(p['alarme'])} ({-dist * 100:.0f} %)"
                if not p["vendre"] and 0 < dist <= 0.15:
                    x += f" · si tu entres maintenant : {_eur(min(part * R['risk'] / max(dist, 0.05), part * 0.25))} €"
                elif not p["vendre"] and dist > 0.15:
                    x += " · alarme trop loin pour entrer maintenant"
            if s == "s3": x += f" · vente limite {_px(p['objectif'])} · stop clôture sous {_px(p['stop'])} · jour {p['jours']}/5"
            if p["vendre"]: x += " · ➜ À VENDRE à l'ouverture"
            L.append(x)
        for p in stt["buy"]:
            if s == "s1":
                L.append(f"  ➜ ACHETER {p['crypto']} vers {_px(p['prix'])} : {_eur(p['part'] / 100 * part)} € · alarme clôture journalière sous "
                         f"{_px(p['alarme'])}")
            elif s in ("s2", "s4"):
                L.append(f"  ➜ ACHETER {p['crypto']} vers {_px(p['prix'])} : {_eur(p['part'] / 100 * part)} €")
            else:
                L.append(f"  ➜ ORDRE LIMITE {p['crypto']} (journée à {p['baisse']:.0f} %) à {_px(p['limite'])} pour 24 h : "
                         f"{_eur(p['part'] / 100 * part)} € · revente limite {_px(p['objectif'])} · stop clôture sous {_px(p['stop'])}")
        if s == "s1":
            L.append("  Démarrage : achète les ➜ ; une position « en cours » seulement si son alarme est à moins de 15 % sous le prix "
                     "(sinon le risque est trop loin), avec le montant indiqué.")
        if s in ("s2", "s4"):
            L.append("  classement actuel : " + ", ".join(f"{t['crypto']} ({t['score']:+.0f} %)" for t in stt["top"])
                     + f" · prochaine décision : lundi {stt['next'] + pd.Timedelta(days=1):%d/%m} à 00 h UTC (1 h / 2 h Paris)")
            if stt["regime"] and stt["top"]:
                L.append(f"  Démarrage : achète les {len(stt['top'])} du classement, {_eur(part / 5)} € chacune "
                         "(le reste en liquide s'il y en a moins de 5), puis révision chaque lundi.")
            elif s == "s4":
                L.append("  Démarrage : pas de saison des altcoins → rester en liquide jusqu'à ce que BTC > moyenne 200 j ET ETH/BTC > moyenne 100 j.")
            else:
                L.append("  Démarrage : BTC sous sa moyenne 200 j → rester en liquide jusqu'à ce qu'il repasse au-dessus.")
        if s == "s3":
            L.append("  Démarrage : rien à rattraper, on n'agit que sur les ➜ (journée de panique de la veille).")
        if not stt["pos"] and not stt["buy"]: L.append("  rien en cours ni à acheter aujourd'hui")
    if miss: L += ["", f"Sans données : {len(miss)} cryptos ({', '.join(list(miss)[:15])}{'…' if len(miss) > 15 else ''})."]
    return "\n".join(L)
