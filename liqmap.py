"""Onglet « Longs / Shorts » : où les positions futures ont été ouvertes (prix d'entrée) et où elles seraient liquidées.

ESTIMATION à partir des données publiques de Gate futures (personne ne publie les vraies positions par prix) :
- chaque pas de temps (5 min sur 24 h, 1 h sur 7 et 30 jours), la hausse des positions ouvertes (open interest, en
  nombre de cryptos) = positions ouvertes au prix de ce pas ; elles sont partagées entre longs et shorts selon les
  acheteurs / vendeurs agressifs du pas (lsr_taker = achats agressifs / ventes agressives) ;
- une baisse de l'open interest ferme la même part de toutes les positions suivies (on ne sait pas lesquelles) ;
- leviers supposés : 10× (40 %), 25× (30 %), 50× (20 %), 100× (10 %) ; prix de liquidation = entrée × (1 − 1/levier + 0,5 %)
  pour un long, × (1 + 1/levier − 0,5 %) pour un short (0,5 % = marge de maintien) ;
- une position est liquidée quand le plus bas (long) ou le plus haut (short) d'une bougie suivante atteint ce prix.
Les positions ouvertes AVANT la période ne sont pas comptées."""
import numpy as np
import pandas as pd

import data
from data import QUOTE, get_json

GATE = "https://api.gateio.ws/api/v4/futures/usdt"
LEV = {10: 0.40, 25: 0.30, 50: 0.20, 100: 0.10}
MMR = 0.005
PERIODS = {"24 h": (1, "5m"), "7 jours": (7, "1h"), "30 jours": (30, "1h")}
STEP_S = {"5m": 300, "1h": 3600}


def stats(sym, days, tf):
    """Stats Gate futures (open interest, acheteurs / vendeurs agressifs, prix de marque, liquidations) depuis `days` jours."""
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    rows, frm, end, st = [], int(start.timestamp()), int(pd.Timestamp.now(tz="UTC").timestamp()), STEP_S[tf]
    for _ in range(12):
        j, _s = get_json(GATE + "/contract_stats", dict(contract=f"{sym}_{QUOTE}", interval=tf, **{"from": frm}, limit=100), 15)
        if not isinstance(j, list) or not j: break
        rows += j
        last = max(int(x.get("time", 0)) for x in j)
        if last + st <= frm or last + st > end: break
        frm = last + st
    if not rows: return None
    g = pd.DataFrame(rows)
    if "time" not in g or "open_interest_usd" not in g: return None
    g.index = pd.to_datetime(pd.to_numeric(g.pop("time")), unit="s", utc=True)
    g = g[~g.index.duplicated()].sort_index().apply(pd.to_numeric, errors="coerce")
    return g[g.index >= start]


def simulate(g, cd, tf="1h"):
    """Positions estimées. g : stats Gate ; cd : bougies (plus haut / plus bas) au même pas de temps.
    Renvoie un DataFrame d'une ligne par paquet (côté, levier, entrée, liquidation, montant ouvert, montant encore ouvert)."""
    px = g.mark_price.where(g.mark_price > 0)
    oi = (g.open_interest_usd / px).to_numpy()                       # positions ouvertes en nombre de cryptos
    px = px.to_numpy()
    lt = g.lsr_taker.to_numpy() if "lsr_taker" in g else np.full(len(g), np.nan)
    f_long = np.where(np.isfinite(lt) & (lt > 0), lt / (1 + lt), 0.5)  # part des achats agressifs
    # stat à t = état à t ; la bougie qui va de t(i-1) à t(i) est celle qui OUVRE à t(i-1) : pas de regard vers le futur
    prev = g.index - pd.Timedelta(seconds=STEP_S[tf])
    hi = np.fmax(cd.high.reindex(prev).to_numpy(), px) if cd is not None else px
    lo = np.fmin(cd.low.reindex(prev).to_numpy(), px) if cd is not None else px
    levs, w = np.array(list(LEV)), np.array(list(LEV.values()))
    side, lev, ent, liq, op, cur = [], [], [], [], [], []
    for i in range(1, len(g)):
        if not (np.isfinite(oi[i]) and np.isfinite(oi[i - 1]) and np.isfinite(px[i])): continue
        if cur:                                                        # bougie i : liquidations des paquets déjà ouverts
            C, S, L = np.array(cur), np.array(side), np.array(liq)
            hit = ((S == 1) & (lo[i] <= L)) | ((S == -1) & (hi[i] >= L))
            C[hit] = 0.0
            d = oi[i] - oi[i - 1]
            if d < 0 and oi[i - 1] > 0: C *= max(0.0, 1 + d / oi[i - 1])   # fermetures : la même part partout
            cur = C.tolist()
        d = oi[i] - oi[i - 1]
        if d > 0:                                                      # nouvelles positions au prix du pas i
            for sd, part in ((1, f_long[i]), (-1, 1 - f_long[i])):
                for lv, wt in zip(levs, w):
                    usd = d * px[i] * part * wt
                    side.append(sd); lev.append(lv); ent.append(px[i]); op.append(usd); cur.append(usd)
                    liq.append(px[i] * (1 - 1 / lv + MMR) if sd == 1 else px[i] * (1 + 1 / lv - MMR))
    return pd.DataFrame({"côté": np.where(np.array(side) == 1, "long", "short"), "levier": lev, "entrée": ent,
                         "liquidation": liq, "ouvert $": op, "encore ouvert $": cur})


def nice_step(lo, hi, n=30):
    """Pas de prix « rond » (1, 2, 2,5, 5 × 10^k) pour environ n tranches entre lo et hi."""
    raw = max(hi - lo, abs(hi) * 1e-3) / n
    k = 10 ** np.floor(np.log10(raw))
    return float(min((m * k for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw)))


def buckets(P, col, step):
    """Montant encore ouvert par tranche de prix (col = « entrée » ou « liquidation ») : DataFrame prix bas, shorts $, longs $."""
    X = P[P["encore ouvert $"] > 0]
    if not len(X): return pd.DataFrame(columns=["prix", "short", "long"])
    b = np.round(np.floor(X[col] / step) * step, 10)
    T = X.assign(b=b).pivot_table(index="b", columns="côté", values="encore ouvert $", aggfunc="sum", fill_value=0.0)
    for c in ("short", "long"):
        if c not in T: T[c] = 0.0
    full = np.arange(T.index.min(), T.index.max() + step / 2, step)
    T = T.reindex(np.round(full, 10), fill_value=0.0) if len(full) <= 400 else T
    return T.rename_axis("prix").reset_index()[["prix", "short", "long"]]


def load(sym, period):
    """(positions estimées, stats Gate, prix actuel) pour la crypto sym sur la période ; lève une erreur lisible sinon."""
    days, tf = PERIODS[period]
    g = stats(sym, days, tf)
    if g is None or len(g) < 5:
        raise ValueError(f"pas de contrat futures {sym}_{QUOTE} sur Gate, ou Gate ne répond pas : vérifie le nom ou réessaie.")
    cd, price = data.candles(sym, tf, days * 1440 // data.TF_MIN[tf] + 10)
    if "mark_price" not in g or not (g.mark_price > 0).any():          # sans prix de marque : clôture de la bougie qui finit à t
        if cd is None: raise ValueError(f"pas de prix pour {sym} (ni prix de marque Gate, ni bougies)")
        g["mark_price"] = cd.close.reindex(g.index - pd.Timedelta(seconds=STEP_S[tf])).to_numpy()
    P = simulate(g, cd, tf)
    mk = g.mark_price[g.mark_price > 0]
    now = float(mk.iat[-1]) if len(mk) else price            # prix futures : la même échelle que les entrées et liquidations
    return P, g, now
