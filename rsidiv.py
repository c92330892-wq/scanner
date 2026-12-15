"""RSI 1 h sous 30 puis divergence haussière RSI en 15 min : test sur une liste de cryptos.

Signal 1 : une bougie 1 h clôture avec un RSI 14 < 30 (après être revenu ≥ 30 : un épisode). On surveille 48 h.
Entrée : divergence haussière en 15 min pendant l'épisode.
Les creux se lisent sur les CLÔTURES des bougies 15 min (comme le trader les trace).
- creux 1 : APRÈS la clôture 1 h sous 30 et PENDANT que le RSI 1 h est encore sous 30 (dernière heure clôturée), bougie
  15 min avec un RSI 15 min < 30, clôture plus basse que les 3 d'avant et pas plus basse que la suivante ;
- creux 2 : de 30 min à 4 h après, la clôture la plus basse depuis le creux 1, au plus 0,5 % au-dessus de celle du
  creux 1 (ou plus bas), avec un RSI 15 min d'au moins 3 points plus haut qu'au creux 1 ; entre les deux, le RSI 15 min ne dépasse pas 50 ;
- achat dès la clôture de la bougie du creux 2 (= ouverture de la suivante). Une entrée par épisode.
Sortie : objectif +2 / +3 / +4 / +5 % (ordre limite) ou stop −5 % (alarme puis vente au marché ; un gap sous le stop sort à
l'ouverture), sans limite de temps : on reste en position tant que ni l'un ni l'autre n'est touché. Dans une bougie, le stop
passe avant l'objectif. 0,1 % par ordre. Trades pas encore terminés à la fin des données : comptés à part (« en cours »).
Volume : plus gros volume 1 h pendant les heures à RSI < 30 (du signal jusqu'à l'achat), divisé par le volume 1 h moyen
des 7 jours avant le signal (connu avant l'achat).
Variantes (les mêmes règles, simulées séparément) :
- « tend » : on n'achète que si la dernière clôture journalière connue est au-dessus de sa moyenne 200 jours ;
- « creux » : stop 0,3 % sous le 2e creux au lieu de −5 %, mais toujours entre −1 % et −5 % du prix d'achat.
- objectifs courts (+1 / +1,5 / +2 / +3 %) avec des stops fixes −2 / −3 / −4 % (et −5 % de la base) ;
- stop suiveur : −1 % au départ, remonté à −0,5 %, 0 % ou +0,5 % dès que le prix touche +0,5 %.
- cassure de la droite de tendance baissière du RSI 15 min (voir DT), stop −5 % ou −3 %.
Comparaison en € pour 10 € risqués : la taille de position est choisie pour perdre 10 € au stop (frais compris)."""
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

import data
from setups import rsi

VERSION = 20
COST = 0.001
DAYS = 365
WIN = 48 * 4          # 48 h de surveillance après le signal 1 (bougies 15 min)
STOP = 0.05
MAIN = (0.02, 0.03, 0.04, 0.05)
SHORT = (0.01, 0.015, 0.02, 0.03)  # objectifs courts, testés avec des stops fixes plus serrés
TARGETS = tuple(sorted(set(MAIN + SHORT)))
PIV = 3               # creux 1 : clôture plus basse que les 3 d'avant (et pas plus basse que la suivante)
GAP = (2, 16)         # creux 2 : de 30 min (au plus tôt possible) à 4 h après le creux 1
TOL = 0.005           # creux 2 : clôture au plus 0,5 % au-dessus de celle du creux 1
RSI_ENTRE = 50        # entre les deux creux, le RSI 15 min ne dépasse pas 50
PROCHE = 35           # scan : RSI 1 h jusqu'à 35 = « proche » du signal
SCAN_DEFAULT = "QNT, LINK, ARB, PLUME, TAO, AVAX, AERO"
TOP_N = 500                 # scan : top 500 par capitalisation
TOP_OK = 300                # au-delà : règle grosse chute positive (301 à 500, 2 périodes) mais avec moins de recul
RSI_ECART = 3         # RSI 15 min au creux 2 : au moins 3 points au-dessus de celui du creux 1
RSI_C1 = 30           # RSI 15 min au creux 1 : en survente
MIN_N = 30
TZ = "Europe/Paris"
MARGE = 0.003         # stop « creux » : 0,3 % sous le 2e creux
STOP_MIN = 0.01
VARS = {"base": "stop −5 %, toutes tendances", "tend": "stop −5 %, au-dessus de la moyenne 200 j",
        "creux": "stop sous le 2e creux, toutes tendances", "tend+creux": "stop sous le 2e creux, au-dessus de la moyenne 200 j",
        "s2": "stop −2 %", "s3": "stop −3 %", "s4": "stop −4 %"}
SFIX = {"s2": 0.02, "s3": 0.03, "s4": 0.04}
# stop suiveur : −1 % au départ ; dès que le prix touche +0,5 %, le stop remonte (à partir de la bougie suivante)
TRAIL0, TRIG = 0.01, 0.005
TRAIL = {"tr-05": -0.005, "tr0": 0.0, "tr+05": 0.005}
VARS.update({k: f"stop −1 %, remonté à {v * 100:+g} % dès +0,5 %".replace("+0 %", "0 %").replace(".", ",") for k, v in TRAIL.items()})
# cassure de la droite de tendance baissière du RSI 15 min (droite tracée par 2 sommets du RSI, le 2e plus bas)
#  tracé « 1 » : plus haut RSI des 4 h avant le creux 1 → plus haut RSI entre les 2 creux
#  tracé « 2 » : plus haut RSI depuis le début de l'heure du signal 1 h (jusqu'au creux 1) → plus haut RSI entre les 2 creux
#  entrée « c » : achat à la clôture de la 1re bougie dont le RSI clôture au-dessus de la droite, au plus 4 h après le creux 2,
#                 annulé si le prix clôture sous le creux 2 avant ; « d » : achat au creux 2 seulement si son RSI est déjà au-dessus
DT = {f"dt{a}{b}{'' if sp == 0.05 else '-3'}": (a, b, sp) for sp in (0.05, 0.03) for a in (1, 2) for b in "cd"}
_DTL = {1: "droite des 2 derniers sommets", 2: "droite depuis le plus haut du signal",
        "c": "achat à la cassure (≤ 4 h après le creux 2)", "d": "achat au creux 2 seulement s'il est déjà au-dessus"}
VARS.update({k: f"{_DTL[a]}, {_DTL[b]}, stop −{sp * 100:.0f} %" for k, (a, b, sp) in DT.items()})
# sorties anticipées (achat au creux 2 comme la base) : « sx » = vendre au marché si, dans les 4 h après le creux 2, le prix
# clôture sous le creux 2 avant que le RSI 15 min casse sa droite (2 derniers sommets), ou si la droite n'est pas cassée en
# 4 h ; « tNN » = vendre au marché au bout de NN heures si ni l'objectif ni le stop n'est touché
EXITS = {f"{k}-{sp * 100:.0f}": (k, sp) for sp in (0.05, 0.03) for k in ("sx", "t12", "t24", "t48")}
VARS.update({k: ("sortie si la divergence échoue" if a == "sx" else f"limite de temps {a[1:]} h") + f", stop −{sp * 100:.0f} %"
             for k, (a, sp) in EXITS.items()})
# grosse chute avant le signal (règle définie APRÈS avoir vu le top 200 du 14/12/26 : à confirmer sur la période de
# contrôle et sur les cryptos 201 à 300, jamais sur les données qui l'ont fait naître) ; objectifs plus grands en plus
CHUTE = 20
BIG = (0.08, 0.10)
SLIP = 0.002          # test de robustesse : écart achat / vente en plus des frais, à chaque ordre
VARS["ch20"] = f"chute d'au moins {CHUTE} % en 24 h avant le creux 2, stop −5 %"
NO_TRADE = ("BTC", "ETH")      # pas tradées (choix du trader) ; BTC sert seulement de référence de marché
TOP_TEST = 200
DEFAULT = "AVAX, AERO, PLUME, UNI, TAO, NEAR, FET, ARB, ZEC, XRP, LTC, LINK, QNT"


def _net(px, E):
    return (px * (1 - COST) / (E * (1 + COST)) - 1) * 100


def _k(t):
    """Nom de colonne d'un objectif : 0.015 → « 1.5 », 0.02 → « 2 »."""
    return f"{t * 100:g}"


def _p(t):
    return f"{t * 100:g}".replace(".", ",")


def _stop(E, p2, var):
    """Prix du stop : −5 % fixe, stop fixe plus serré (s2/s3/s4), ou 0,3 % sous le 2e creux borné entre −1 % et −5 %."""
    if var in SFIX: return E * (1 - SFIX[var])
    if var in DT: return E * (1 - DT[var][2])
    if var in EXITS: return E * (1 - EXITS[var][1])
    if var in TRAIL: return E * (1 - TRAIL0)
    if "creux" not in var: return E * (1 - STOP)
    return min(max(p2 * (1 - MARGE), E * (1 - STOP)), E * (1 - STOP_MIN))


def _trade(o, h, l, f, E, S=None, S1=None, ex=None, tg=TARGETS):
    """Pour chaque objectif : (résultat net %, motif, bougie de sortie), ou None si ni objectif ni stop touché (en cours).
    Achat à l'ouverture E de la bougie f, sans limite de temps.
    S1 (stop suiveur) : dès qu'une bougie touche E × (1 + TRIG), le stop passe à S1 à partir de la bougie SUIVANTE
    (dans une même bougie on ne sait pas si le haut est venu avant le bas : cas le plus défavorable).
    ex = (bougie, motif) : vente au marché à l'OUVERTURE de cette bougie si ni le stop ni l'objectif n'a été touché avant."""
    if S is None: S = E * (1 - STOP)
    oo, hh, ll = o[f:], h[f:], l[f:]
    js = np.flatnonzero(ll <= S)
    js = js[0] if len(js) else -1
    ms = "stop"
    if S1 is not None:
        jg = np.flatnonzero(hh >= E * (1 + TRIG))
        if len(jg) and (js < 0 or jg[0] < js):            # +0,5 % touché avant le stop de départ
            j1 = np.flatnonzero(ll[jg[0] + 1:] <= S1)
            if len(j1): js, S, ms = jg[0] + 1 + j1[0], S1, "stop suiveur"
            else: js = -1
    xr = ex[0] - f if ex is not None and ex[0] < len(o) else -1      # sortie forcée (relative), -1 = pas (encore) connue
    out = {}
    for t in tg:
        T = E * (1 + t)
        jt = np.flatnonzero(hh >= T)
        jt = jt[0] if len(jt) else -1
        if xr > 0 and (js < 0 or xr <= js) and (jt < 0 or xr <= jt):
            out[t] = (_net(oo[xr], E), ex[1], f + xr)
        elif js >= 0 and (jt < 0 or js <= jt):
            out[t] = (_net(S if js == 0 else min(oo[js], S), E), ms, f + js)
        elif jt >= 0:
            out[t] = (_net(T if jt == 0 else max(oo[jt], T), E), "objectif", f + jt)
        else:
            out[t] = None
    return out


def _btc_ref(days, decal=0):
    """BTC comme référence de marché : clôtures 15 min (index = ouverture) et RSI 1 h (index = clôture de l'heure), ou None."""
    try:
        df, _ = data.candles("BTC", "15m", (days + decal + 5) * 96, fetchers=(data.candles_binance, data.candles_gate, data.candles_okx))
    except Exception:
        return None
    if df is None or len(df) < 96 * 2: return None
    df = df[~df.index.duplicated()]
    H = df.groupby(df.index.floor("h")).agg(c=("close", "last"), n=("close", "size"))
    H = H[H.n == 4]
    return dict(c=df.close, r1=pd.Series(rsi(H.c).to_numpy(), index=H.index + pd.Timedelta(hours=1)))


def _coin(sym, days, decal=0, btc=None, tf=15):
    """tf : unité des bougies de la divergence (15 ou 30 min) ; les achats et ventes se suivent toujours en 15 min.
    decal : nombre de jours retirés à la fin (0 = les 12 derniers mois ; 365 = les 12 mois d'avant, période de contrôle).
    Les trades ouverts avant la fin de la période vont jusqu'à leur sortie réelle."""
    fx = (data.candles_binance, data.candles_gate, data.candles_okx)
    df, _ = data.candles(sym, "15m", (days + decal + 5) * 96, fetchers=fx)
    if df is None: raise ValueError("aucune bougie 15 min reçue (Binance, Gate et OKX injoignables ou limite de requêtes)")
    if len(df) < 96 * 10: raise ValueError(f"seulement {len(df) / 96:.0f} jours de bougies 15 min")
    df = df[~df.index.duplicated()]
    d15 = df                                             # bougies 15 min : suivi des trades (stop, objectifs)
    if tf != 15:                                         # bougies de la divergence : 30 min complètes (2 bougies 15 min)
        df = df.groupby(df.index.floor(f"{tf}min")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                                         close=("close", "last"), volume=("volume", "sum"), nb=("close", "size"))
        df = df[df.nb == tf // 15].drop(columns="nb")
    B = pd.Timedelta(minutes=tf)                         # durée d'une bougie de décision
    NB = 60 // tf                                        # bougies par heure
    win, gap = 48 * NB, (2, 4 * NB)                      # 48 h de surveillance ; creux 2 de 2 bougies à 4 h après le creux 1
    Ti = d15.index
    To, Th, Tl = (d15[k].to_numpy() for k in ("open", "high", "low"))
    idx = df.index

    def tb(i):
        """Bougie 15 min qui ouvre en même temps que la bougie de décision i (au-delà des données : hors tableau)."""
        return int(Ti.searchsorted(idx[i])) if i < len(idx) else len(Ti) + (i - len(idx))
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    r15 = rsi(df.close).to_numpy()
    # RSI 1 h sur des heures complètes (4 bougies de 15 min), connu à la clôture de l'heure
    g = idx.floor("h")
    H = df.groupby(g).agg(c=("close", "last"), n=("close", "size"), v=("volume", "sum"))
    H = H[H.n == NB]
    # volume 1 h moyen des 7 jours (168 h complètes) AVANT chaque heure
    vbase = H.v.rolling(168, min_periods=120).mean().shift(1).to_numpy()
    hv = H.v.to_numpy()
    r1 = rsi(H.c)
    known = H.index + pd.Timedelta(hours=1)                 # heure de clôture
    # épisodes : 1re clôture 1 h < 30 après une clôture ≥ 30
    below = (r1 < 30).to_numpy()
    prev = np.r_[False, below[:-1]]
    st = below & ~prev
    starts, sbase = known[st], vbase[st]
    # numéro de l'épisode en cours (période continue de clôtures 1 h < 30), CONNU à la clôture de chaque bougie 15 min ;
    # -1 quand le dernier RSI 1 h clôturé est ≥ 30
    ar = np.arange(len(below))
    run = np.where(below, np.maximum.accumulate(np.where(st, ar, -1)), -1)
    run15 = pd.Series(run, index=known).reindex(idx + B, method="ffill").fillna(-1).to_numpy().astype(int)
    sid = ar[st]                                          # numéro d'épisode de chaque signal
    r1c = pd.Series(r1.to_numpy(), index=known)

    def _r1_at(t):
        """Dernier RSI 1 h clôturé à la clôture de la bougie 15 min qui ouvre à t."""
        j = known.searchsorted(t + B, side="right") - 1
        return r1c.iat[j] if j >= 0 else np.nan
    # minimum du RSI 1 h connu jusqu'à chaque instant (pour « plus c'est bas, mieux c'est »)
    r1v = r1.to_numpy()
    # creux 1 possibles (clôtures) : RSI 15 min < 30, clôture plus basse que les 3 d'avant, la suivante pas plus basse
    n = len(c)
    c1 = np.zeros(n, bool)
    for j in range(PIV, n - 1):
        c1[j] = r15[j] < RSI_C1 and c[j] < c[j - PIV:j].min() and c[j] <= c[j + 1] and run15[j] >= 0
    _dv = {}

    def div_at(i, lo, rid):
        """Creux 1 de la divergence dont la bougie i est le creux 2 (connu à la clôture de i), ou -1.
        Le creux 1 doit commencer APRÈS la clôture 1 h sous 30 (bougie ≥ lo), et le RSI 1 h doit être ENCORE sous 30 à sa
        clôture (même épisode rid, sans être repassé au-dessus de 30) : d'abord le RSI 1 h, ensuite le 15 min.
        i doit être la clôture la plus basse depuis le creux 1 (bougies entre les deux), au plus 0,5 % au-dessus de celle du
        creux 1, avec un RSI plus haut ; entre les deux, le RSI 15 min ne dépasse pas 50.
        S'il y a plusieurs creux 1 possibles, on garde celui au RSI le plus bas."""
        if (i, lo) in _dv: return _dv[i, lo]
        best, m, rm = -1, np.inf, -np.inf                    # m, rm : clôture min et RSI max des bougies entre j et i
        for j in range(i - 1, max(i - gap[1], lo, 0) - 1, -1):
            if j <= i - gap[0] and c1[j] and run15[j] == rid and c[i] < m and c[i] <= c[j] * (1 + TOL) and r15[i] >= r15[j] + RSI_ECART \
                    and (best < 0 or r15[j] < r15[best]):
                best = j
            m, rm = min(m, c[j]), max(rm, r15[j])
            if m <= c[i] or rm > RSI_ENTRE: break            # plus bas entre les deux, ou RSI parti au-dessus de 50
        _dv[i, lo] = best
        return best
    def droite(p1, p2, k0, mode):
        """Droite de tendance baissière du RSI 15 min, connue à la clôture du creux 2 : fonction q -> valeur, ou None
        si le 2e sommet n'est pas plus bas que le 1er (pas de tendance baissière)."""
        a0 = max(p1 - gap[1], 0) if mode == 1 else max(k0 - NB, 0)
        if a0 >= p1 or p2 - p1 < 2 or np.isnan(r15[a0:p1]).all() or np.isnan(r15[p1 + 1:p2]).all(): return None
        pa = a0 + int(np.nanargmax(r15[a0:p1]))
        pb = p1 + 1 + int(np.nanargmax(r15[p1 + 1:p2]))
        ra, rb = r15[pa], r15[pb]
        if not (np.isfinite(ra) and np.isfinite(rb) and rb < ra): return None
        return lambda q: ra + (rb - ra) * (q - pa) / (pb - pa)

    def cassure(p1, p2, k0, mode, how):
        """Bougie de la cassure (RSI 15 min qui clôture au-dessus de la droite), -1 si pas de cassure, None si pas de droite."""
        ln = droite(p1, p2, k0, mode)
        if ln is None: return None
        if how == "d": return p2 if r15[p2] > ln(p2) else -1
        for q in range(p2, min(p2 + gap[1], n - 1) + 1):
            if q > p2 and c[q] < c[p2]: return -1         # le prix clôture sous le creux 2 : divergence cassée
            if r15[q] > ln(q): return q
        return -2 if p2 + gap[1] > n - 1 else -1          # -2 : fin des données avant la fin des 4 h (on ne sait pas encore)

    def sortie(p1, p2, k0):
        """Sortie anticipée d'un achat au creux 2 : (bougie dont l'OUVERTURE sert de vente, motif) ou None.
        Dans les 4 h après le creux 2 : clôture sous le creux 2 avant la cassure de la droite du RSI 15 min (2 derniers sommets)
        → vente à l'ouverture suivante ; droite pas cassée au bout de 4 h → vente à l'ouverture suivante.
        Sans droite baissière : seulement la règle « clôture sous le creux 2 dans les 4 h »."""
        ln = droite(p1, p2, k0, 1)
        if ln is not None and r15[p2] > ln(p2): return None              # déjà cassée au creux 2
        for q in range(p2 + 1, min(p2 + gap[1], n - 1) + 1):
            if ln is not None and r15[q] > ln(q): return None           # cassure : on garde la position
            if c[q] < c[p2]: return (q + 1, "sortie anticipée")
        if ln is not None and p2 + gap[1] <= n - 1: return (p2 + gap[1] + 1, "sortie anticipée")
        return None if p2 + gap[1] <= n - 1 else (n + 1, "sortie anticipée")   # (fin des données : pas encore connue)

    def ctx_btc(p2):
        """À la clôture du creux 2 : (variation 24 h de la crypto − celle de BTC, en points de %, BTC sous 30 en RSI 1 h ?)."""
        if btc is None: return np.nan, np.nan
        t = idx[p2]; t24 = t - pd.Timedelta(hours=24)
        j0 = idx.searchsorted(t24, side="right") - 1
        tb_ = t + B - pd.Timedelta(minutes=15)                            # bougie BTC 15 min qui clôture avec le creux 2
        bc = btc["c"]; jb, jb0 = bc.index.searchsorted(tb_, side="right") - 1, bc.index.searchsorted(tb_ - pd.Timedelta(hours=24), side="right") - 1
        vs = np.nan
        if j0 >= 0 and jb0 >= 0 and idx[j0] >= t24 - pd.Timedelta(hours=1) and bc.index[jb] >= t - pd.Timedelta(hours=1) \
                and bc.index[jb0] >= t24 - pd.Timedelta(hours=1):
            vs = ((c[p2] / c[j0]) - (bc.iat[jb] / bc.iat[jb0])) * 100
        rr = btc["r1"]; tc = t + B
        j = rr.index.searchsorted(tc, side="right") - 1                 # dernière heure BTC clôturée à la clôture du creux 2
        b30 = bool(rr.iat[j] < 30) if j >= 0 and rr.index[j] >= tc - pd.Timedelta(hours=2) and np.isfinite(rr.iat[j]) else np.nan
        return vs, b30

    def chute(p2):
        """Chute avant le signal, connue à la clôture du creux 2 : (% entre le plus haut des 24 h d'avant et la clôture du
        creux 2, heures entre ce plus haut et la clôture du creux 2)."""
        a = idx.searchsorted(idx[p2] - pd.Timedelta(hours=24))
        k = a + int(np.argmax(h[a:p2 + 1]))
        return (c[p2] / h[k] - 1) * 100, (idx[p2] + B - idx[k]).total_seconds() / 3600

    def rebond(f, E):
        """Après l'achat (pour comprendre, pas pour décider) : plus haut atteint avant que le stop −5 % soit touché, dans les
        48 h, en %, et heures pour l'atteindre. La bougie qui touche le stop est exclue (son haut a pu venir après)."""
        end = Ti.searchsorted(Ti[f] + pd.Timedelta(hours=48))      # f : bougie 15 min de l'achat
        js = np.flatnonzero(Tl[f:end] <= E * (1 - STOP))
        if not len(js) and Ti[-1] + pd.Timedelta(minutes=15) < Ti[f] + pd.Timedelta(hours=48):
            return np.nan, np.nan                                         # fin des données : pas encore connu
        hh = Th[f:f + (js[0] if len(js) else end - f)]
        if not len(hh): return 0.0, 0.0
        km = int(np.argmax(hh))
        return (hh[km] / E - 1) * 100, (Ti[f + km] + pd.Timedelta(minutes=15) - Ti[f]).total_seconds() / 3600

    # tendance de fond : clôture journalière > moyenne 200 j, connue à la clôture du jour (index = ouverture)
    try:
        dd, _ = data.candles(sym, "1d", days + decal + 260, fetchers=fx)
    except Exception:
        dd = None
    if dd is not None and len(dd):
        dd = dd[~dd.index.duplicated()]
        sma = dd.close.rolling(200).mean()
        upd = (dd.close > sma).to_numpy()
        kd = dd.index + pd.Timedelta(days=1)
        sma_ok = bool(np.isfinite(sma.iat[-1]))           # scan : moyenne 200 j connue (sinon moins de 200 jours d'historique)
    else:
        upd, kd, sma_ok = np.zeros(0, bool), pd.DatetimeIndex([], tz="UTC"), False

    def up_at(t):
        j = kd.searchsorted(t, side="right") - 1
        return bool(j >= 0 and upd[j])

    rows, live = [], []
    for var in VARS:
        t_end = idx[-1] - pd.Timedelta(days=decal)
        t_start = t_end - pd.Timedelta(days=days)
        busy_until = -1
        for t0, vb, rid in zip(starts, sbase, sid):
            if t0 < t_start or t0 > t_end: continue
            k0 = idx.searchsorted(t0)                           # 1re bougie 15 min après la clôture de l'heure du signal
            kend = min(k0 + win, n)
            done = False
            # creux 2 : bougies clôturées après la clôture de l'heure du signal (k0 - 1 clôture à t0), dans les 48 h
            for p2 in range(max(k0 - 1, 1), kend - 1 if kend < n else n):
                if p2 + 1 <= busy_until: continue                # déjà en position sur cette crypto (au plus tard f = p2 + 1)
                if not np.isfinite(r15[p2]): continue
                p1 = div_at(p2, k0, rid)
                if p1 < 0: continue
                f = p2 + 1                                        # achat à l'ouverture qui suit la clôture du creux 2
                cb = None
                if var == "ch20" and not chute(p2)[0] <= -CHUTE: continue   # seulement après une grosse chute (connue au creux 2)
                if var in DT:                                     # attendre la cassure de la droite du RSI 15 min
                    cb = cassure(p1, p2, k0, *DT[var][:2])
                    if cb is None or cb < 0: continue
                    f = cb + 1
                tconf = idx[p2] + B                               # clôture de la bougie du creux 2
                if "tend" in var and not up_at(tconf): continue
                m = (known >= t0) & (known <= tconf)
                rmin = np.nanmin(r1v[m]) if m.any() else np.nan
                mb = m & below
                vol = hv[mb].max() / vb if mb.any() and vb > 0 else np.nan
                info = dict(crypto=sym, signal=t0, creux1=idx[p1], prix1=c[p1], rsi1=r15[p1], creux2=idx[p2], prix2=c[p2], bas2=l[p2], rsi2=r15[p2],
                            rsi1h_min=rmin, rsi1h_sig=r1v[rid], rsi1h_c1=_r1_at(idx[p1]),
                            vol=vol, var=var, tend=up_at(tconf))
                if cb is not None: info.update(cassure=idx[cb], rsi_cas=r15[cb])
                info["vs_btc"], info["btc30"] = ctx_btc(p2)
                info["chute"], info["dchute"] = chute(p2)
                if var in ("base", "s3"):                         # pour l'analyse : cette divergence a-t-elle cassé la droite ?
                    for md in (1, 2):
                        q = cassure(p1, p2, k0, md, "c")
                        info[f"cas{md}"] = ("pas de droite baissière" if q is None else "cassure" if q >= 0
                                             else "pas de cassure" if q == -1 else "pas encore")
                if f >= n:
                    live.append(dict(info, état="divergence confirmée : acheter à l'ouverture", prix=c[-1])); done = True; break
                ft = tb(f)                                        # la même ouverture, en bougies 15 min (suivi du trade)
                E = To[ft]
                S = _stop(E, l[p2], var)
                exf = None
                if var in EXITS:
                    a_ = EXITS[var][0]
                    if a_ == "sx":
                        exf = sortie(p1, p2, k0)
                        if exf is not None: exf = (tb(exf[0]), exf[1])   # ouverture de la bougie de décision = bougie 15 min
                    else:                                         # 1re bougie qui ouvre NN h (ou plus) après l'achat
                        exf = (int(Ti.searchsorted(Ti[ft] + pd.Timedelta(hours=int(a_[1:])))), "limite de temps")
                X = _trade(To, Th, Tl, ft, E, S, E * (1 + TRAIL[var]) if var in TRAIL else None, exf,
                           TARGETS + BIG if var == "ch20" else TARGETS)
                risk = -_net(S, E)                            # perte nette au stop, en %
                r = dict(info, t=idx[f], E=E, S=S, risque=risk)
                if var == "base": r["reb"], r["treb"] = rebond(ft, E)
                for t, x in X.items():
                    k = _k(t)
                    # durée en heures, de l'ouverture de l'achat à la clôture de la bougie de sortie (heures réelles)
                    r[f"r{k}"], r[f"m{k}"], r[f"d{k}"] = ((x[0], x[1], (Ti[x[2]] - Ti[ft]).total_seconds() / 3600
                                                           + (0 if x[1] in ("sortie anticipée", "limite de temps") else 0.25)) if x
                                                          else (np.nan, "en cours", np.nan))
                    r[f"e{k}"] = r[f"r{k}"] / risk * 10            # € pour 10 € risqués
                    if x:
                        r[f"z{k}"] = Ti[x[2]]                     # heure (ouverture) de la bougie de sortie
                        # plus haut atteint AVANT la sortie : bougie de sortie exclue si c'est un stop (son haut peut venir après)
                        hx = Th[ft:x[2] + 1] if x[1] == "objectif" or x[2] == ft else Th[ft:x[2]]
                        r[f"x{k}"] = (hx.max() / E - 1) * 100
                rows.append(r)
                if any(x is None for x in X.values()):
                    live.append(dict(info, état="en cours", t=idx[f], E=E, S=S)); busy_until = n
                else:
                    # bougie de décision qui contient la dernière sortie (bougie 15 min) : pas de nouvel achat avant la suivante
                    busy_until = int(idx.searchsorted(Ti[max(x[2] for x in X.values())], side="right")) - 1
                done = True
                break
            if not done and kend >= n:
                mb = (known >= t0) & below
                live.append(dict(crypto=sym, signal=t0, état=f"RSI 1 h < 30 : surveiller une divergence {tf} min",
                                 rsi1h_min=np.nanmin(r1v[known >= t0]), fin=t0 + pd.Timedelta(hours=48),
                                 vol=hv[mb].max() / vb if vb > 0 else np.nan, var=var, tend=up_at(idx[-1] + B)))
    # RSI 1 h pour les schémas : sur chaque bougie 15 min, le dernier RSI 1 h CONNU (heure clôturée) à son ouverture
    r1k = pd.Series(r1v, index=known).reindex(idx, method="ffill").to_numpy()
    # ÉTAT ACTUEL (pour le scan en direct) : où en est la crypto dans la méthode, à la clôture de la dernière bougie 15 min
    now = idx[-1] + B
    # RSI 1 h de l'heure en cours (pas finie) : comme TradingView l'affiche en direct, à titre indicatif
    hc = H.c
    if idx[-1].floor("h") not in H.index:
        hc = pd.concat([hc, pd.Series([c[-1]], index=[idx[-1].floor("h")])])
    r1_live = rsi(hc).iat[-1]
    stt = dict(crypto=sym, maj=now, prix=c[-1], rsi15=r15[-1], rsi1h=r1v[-1], rsi1h_t=known[-1], rsi1h_live=r1_live,
               tend=up_at(now) if sma_ok else None)
    ch_now = chute(n - 1)[0]

    def etat(vv):
        """État du scan pour la version vv du test (« base » : la méthode ; « ch20 » : la règle grosse chute, qui garde
        ses propres signaux consommés : une divergence sans grosse chute ne la consomme pas)."""
        st_ = {}
        # signaux encore valables (passage sous 30 il y a moins de 48 h) : comme dans le test, chacun garde ses creux 1 même si un
        # nouveau passage sous 30 arrive ensuite ; la divergence peut se finir après que le RSI 1 h est remonté au-dessus de 30
        acts = [r_ for r_ in sid if n <= idx.searchsorted(known[r_]) + win]   # même fenêtre de 48 h (WIN bougies) que le test
        rid = sid[-1] if len(sid) else -1
        t0 = known[rid] if rid >= 0 else None
        actif = bool(acts)
        sous30 = run15[n - 1] >= 0
        att, p1, used, used_r = [], -1, [], []
        done_sig = {r["signal"]: r["creux2"] for r in rows if r["var"] == vv}         # signal -> creux 2 de l'achat du test
        # trade du test encore ouvert (un des objectifs pas encore atteint, ni le stop) : le test ne rachète pas tant qu'il est ouvert
        ouvert = [r for r in rows if r["var"] == vv and any(r.get(f"m{_k(t)}") == "en cours" for t in TARGETS)]
        if actif:
            fin = t0 + pd.Timedelta(hours=48)
            st_.update(signal=t0, fin=fin)
            for r_ in acts:                                          # du plus ancien au plus récent, comme le test
                k0 = idx.searchsorted(known[r_])
                # comme dans le test, un signal ne donne qu'UN achat : s'il a déjà donné un achat (version de base), il est consommé
                if known[r_] in done_sig:
                    used.append(done_sig[known[r_]]); used_r.append(r_); continue
                q = div_at(n - 1, k0, r_)
                if q >= 0 and p1 < 0 and (vv != "ch20" or ch_now <= -CHUTE): p1 = q   # grosse chute : seulement si chute ≥ 20 %
                # creux 1 encore utilisables (si la prochaine bougie est encore dans les 48 h) : même épisode, ≤ 4 h avant la
                # prochaine bougie, RSI 15 min ≤ 50 depuis ; la divergence viendra d'une clôture sous le plus bas des clôtures
                # depuis le creux 1 (et au plus +0,5 % du creux 1)
                if n + 1 > k0 + win: continue
                for j in range(max(k0, n - gap[1]), n - 1):
                    if not (c1[j] and run15[j] == r_): continue
                    if r15[j + 1:].max() > RSI_ENTRE: continue
                    att.append((r15[j], j, min(c[j + 1:].min(), c[j] * (1 + TOL))))
            free = [r_ for r_ in acts if r_ not in used_r]
            actif = bool(free)                                       # reste-t-il un signal pas encore consommé ?
            if free:                                                 # le signal affiché : le plus récent pas encore consommé
                t0 = known[free[-1]]; fin = t0 + pd.Timedelta(hours=48); st_.update(signal=t0, fin=fin)
            sous30 = sous30 and run15[n - 1] in free                 # creux 1 possible seulement dans un signal pas consommé
        if actif and p1 >= 0:
            st_.update(code=1, creux1=idx[p1], prix1=c[p1], rsi1=r15[p1], creux2=idx[n - 1], prix2=c[n - 1], rsi2=r15[n - 1], bas2=l[n - 1],
                       état=f"🟢 DIVERGENCE CONFIRMÉE : acheter maintenant (ouverture de la bougie de {now.tz_convert(TZ):%H:%M}) · "
                            f"creux 1 {idx[p1].tz_convert(TZ):%H:%M} clôture {c[p1]:.6g} (RSI 15 min {r15[p1]:.0f}) → "
                            f"creux 2 {idx[n - 1].tz_convert(TZ):%H:%M} clôture {c[n - 1]:.6g} (RSI 15 min {r15[n - 1]:.0f})"
                            + (f" · ⚠️ le test était encore en position (achat du {ouvert[-1]['t'].tz_convert(TZ):%d/%m %H:%M}, un objectif "
                               "pas encore atteint) : il n'aurait pas racheté" if ouvert else ""))
        elif actif and att:
            # plusieurs creux 1 possibles : chacun a ses conditions ; l'alarme prend le seuil de prix le plus haut
            opts = sorted((dict(creux1=idx[j], prix1=c[j], rsi1=r_, lim=lim, rsi_min=r_ + RSI_ECART, avant=idx[j] + B * gap[1])
                           for r_, j, lim in att), key=lambda d: d["creux1"])
            txt = " ; ".join(f"creux 1 à {d['creux1'].tz_convert(TZ):%H:%M} (clôture {d['prix1']:.6g}, RSI 15 min {d['rsi1']:.0f}) → "
                             f"clôture SOUS {d['lim']:.6g} avec un RSI 15 min ≥ {d['rsi_min']:.0f}, avant la clôture de "
                             f"{(d['avant'] + B).tz_convert(TZ):%H:%M}" for d in opts)
            st_.update(code=2, opts=opts, lim=max(d["lim"] for d in opts), rsi_min=min(d["rsi_min"] for d in opts),
                       avant=max(d["avant"] for d in opts),
                       état=f"🟡 {'creux 1 formé' if len(opts) == 1 else f'{len(opts)} creux 1 formés'} : divergence si une bougie 15 min "
                            f"remplit {'ces conditions' if len(opts) == 1 else 'les conditions de l’un d’eux'}, sans RSI 15 min > {RSI_ENTRE} "
                            f"d'ici là · {txt}")
        elif actif and sous30 and r15[n - 1] < RSI_C1 and c[n - 1] < c[n - 1 - PIV:n - 1].min():
            st_.update(code=3, état=f"🟠 RSI 1 h sous 30 et creux 1 en formation (clôture {c[n - 1]:.6g}, RSI 15 min {r15[n - 1]:.0f}) : "
                                    "confirmé si la prochaine clôture 15 min n'est pas plus basse")
        elif actif and sous30:
            st_.update(code=3, état=f"🟠 RSI 1 h sous 30 depuis le {t0.tz_convert(TZ):%d/%m %H:%M} : attendre un creux 15 min avec un RSI 15 min < 30 "
                                    f"(RSI 15 min actuel {r15[n - 1]:.0f}) · signal valable jusqu'au {fin.tz_convert(TZ):%d/%m %H:%M}")
        elif used:
            st_.update(code=4, état=f"⚪ divergence déjà donnée pour ce signal (achat à {(used[-1] + B).tz_convert(TZ):%d/%m %H:%M}) : "
                                    "un seul achat par signal, attendre un nouveau passage du RSI 1 h sous 30")
        elif sous30:
            st_.update(code=4, état=f"⚪ RSI 1 h toujours sous 30, mais signal de plus de 48 h (depuis le {t0.tz_convert(TZ):%d/%m %H:%M}) : "
                                    "attendre que le RSI 1 h repasse au-dessus de 30 puis un nouveau passage sous 30")
        else:
            prox = min(r1v[-1], r1_live) if np.isfinite(r1_live) else r1v[-1]
            if prox < 30:
                st_.update(code=4, état=f"⚪ PROCHE : RSI 1 h de l'heure en cours à {r1_live:.1f} (sous 30, pas encore clôturé) : "
                                        f"signal si l'heure clôture sous 30 à {(idx[-1].floor('h') + pd.Timedelta(hours=1)).tz_convert(TZ):%H:%M}")
            elif prox <= PROCHE:
                st_.update(code=4, état=f"⚪ PROCHE : RSI 1 h à {r1v[-1]:.1f} (en cours {r1_live:.1f}) : signal sous 30")
            else:
                st_.update(code=5, état=f"— rien : RSI 1 h à {r1v[-1]:.1f}")
        return st_

    stt.update(etat("base"))
    e20 = etat("ch20")
    stt.update(code20=e20["code"], état20=e20["état"], lim20=e20.get("lim", np.nan), rsi_min20=e20.get("rsi_min", np.nan))
    stt["proche"] = min(r1v[-1], r1_live) if np.isfinite(r1_live) else r1v[-1]
    stt["chute"] = ch_now                   # du plus haut des 24 h à la dernière clôture (règle grosse chute : ≤ −CHUTE)
    a24 = idx.searchsorted(idx[n - 1] - pd.Timedelta(hours=24))
    stt["haut24"] = h[a24:n].max()           # plus haut des 24 h : la règle demande une clôture du creux 2 ≤ 80 % de ce prix
    return (pd.DataFrame(rows), live, (idx[-1] - idx[0]).days, df[["open", "high", "low", "close"]].assign(rsi=r15, rsi1h=r1k), stt)


def top(n=TOP_N):
    """Les n plus grosses cryptos par capitalisation (CoinGecko, repli CoinPaprika, puis top n par volume Binance/OKX),
    sans BTC ni ETH (pas tradées). Sans stablecoins, tokens emballés ni actions tokenisées. Renvoie (liste, source)."""
    k = n + len(NO_TRADE)
    try:
        M, src = data.market_caps(k)
        L, lab = list(dict.fromkeys(M.crypto)), f"capitalisation ({src})"
    except Exception:
        U = data.universe(k)
        L, lab = list(dict.fromkeys(U.crypto)), f"volume 24 h ({U.source.iat[0]}) : capitalisation indisponible"
    L = [x for x in L if x not in NO_TRADE][:n]
    return L, f"top {n} par {lab}, sans {' ni '.join(NO_TRADE)}"


def scan(syms, workers=8, progress=None):
    """État actuel de chaque crypto dans la méthode (10 jours de bougies 15 min suffisent). Renvoie (états triés, sans données)."""
    out, miss = [], [f"{s} (pas tradée)" for s in syms if s in NO_TRADE]
    syms = [s for s in syms if s not in NO_TRADE]
    with ThreadPoolExecutor(workers) as pool:
        futs = [(s, pool.submit(_coin, s, 10)) for s in syms]
        for i, (s, fu) in enumerate(futs):
            try:
                out.append(fu.result()[4])
            except Exception as e:
                miss.append(f"{s} ({str(e)[:100] or type(e).__name__})")
            if progress: progress((i + 1) / len(futs), f"{i + 1}/{len(futs)} cryptos lues")
    S = pd.DataFrame(out)
    if len(S): S = S.sort_values(["code", "proche"]).reset_index(drop=True)
    return S, miss


def losers(T, n=10):
    """Trades perdants tirés au hasard dans la version de base (stop −5 %, objectif +2 %) ; tirage fixe."""
    P = T[(T["var"] == "base") & (T["m2"] == "stop")] if len(T) else T
    return P.sample(min(n, len(P)), random_state=1).sort_values("t") if len(P) else P


def exit_time(r):
    """Ouverture de la bougie 15 min où le stop est touché (objectif +2 %) : heure réelle, même s'il manque des bougies."""
    return r.z2


def run(syms, days=DAYS, progress=None, workers=6, decal=0, tf=15):
    """tf : bougies de la divergence (15 ou 30 min). Renvoie (trades, à surveiller, cryptos sans données, historique en jours, schémas des perdants tirés au hasard)."""
    parts, live, miss, hist, done, dfs = [], [], [], {}, 0, {}
    miss += [f"{s} (pas tradée : BTC sert seulement de référence de marché)" if s == "BTC" else f"{s} (pas tradée)"
             for s in syms if s in NO_TRADE]
    syms = [s for s in syms if s not in NO_TRADE]
    btc = _btc_ref(days, decal)
    if btc is None: miss.append("BTC (référence de marché indisponible : pas de contexte BTC)")
    with ThreadPoolExecutor(workers) as pool:
        futs = [(s, pool.submit(_coin, s, days, decal, btc, tf)) for s in syms]
        for s, fu in futs:
            try:
                out = fu.result()
            except Exception as e:                            # raison affichée dans le rapport
                out = None
                miss.append(f"{s} ({str(e)[:100] or type(e).__name__})")
            if out is None:
                pass
            else:
                if len(out[0]): parts.append(out[0])
                live += out[1]; hist[s] = out[2]; dfs[s] = out[3].astype("float32")   # mémoire : 100 cryptos × 1 an
            done += 1
            if progress: progress(done, len(futs))
    T = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if decal: live = []                                   # période passée : rien « à faire aujourd'hui »
    if len(T):
        mid = T.t.min() + (T.t.max() - T.t.min()) / 2
        T["période"] = np.where(T.t < mid, "A", "B")
    # bougies (de la divergence) autour des perdants tirés au hasard (pour les schémas) : du creux 1 − 4 h à la sortie + 2 h
    ex = {}
    for i, r in enumerate(losers(T).itertuples(), 1):
        d = dfs[r.crypto]
        ex[i] = d[(d.index >= min(r.creux1, r.signal - pd.Timedelta(hours=1)) - pd.Timedelta(hours=4))
                  & (d.index <= exit_time(r) + pd.Timedelta(hours=2))]
    return T, pd.DataFrame(live), miss, hist, ex


def _agg(X, col):
    r = X[col].dropna().to_numpy()
    if not len(r): return dict(n=0, m=np.nan, win=np.nan, marge=np.nan)
    return dict(n=len(r), m=r.mean(), win=(r > 0).mean() * 100, marge=1.96 * r.std() / np.sqrt(len(r)) if len(r) > 1 else np.nan)


def be(t, stop=STOP):
    """% de gagnants nécessaire pour ne rien perdre : gain net à l'objectif contre perte nette au stop."""
    g, p = _net(1 + t, 1), -_net(1 - stop, 1)
    return p / (g + p) * 100


def _grp(fl, z, X, col, u="%"):
    def f(G):
        if not G["n"]: return "pas de trade"
        mg = f" ± {G['marge']:.2f}" if np.isfinite(G["marge"]) else ""
        return f"{G['m']:+.2f}{mg} {u} ({G['n']} trades, {G['win']:.0f} % gagnants)"
    return f"{fl}{z} : A {f(_agg(X[X['période'] == 'A'], col))} · B {f(_agg(X[X['période'] == 'B'], col))}"


def _tr(E, var):
    """Consigne de stop suiveur pour la variante retenue."""
    if var not in TRAIL: return ""
    return f" · dès {E * (1 + TRIG):.6g} (+0,5 %), remonter le stop à {E * (1 + TRAIL[var]):.6g}"


def _dur(hh):
    """Durée en heures → « 15 min », « 2 h », « 3 j 4 h »."""
    if hh < 1: return f"{hh * 60:.0f}\u00a0min"     # espace insécable : pas confondu avec l'unité des bougies (report)
    if hh < 48: return f"{hh:.0f} h"
    return f"{hh // 24:.0f} j {hh % 24:.0f} h"


def _px(p):
    return f"{p:.6g}"


def _vx(v):
    return f", volume ×{v:.1f}" if np.isfinite(v) else ""


def short(rep):
    """Résumé court à copier depuis un téléphone : l'en-tête, puis le bilan de la cassure, le verdict, le contexte BTC,
    le volume et la profondeur du RSI (sans les longues listes de variantes, de cryptos ni d'exemples)."""
    head = "\n".join(x for x in rep.split("\n")[:3] if x.startswith(("Cryptos :", "🔁", "📉")))
    i = rep.find("LES DIVERGENCES QUI NE CASSENT PAS")
    if i < 0: i = rep.find("→ ")
    j = rep.find("\nPAR CRYPTO")
    if i < 0: return rep
    body = rep[i:j] if j > i else rep[i:]
    return head + "\n(résumé : variantes détaillées dans le texte complet)\n\n" + body.strip()


def report(V, live, miss, hist, tf=15):
    """tf : unité des bougies de la divergence ; le texte est écrit pour 15 min et adapté pour 30 min."""
    rep = _report(V, live, miss, hist)
    if tf == 15: return rep
    rep = rep.replace("creux 2 de 30 min à 4 h après", "creux 2 de 1 h à 4 h après")
    rep = rep.replace("bougie d'achat - 15 min", f"bougie d'achat - {tf} min")
    return rep.replace("15 min", f"{tf} min").replace("15 MIN", f"{tf} MIN")


def _report(V, live, miss, hist):
    if not len(V): return "Aucun trade : pas de données ou pas de signal."
    T = V[V["var"] == "base"].copy()
    if not len(T): return "Aucun trade dans la version de base."
    a, b = T.t.min().tz_convert(TZ), T.t.max().tz_convert(TZ)
    L = [f"📉 RSI 1 h < 30 + DIVERGENCE 15 MIN · {T.crypto.nunique()} cryptos · {a:%d/%m/%y} → {b:%d/%m/%y} · {len(T)} trades (version de base)",
         "Signal : clôture 1 h avec RSI < 30, PUIS dans les 48 h une divergence haussière RSI 15 min, sur les clôtures : creux 1 (après le signal, "
         "RSI 1 h encore sous 30) avec RSI 15 min < 30, puis creux 2 de 30 min à 4 h après, plus bas ou au plus +0,5 %, avec un RSI d'au moins 3 points plus haut et sans RSI > 50 entre les deux "
         "→ achat dès la clôture de la bougie du creux 2. Stop −5 %, objectif +2 à +5 % (ordre limite), "
         "pas de limite de temps (en position tant que ni l'un ni l'autre n'est touché). 0,1 % par ordre. "
         "A = 1re moitié (choix), B = 2de moitié (vérification).",
         "Seuil de rentabilité (frais compris, sortie au prix exact du stop) : il faut " + ", ".join(
             f"≈ {be(t):.0f} % de gagnants avec +{t * 100:.0f} %" for t in MAIN) + ".", ""]
    L.append("RÉSULTAT PAR OBJECTIF (moyenne par trade, nette de frais)")
    best, bm = None, -1e9
    for t in MAIN:
        k = _k(t); col = f"r{k}"
        A, B = _agg(T[T["période"] == "A"], col), _agg(T[T["période"] == "B"], col)
        mot = T[f"m{k}"].value_counts(normalize=True) * 100
        du = T[f"d{k}"].dropna()
        ok = A["n"] >= MIN_N and B["n"] >= MIN_N
        flag = "⭐" if ok and A["m"] > 0 and B["m"] - B["marge"] > 0 else "✅" if ok and A["m"] > 0 and B["m"] > 0 else "  "
        L.append(f"{flag} +{t * 100:.0f} % : A {A['m']:+.2f} % ({A['win']:.0f} % gagnants, {A['n']}) · B {B['m']:+.2f} ± {B['marge']:.2f} % "
                 f"({B['win']:.0f} % gagnants, {B['n']}) · soit B {_agg(T[T['période'] == 'B'], f'e{k}')['m']:+.2f} € pour 10 € risqués · "
                 f"sorties : objectif {mot.get('objectif', 0):.0f} %, stop {mot.get('stop', 0):.0f} %, encore en cours {mot.get('en cours', 0):.0f} % · "
                 f"durée médiane {du.median():.0f} h, 1 fois sur 10 plus de {du.quantile(0.9) / 24:.0f} j")
        if ok and A["m"] > bm: best, bm = t, A["m"]
    if best is None:
        L.append("Pas assez de trades pour conclure (30 minimum par moitié).")
        best = 0.03
    col = f"r{_k(best)}"
    # variantes : comparées en € pour 10 € risqués (le stop « creux » est plus court, donc la position plus grosse)
    L += ["", "VARIANTES (€ gagnés ou perdus par trade pour 10 € risqués, frais compris ; ✅ = positif sur A et B, ⭐ = B positif même au bas de la marge)"]
    bv, bvt, bvm, bvf, tests = None, best, -1e9, "", {}
    for var, lab in VARS.items():
        if var in SFIX or var in TRAIL or var in DT or var in EXITS or var == "ch20": continue
        X = V[V["var"] == var]
        if not len(X): L.append(f"• {lab} : aucun trade"); continue
        rk = X.risque.median()
        L.append(f"{lab} · {len(X)} trades · stop médian −{rk:.1f} % (frais compris)")
        for t in MAIN:
            k = _k(t)
            A, B = _agg(X[X["période"] == "A"], f"e{k}"), _agg(X[X["période"] == "B"], f"e{k}")
            ok = A["n"] >= MIN_N and B["n"] >= MIN_N
            flag = "⭐" if ok and A["m"] > 0 and B["m"] - B["marge"] > 0 else "✅" if ok and A["m"] > 0 and B["m"] > 0 else "•"
            tests[var, t] = flag
            fa = f"{A['m']:+.2f} € ({A['win']:.0f} % gagnants, {A['n']})" if A["n"] else "pas de trade"
            fb = f"{B['m']:+.2f} ± {B['marge']:.2f} € ({B['win']:.0f} % gagnants, {B['n']})" if B["n"] else "pas de trade"
            L.append(f"   {flag} +{k} % : A {fa} · B {fb}")
            if flag != "•" and A["m"] > bvm: bv, bvt, bvm, bvf = var, t, A["m"], flag   # seulement si B confirme
    nt = V[V["var"] == "base"].groupby("crypto").tend.any()
    if (~nt).any(): L.append("   (jamais au-dessus de la moyenne 200 j pendant les signaux, ou moins de 200 j d'historique : " + ", ".join(nt[~nt].index) + ")")
    # objectifs courts : stops fixes −2 / −3 / −4 / −5 %, toutes tendances
    L += ["", "OBJECTIFS COURTS (stops fixes, toutes tendances ; € par trade pour 10 € risqués, frais compris ; "
              "« il faut » = % de gagnants pour ne rien perdre)"]
    for var in ("s2", "s3", "s4", "base"):
        X = V[V["var"] == var]
        sp = SFIX.get(var, STOP)
        if not len(X): L.append(f"• stop −{sp * 100:.0f} % : aucun trade"); continue
        L.append(f"stop −{sp * 100:.0f} % · {len(X)} trades")
        for t in SHORT:
            k = _k(t)
            A, B = _agg(X[X["période"] == "A"], f"e{k}"), _agg(X[X["période"] == "B"], f"e{k}")
            ok = A["n"] >= MIN_N and B["n"] >= MIN_N
            flag = "⭐" if ok and A["m"] > 0 and B["m"] - B["marge"] > 0 else "✅" if ok and A["m"] > 0 and B["m"] > 0 else "•"
            tests[var, t] = flag
            fa = f"{A['m']:+.2f} € ({A['win']:.0f} % gagnants)" if A["n"] else "pas de trade"
            fb = f"{B['m']:+.2f} ± {B['marge']:.2f} € ({B['win']:.0f} % gagnants, {B['n']})" if B["n"] else "pas de trade"
            du = X[f"d{k}"].median()
            L.append(f"   {flag} +{_p(t)} % (il faut {be(t, sp):.0f} %) : A {fa} · B {fb} · durée médiane {du:.0f} h")
            if flag != "•" and A["m"] > bvm: bv, bvt, bvm, bvf = var, t, A["m"], flag
    # stop suiveur
    L += ["", "STOP SUIVEUR (stop −1 % au départ ; dès que le prix touche +0,5 %, le stop remonte à partir de la bougie suivante (suivi en quart d'heure) ; "
              "€ par trade pour 10 € risqués, frais compris ; il faut ≈ " + ", ".join(f"{be(t, TRAIL0):.0f} % avec +{_p(t)} %" for t in TARGETS)
              + " si aucun stop n'est remonté)"]
    for var in TRAIL:
        X = V[V["var"] == var]
        if not len(X): L.append(f"• {VARS[var]} : aucun trade"); continue
        L.append(f"{VARS[var]} · {len(X)} trades")
        for t in TARGETS:
            k = _k(t)
            A, B = _agg(X[X["période"] == "A"], f"e{k}"), _agg(X[X["période"] == "B"], f"e{k}")
            ok = A["n"] >= MIN_N and B["n"] >= MIN_N
            flag = "⭐" if ok and A["m"] > 0 and B["m"] - B["marge"] > 0 else "✅" if ok and A["m"] > 0 and B["m"] > 0 else "•"
            tests[var, t] = flag
            fa = f"{A['m']:+.2f} € ({A['win']:.0f} % gagnants)" if A["n"] else "pas de trade"
            fb = f"{B['m']:+.2f} ± {B['marge']:.2f} € ({B['win']:.0f} % gagnants, {B['n']})" if B["n"] else "pas de trade"
            mot = X[f"m{k}"].value_counts(normalize=True) * 100
            L.append(f"   {flag} +{_p(t)} % : A {fa} · B {fb} · sorties : objectif {mot.get('objectif', 0):.0f} %, "
                     f"stop remonté {mot.get('stop suiveur', 0):.0f} %, stop −1 % {mot.get('stop', 0):.0f} % · durée médiane {X[f'd{k}'].median():.0f} h")
            if flag != "•" and A["m"] > bvm: bv, bvt, bvm, bvf = var, t, A["m"], flag
    # cassure de la droite de tendance baissière du RSI 15 min
    L += ["", "CASSURE DE LA DROITE DE TENDANCE BAISSIÈRE DU RSI 15 MIN (stop −5 % ou −3 % sous le prix d'achat, toutes tendances ; € par trade pour 10 € risqués, "
              "frais compris). Droite = 2 sommets du RSI 15 min, le 2e plus bas : « 2 derniers sommets » = plus haut RSI des 4 h avant le "
              "creux 1 → plus haut RSI entre les 2 creux ; « depuis le plus haut du signal » = plus haut RSI depuis le début de l'heure "
              "1 h sous 30 jusqu'au creux 1 → plus haut RSI entre les 2 creux. Cassure = une bougie 15 min dont le RSI clôture au-dessus "
              "de la droite ; achat à l'ouverture suivante. Pas de droite baissière (2e sommet pas plus bas) = pas de trade."]
    for var in DT:
        X = V[V["var"] == var]
        if not len(X): L.append(f"• {VARS[var]} : aucun trade"); continue
        L.append(f"{VARS[var]} · {len(X)} trades")
        for t in TARGETS:
            k = _k(t)
            A, B = _agg(X[X["période"] == "A"], f"e{k}"), _agg(X[X["période"] == "B"], f"e{k}")
            ok = A["n"] >= MIN_N and B["n"] >= MIN_N
            flag = "⭐" if ok and A["m"] > 0 and B["m"] - B["marge"] > 0 else "✅" if ok and A["m"] > 0 and B["m"] > 0 else "•"
            tests[var, t] = flag
            fa = f"{A['m']:+.2f} € ({A['win']:.0f} % gagnants)" if A["n"] else "pas de trade"
            fb = f"{B['m']:+.2f} ± {B['marge']:.2f} € ({B['win']:.0f} % gagnants, {B['n']})" if B["n"] else "pas de trade"
            L.append(f"   {flag} +{_p(t)} % (il faut {be(t, DT[var][2]):.0f} %) : A {fa} · B {fb} · durée médiane {X[f'd{k}'].median():.0f} h")
            if flag != "•" and A["m"] > bvm: bv, bvt, bvm, bvf = var, t, A["m"], flag
    # sorties anticipées et limites de temps (achat au creux 2 comme la base)
    L += ["", "SORTIE SI LA DIVERGENCE ÉCHOUE, LIMITE DE TEMPS (achat au creux 2 ; € par trade pour 10 € risqués, frais compris). "
              "« Divergence qui échoue » : dans les 4 h après le creux 2, une bougie 15 min clôture sous le creux 2 avant que le RSI 15 min "
              "casse sa droite (2 derniers sommets), ou la droite n'est pas cassée au bout de 4 h → vente au marché à l'ouverture suivante. "
              "« Limite de temps » : vente au marché au bout de 12, 24 ou 48 h si ni l'objectif ni le stop n'est touché."]
    for var in EXITS:
        X = V[V["var"] == var]
        if not len(X): L.append(f"• {VARS[var]} : aucun trade"); continue
        L.append(f"{VARS[var]} · {len(X)} trades")
        for t in TARGETS:
            k = _k(t)
            A, B = _agg(X[X["période"] == "A"], f"e{k}"), _agg(X[X["période"] == "B"], f"e{k}")
            ok = A["n"] >= MIN_N and B["n"] >= MIN_N
            flag = "⭐" if ok and A["m"] > 0 and B["m"] - B["marge"] > 0 else "✅" if ok and A["m"] > 0 and B["m"] > 0 else "•"
            tests[var, t] = flag
            fa = f"{A['m']:+.2f} € ({A['win']:.0f} % gagnants)" if A["n"] else "pas de trade"
            fb = f"{B['m']:+.2f} ± {B['marge']:.2f} € ({B['win']:.0f} % gagnants, {B['n']})" if B["n"] else "pas de trade"
            mot = X[f"m{k}"].value_counts(normalize=True) * 100
            fx = mot.get("sortie anticipée", 0) + mot.get("limite de temps", 0)
            L.append(f"   {flag} +{_p(t)} % : A {fa} · B {fb} · sorties : objectif {mot.get('objectif', 0):.0f} %, stop {mot.get('stop', 0):.0f} %, "
                     f"vente anticipée {fx:.0f} % · durée médiane {_dur(X[f'd{k}'].median())}")
            if flag != "•" and A["m"] > bvm: bv, bvt, bvm, bvf = var, t, A["m"], flag
    if "cas1" in T:
        L += ["", "LES DIVERGENCES QUI NE CASSENT PAS LA DROITE FINISSENT-ELLES AU STOP ? (achat au creux 2 ; « cassure » = le RSI "
                  "15 min clôture au-dessus de la droite dans les 4 h, avant que le prix clôture sous le creux 2 ; on regarde ce que la "
                  "divergence a fait APRÈS l'achat, pour comprendre, pas pour décider)"]
        for sv, sp in (("base", STOP), ("s3", SFIX["s3"])):
            X0 = V[V["var"] == sv]
            if "cas1" not in X0 or not len(X0): continue
            for md, lab in ((1, "2 derniers sommets"), (2, "depuis le plus haut du signal")):
                L.append(f"Stop −{sp * 100:.0f} %, droite « {lab} » (objectif +2 %)")
                for z in ("cassure", "pas de cassure", "pas de droite baissière"):
                    X = X0[X0[f"cas{md}"] == z]
                    if not len(X): L.append(f"   • {z} : aucun trade"); continue
                    fin_ = X["m2"].isin(["stop", "objectif"])
                    st = (X["m2"] == "stop").sum() / fin_.sum() * 100 if fin_.any() else np.nan
                    L.append(f"   • {z} : {len(X)} trade{'s' if len(X) > 1 else ''}, {st:.0f} % finis au stop · "
                             + _grp("", "pour 10 € risqués", X, "e2", "€"))
    if bv:
        L.append(f"→ Retenue (positive sur A et B, la meilleure sur A) : {VARS[bv]}, objectif +{_p(bvt)} %.")
        nc, nok = len(tests), sum(v != "•" for v in tests.values())   # combinaisons distinctes (variante, objectif)
        if bvf != "⭐":
            L.append(f"   ⚠️ {nc} combinaisons testées sur les mêmes signaux, {nok} positive{'s' if nok > 1 else ''} sur A et B : un ✅ isolé "
                     "peut sortir par hasard. Pas fiable tant qu'elle n'est pas ⭐ ou positive aussi sur la période de contrôle.")
    else: L.append("→ Aucune variante n'est positive à la fois sur A et sur B : ne pas trader ce signal.")
    L += ["", f"PLUS LE RSI 1 H EST BAS, MIEUX C'EST ? (objectif +{best * 100:.0f} %, choisi sur A)"]
    T["_z"] = pd.cut(T.rsi1h_min, [-1, 20, 25, 30], labels=["RSI 1 h ≤ 20", "20 à 25", "25 à 30"])
    for z, X in T.groupby("_z", observed=True):
        L.append(_grp("• ", z, X, col))
    L += ["", f"VOLUME PENDANT LE RSI < 30 (plus grosse bougie 1 h ÷ volume 1 h moyen des 7 jours d'avant, objectif +{best * 100:.0f} %)"]
    T["_v"] = pd.cut(T.vol, [0, 2, 4, np.inf], right=False, labels=["moins de 2 fois", "2 à 4 fois", "4 fois ou plus"])
    for z, X in T.groupby("_v", observed=True):
        A, B = _agg(X[X["période"] == "A"], col), _agg(X[X["période"] == "B"], col)
        fl = "✅ " if A["n"] >= MIN_N and B["n"] >= MIN_N and A["m"] > 0 and B["m"] > 0 else "• "
        L.append(_grp(fl, z, X, col))
    nv = int(T.vol.isna().sum())
    if nv: L.append(f"   ({nv} trade{'s' if nv > 1 else ''} sans volume de référence : début d'historique)")
    if "chute" in T and T.chute.notna().any():
        L += ["", "GROSSE CHUTE RAPIDE AVANT LE SIGNAL ? (chute = du plus haut des 24 h d'avant à la clôture du creux 2, connue avant "
                  "l'achat ; version de base, stop −5 % ; « remonte » = plus haut atteint après l'achat avant le stop −5 %, sur 48 h max, "
                  "pour comprendre, pas pour décider)"]
        T["_c"] = pd.cut(T.chute, [-np.inf, -30, -20, -10, np.inf], right=False,
                         labels=["chute de 30 % ou plus", "chute de 20 à 30 %", "chute de 10 à 20 %", "chute de moins de 10 %"])
        for z, X in T.groupby("_c", observed=True):
            ok_ = lambda k: (lambda A, B: A["n"] >= MIN_N and B["n"] >= MIN_N and A["m"] > 0 and B["m"] > 0)(
                _agg(X[X["période"] == "A"], k), _agg(X[X["période"] == "B"], k))
            fl = "✅ " if ok_("e2") or ok_("e5") else "• "
            rb = X.reb.dropna()
            pr = " · ".join(f"+{p_} % atteint {(rb >= p_).mean() * 100:.0f} %" for p_ in (2, 3, 5, 10)) if len(rb) else "–"
            pl = (X.dchute >= 23.5).mean() * 100                  # plus haut au tout début de la fenêtre : la baisse durait déjà
            L.append(f"{fl}{z} ({len(X)} trade{'s' if len(X) > 1 else ''}, plus haut des 24 h atteint {_dur(X.dchute.median())} avant "
                     f"en médiane, et {pl:.0f} % des fois au début des 24 h = baisse déjà en cours avant, "
                     f"{', '.join(sorted(X.crypto.value_counts().index[:5]))}{'…' if X.crypto.nunique() > 5 else ''})")
            L.append("   " + _grp("", "objectif +2 %", X, "e2", "€").strip())
            L.append("   " + _grp("", "objectif +5 %", X, "e5", "€").strip())
            if len(rb):
                L.append(f"   remonte avant le stop : médiane +{rb.median():.1f} % (atteint en {_dur(X.treb.median())}) · {pr}")
        X = V[V["var"] == "ch20"]
        L += ["", f"→ RÈGLE À CONFIRMER : achat au creux 2 seulement après une chute d'au moins {CHUTE} % en 24 h (stop −5 %, € pour "
                  "10 € risqués). Définie après avoir vu le top 200 des 12 derniers mois : ne la juge QUE sur la période de contrôle ou "
                  "sur des cryptos hors du top 200 (201 à 300, 301 à 500)."]
        if len(X):
            for t in TARGETS + BIG:
                k = _k(t)
                if f"e{k}" not in X: continue
                A, B = _agg(X[X["période"] == "A"], f"e{k}"), _agg(X[X["période"] == "B"], f"e{k}")
                ok = A["n"] >= MIN_N and B["n"] >= MIN_N
                flag = "⭐" if ok and A["m"] > 0 and B["m"] - B["marge"] > 0 else "✅" if ok and A["m"] > 0 and B["m"] > 0 else "•"
                fa = f"{A['m']:+.2f} € ({A['win']:.0f} % gagnants, {A['n']})" if A["n"] else "pas de trade"
                fb = f"{B['m']:+.2f} ± {B['marge']:.2f} € ({B['win']:.0f} % gagnants, {B['n']})" if B["n"] else "pas de trade"
                g = _agg(X, f"e{k}")
                # même trade avec 0,2 % de plus perdu à chaque ordre (écart achat / vente sur une petite crypto après un crash)
                q = (1 + X[f"r{k}"] / 100) * (1 + COST) / (1 - COST)          # prix de sortie / prix d'achat
                adj = lambda x: x * (1 - COST - SLIP) / (1 + COST + SLIP) - 1
                es = _agg(pd.DataFrame({"e": adj(q) / -adj(X.S / X.E) * 10}), "e")
                L.append(f"   {flag} +{_p(t)} % (il faut {be(t):.0f} %) : tout {g['m']:+.2f} ± {g['marge']:.2f} € ({g['n']} trades, "
                         f"{g['win']:.0f} % gagnants) · A {fa} · B {fb} · durée médiane {_dur(X[f'd{k}'].median())} · "
                         f"avec 0,2 % de glissement en plus par ordre : {es['m']:+.2f} ± {es['marge']:.2f} €")
        else:
            L.append("   aucun trade")
    if "vs_btc" in T and T.vs_btc.notna().any():
        L += ["", f"CONTEXTE BTC à la clôture du creux 2 (objectif +{best * 100:.0f} %, version de base) : variation 24 h de la crypto "
                  "moins celle de BTC, et RSI 1 h de BTC"]
        T["_b"] = pd.cut(T.vs_btc, [-np.inf, -5, 0, 5, np.inf], right=False,
                         labels=["plus faible que BTC de 5 points ou plus", "plus faible de 0 à 5 points",
                                 "plus forte de 0 à 5 points", "plus forte que BTC de 5 points ou plus"])
        T["_b30"] = T.btc30.map({True: "BTC aussi sous 30 en RSI 1 h", False: "BTC pas sous 30 (chute propre à la crypto)"})
        for g in ("_b", "_b30"):
            for z, X in T.groupby(g, observed=True):
                A, B = _agg(X[X["période"] == "A"], col), _agg(X[X["période"] == "B"], col)
                fl = "✅ " if A["n"] >= MIN_N and B["n"] >= MIN_N and A["m"] > 0 and B["m"] > 0 else "• "
                L.append(_grp(fl, z, X, col))
        nb = int(T.vs_btc.isna().sum())
        if nb: L.append(f"   ({nb} trade{'s' if nb > 1 else ''} sans comparaison avec BTC : bougies manquantes)")
    L += ["", f"PAR CRYPTO (objectif +{best * 100:.0f} %, toute la période)"]
    for s, X in sorted(T.groupby("crypto"), key=lambda x: -x[1][col].mean()):
        g = _agg(X, col)
        L.append(f"• {s} : {g['n']} trades · {g['win']:.0f} % gagnants · {g['m']:+.2f} % par trade · historique {hist.get(s, 0)} j")
    L.append("   ⚠️ Classement sur toute la période : garder seulement les cryptos du haut de cette liste, c'est choisir avec la réponse "
             "(B compris). Pour un vrai test, voir ci-dessous : choix sur A seulement, vérification sur B.")
    # choix des cryptos sur A seulement, vérification sur B (test honnête d'une sélection de cryptos)
    TA, TB = T[T["période"] == "A"], T[T["période"] == "B"]
    ga = TA.groupby("crypto")[col].agg(["mean", "count"])
    keep = ga[(ga["mean"] > 0) & (ga["count"] >= 10)].index.tolist()
    L += ["", f"CHOISIR LES CRYPTOS SUR A, VÉRIFIER SUR B (objectif +{best * 100:.0f} %, cryptos gagnantes sur A avec au moins 10 trades)"]
    if keep and len(keep) < T.crypto.nunique():
        k_ = f"e{_k(best)}"
        for lab, X in (("retenues sur A : " + ", ".join(keep), TB[TB.crypto.isin(keep)]), ("les autres", TB[~TB.crypto.isin(keep)])):
            g, ge = _agg(X, col), _agg(X, k_)
            L.append(f"• {lab} → B : " + (f"{g['m']:+.2f} ± {g['marge']:.2f} % par trade ({g['n']} trades, {g['win']:.0f} % gagnants), "
                                          f"soit {ge['m']:+.2f} € pour 10 € risqués" if g["n"] else "pas de trade"))
    elif keep:
        L.append("• toutes les cryptos sont gagnantes sur A : rien à comparer.")
    else:
        L.append("• aucune crypto gagnante sur A.")
    # exemple réel : le dernier trade
    r = T[T[col].notna()].sort_values("t").iloc[-1]
    L += ["", "EXEMPLE RÉEL (dernier trade du test)",
          f"{r.crypto} · RSI 1 h {r.rsi1h_sig:.1f} (< 30) à la clôture de la bougie 1 h de {(r.signal - pd.Timedelta(hours=1)).tz_convert(TZ):%d/%m %H:%M}{_vx(r.vol)} · "
          f"creux 1 {r.creux1.tz_convert(TZ):%d/%m %H:%M} clôture {r.prix1:.6g} (RSI 15 min {r.rsi1:.0f}) · creux 2 {r.creux2.tz_convert(TZ):%d/%m %H:%M} clôture {r.prix2:.6g} (RSI 15 min {r.rsi2:.0f}) · "
          f"achat {r.t.tz_convert(TZ):%d/%m %H:%M} à {r.E:.6g} · stop {r.E * (1 - STOP):.6g} · résultat +{best * 100:.0f} % visé : "
          f"{r[col]:+.2f} % ({r['m' + col[1:]]})"]
    # 10 trades perdants tirés au hasard (tirage fixe : la liste ne change pas d'un affichage à l'autre)
    P = losers(V)
    if len(P):
        L += ["", f"10 TRADES PERDANTS AU HASARD (version de base : stop −5 %, objectif +2 %) · {len(T[T['m2'] == 'stop'])} perdants sur {T['m2'].isin(['stop', 'objectif']).sum()} trades terminés",
              "À vérifier sur TradingView (graphique Binance, Gate pour AERO), heure de Paris, heure = ouverture de la bougie. "
              "Le creux 1 (RSI 15 min < 30) vient après la clôture de la bougie 1 h sous 30, pendant que le RSI 1 h (dernière heure clôturée) est encore sous 30 ; "
              "le creux 2 est la bougie d'achat - 15 min. "
              "Le RSI de TradingView peut différer de 1 ou 2 points selon l'historique chargé. Schémas : dans l'app, sous ce texte."]
        for i, r in enumerate(P.itertuples(), 1):
            ts = exit_time(r)                                              # bougie où le stop est touché
            L.append(f"{i}. {r.crypto} · RSI 1 h {r.rsi1h_sig:.1f} (< 30) à la clôture de la bougie 1 h de {(r.signal - pd.Timedelta(hours=1)).tz_convert(TZ):%d/%m/%y %H:%M} · "
                     f"creux 1 {r.creux1.tz_convert(TZ):%d/%m %H:%M} clôture {_px(r.prix1)} (RSI 15 min {r.rsi1:.0f}, RSI 1 h encore {r.rsi1h_c1:.1f}) · creux 2 {r.creux2.tz_convert(TZ):%d/%m %H:%M} clôture {_px(r.prix2)} (RSI 15 min {r.rsi2:.0f}) · "
                     f"achat {r.t.tz_convert(TZ):%d/%m %H:%M} à {_px(r.E)} · objectif {_px(r.E * 1.02)} · stop {_px(r.S)} touché le {ts.tz_convert(TZ):%d/%m %H:%M} "
                     f"({_dur(r.d2)} après l'achat) · plus haut atteint avant : +{r.x2:.2f} % · résultat {r.r2:+.2f} %")
    lv = live[live["var"] == bv] if bv and len(live) else live.iloc[0:0]
    if len(lv):
        L += ["", f"AUJOURD'HUI (variante {VARS[bv]}, objectif +{_p(bvt)} %)"]
        for x in lv.itertuples():
            if x.état.startswith("RSI"):
                tw = "" if "tend" not in bv or x.tend else " · ⚠️ sous la moyenne 200 j : ne pas acheter"
                L.append(f"• {x.crypto} : RSI 1 h < 30 depuis le {x.signal.tz_convert(TZ):%d/%m %H:%M} (min {x.rsi1h_min:.0f}{_vx(x.vol)}) · "
                         f"surveiller une divergence 15 min jusqu'au {x.fin.tz_convert(TZ):%d/%m %H:%M}{tw}")
            elif x.état.startswith("divergence"):
                S = _stop(x.prix, x.bas2, bv)
                L.append(f"• {x.crypto} : ➜ divergence confirmée (creux {x.prix2:.6g}, RSI 15 min {x.rsi1:.0f} → {x.rsi2:.0f}) : acheter vers {x.prix:.6g}, "
                         f"stop {S:.6g} ({(S / x.prix - 1) * 100:+.1f} %), objectif +{_p(bvt)} % = {x.prix * (1 + bvt):.6g}{_tr(x.prix, bv)}")
            else:
                L.append(f"• {x.crypto} : position du test en cours depuis le {x.t.tz_convert(TZ):%d/%m %H:%M} à {x.E:.6g} · "
                         f"stop {x.S:.6g} · objectif +{_p(bvt)} % = {x.E * (1 + bvt):.6g}{_tr(x.E, bv)}")
    if miss: L += ["", "Sans données (crypto exclue du test) : " + " · ".join(miss)]
    return "\n".join(L)
