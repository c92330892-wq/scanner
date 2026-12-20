"""RSI 1 h sous 30 puis divergence haussière RSI en 15 min (ou 30 min) : test sur une liste de cryptos.

Signal 1 : une bougie 1 h clôture avec un RSI 14 < 30 (après être revenu ≥ 30 : un épisode). On surveille 48 h.
Entrée : divergence haussière en 15 min pendant l'épisode.
Les creux se lisent sur les CLÔTURES des bougies 15 min (comme le trader les trace).
- creux 1 : APRÈS la clôture 1 h sous 30 et PENDANT que le RSI 1 h est encore sous 30 (dernière heure clôturée), bougie
  15 min avec un RSI 15 min < 30, clôture plus basse que les 3 d'avant et pas plus basse que la suivante ;
- creux 2 : de 30 min à 4 h après, la clôture la plus basse depuis le creux 1, au plus 0,5 % au-dessus de celle du
  creux 1 (ou plus bas), avec un RSI 15 min d'au moins 3 points plus haut qu'au creux 1 ; entre les deux, le RSI 15 min ne dépasse pas 50 ;
- achat dès la clôture de la bougie du creux 2 (= ouverture de la suivante). Une entrée par épisode.
Sortie : objectif (ordre limite) ou stop −5 % (alarme puis vente au marché ; un gap sous le stop sort à l'ouverture), sans
limite de temps. Dans une bougie, le stop passe avant l'objectif. 0,1 % par ordre.
Deux versions, simulées séparément :
- « ch20 », la RÈGLE 🔥 : seulement si, à la clôture du creux 2, le prix est au moins 20 % sous son plus haut des 24 h ;
  objectifs +2 à +10 % et moitié +5 % / moitié +10 % ;
- « base » : sans condition de chute (signal simple), pour comparer.
Comparaison en € pour 10 € risqués : la taille de position est choisie pour perdre 10 € au stop (frais compris)."""
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

import data
from setups import rsi

VERSION = 26
COST = 0.001
DAYS = 365
WIN = 48 * 4          # 48 h de surveillance après le signal 1 (bougies 15 min)
STOP = 0.05
MAIN = (0.02, 0.03, 0.04, 0.05)
BIG = (0.08, 0.10)
TARGETS = MAIN + BIG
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
CHUTE = 20            # règle 🔥 : clôture du creux 2 au moins 20 % sous le plus haut des 24 h
SLIP = 0.002          # test de robustesse : écart achat / vente en plus des frais, à chaque ordre
VARS = {"ch20": f"🔥 règle grosse chute (≥ {CHUTE} % sous le plus haut des 24 h au creux 2), stop −5 %",
        "base": "signal simple (sans condition de chute), stop −5 %"}
NO_TRADE = ("BTC", "ETH")      # pas tradées (choix du trader)
DEFAULT = "AVAX, AERO, PLUME, UNI, TAO, NEAR, FET, ARB, ZEC, XRP, LTC, LINK, QNT"


def _net(px, E):
    return (px * (1 - COST) / (E * (1 + COST)) - 1) * 100


def _k(t):
    """Nom de colonne d'un objectif : 0.015 → « 1.5 », 0.02 → « 2 »."""
    return f"{t * 100:g}"


def _p(t):
    return f"{t * 100:g}".replace(".", ",")


def _stop(E, p2, var):
    """Prix du stop : −5 % sous le prix d'achat."""
    return E * (1 - STOP)


NERV_DAYS = 7          # test agitation (20/12) : amplitude d'une heure, moyenne des 24 h divisée par celle des 7 jours d'avant
SLIP_VOL = ((50e6, 0.001), (10e6, 0.002), (0.0, 0.004))   # glissement par ordre selon le volume 24 h ($) : ≥ 50 M$, 10-50 M$, < 10 M$


def nervosite(df, per_h):
    """(agitation, volume 24 h $) à la clôture de chaque bougie, avec seulement le passé.
    Amplitude d'une heure glissante = plus haut − plus bas de la dernière heure, en % de la clôture.
    Agitation = sa moyenne sur les 24 dernières heures ÷ sa moyenne sur les 7 derniers jours (au moins 3 jours de données) :
    > 1 = la crypto s'agite plus que d'habitude. per_h = bougies par heure (4 en 15 min, 12 en 5 min)."""
    amp = (df.high.rolling(per_h).max() - df.low.rolling(per_h).min()) / df.close * 100
    a24 = amp.rolling(24 * per_h, min_periods=20 * per_h).mean()
    a7 = amp.rolling(NERV_DAYS * 24 * per_h, min_periods=3 * 24 * per_h).mean()
    nv = (a24 / a7).to_numpy()
    v = df.vol_usd if "vol_usd" in df and df.vol_usd.notna().mean() > 0.5 else df.volume * df.close
    return nv, v.rolling(24 * per_h, min_periods=12 * per_h).sum().to_numpy()


def slip_of(vol24):
    """Glissement par ordre selon le volume 24 h (volume inconnu : le plus fort)."""
    v = np.nan_to_num(np.asarray(vol24, dtype=float), nan=0.0)
    return np.select([v >= a for a, _ in SLIP_VOL], [b for _, b in SLIP_VOL], SLIP_VOL[-1][1])


def _trade(o, h, l, f, E, S=None, tg=TARGETS):
    """Pour chaque objectif : (résultat net %, motif, bougie de sortie), ou None si ni objectif ni stop touché (en cours).
    Achat à l'ouverture E de la bougie f, sans limite de temps. Dans une même bougie, le stop passe avant l'objectif
    (on ne sait pas si le haut est venu avant le bas : cas le plus défavorable)."""
    if S is None: S = E * (1 - STOP)
    oo, hh, ll = o[f:], h[f:], l[f:]
    js = np.flatnonzero(ll <= S)
    js = js[0] if len(js) else -1
    out = {}
    for t in tg:
        T = E * (1 + t)
        jt = np.flatnonzero(hh >= T)
        jt = jt[0] if len(jt) else -1
        if js >= 0 and (jt < 0 or js <= jt):
            out[t] = (_net(S if js == 0 else min(oo[js], S), E), "stop", f + js)
        elif jt >= 0:
            out[t] = (_net(T if jt == 0 else max(oo[jt], T), E), "objectif", f + jt)
        else:
            out[t] = None
    return out


def _coin(sym, days, decal=0, tf=15):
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
    NERV, VOL24 = nervosite(d15, 4)                      # connues à la clôture de chaque bougie 15 min
    idx = df.index

    def tb(i):
        """Bougie 15 min qui ouvre en même temps que la bougie de décision i (au-delà des données : hors tableau)."""
        return int(Ti.searchsorted(idx[i])) if i < len(idx) else len(Ti) + (i - len(idx))
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    r15 = rsi(df.close).to_numpy()
    # RSI 1 h sur des heures complètes (4 bougies de 15 min), connu à la clôture de l'heure
    g = idx.floor("h")
    H = df.groupby(g).agg(c=("close", "last"), n=("close", "size"))
    H = H[H.n == NB]
    r1 = rsi(H.c)
    known = H.index + pd.Timedelta(hours=1)                 # heure de clôture
    # épisodes : 1re clôture 1 h < 30 après une clôture ≥ 30
    below = (r1 < 30).to_numpy()
    prev = np.r_[False, below[:-1]]
    st = below & ~prev
    starts = known[st]
    # numéro de l'épisode en cours (période continue de clôtures 1 h < 30), CONNU à la clôture de chaque bougie 15 min ;
    # -1 quand le dernier RSI 1 h clôturé est ≥ 30
    ar = np.arange(len(below))
    run = np.where(below, np.maximum.accumulate(np.where(st, ar, -1)), -1)
    run15 = pd.Series(run, index=known).reindex(idx + B, method="ffill").fillna(-1).to_numpy().astype(int)
    sid = ar[st]                                          # numéro d'épisode de chaque signal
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

    rows, live = [], []
    for var in VARS:
        t_end = idx[-1] - pd.Timedelta(days=decal)
        t_start = t_end - pd.Timedelta(days=days)
        busy_until = -1
        for t0, rid in zip(starts, sid):
            if t0 < t_start or t0 > t_end: continue
            k0 = idx.searchsorted(t0)                           # 1re bougie après la clôture de l'heure du signal
            kend = min(k0 + win, n)
            done = False
            # creux 2 : bougies clôturées après la clôture de l'heure du signal (k0 - 1 clôture à t0), dans les 48 h
            for p2 in range(max(k0 - 1, 1), kend - 1 if kend < n else n):
                if p2 + 1 <= busy_until: continue                # déjà en position sur cette crypto (au plus tard f = p2 + 1)
                if not np.isfinite(r15[p2]): continue
                p1 = div_at(p2, k0, rid)
                if p1 < 0: continue
                if var == "ch20" and not chute(p2)[0] <= -CHUTE: continue   # seulement après une grosse chute (connue au creux 2)
                f = p2 + 1                                        # achat à l'ouverture qui suit la clôture du creux 2
                info = dict(crypto=sym, signal=t0, creux1=idx[p1], prix1=c[p1], rsi1=r15[p1], creux2=idx[p2], prix2=c[p2],
                            rsi2=r15[p2], var=var)
                info["chute"], info["dchute"] = chute(p2)
                if f >= n:
                    live.append(dict(info, état="divergence confirmée : acheter à l'ouverture", prix=c[-1])); done = True; break
                ft = tb(f)                                        # la même ouverture, en bougies 15 min (suivi du trade)
                E = To[ft]
                S = _stop(E, l[p2], var)
                X = _trade(To, Th, Tl, ft, E, S, tg=TARGETS if var == "ch20" else MAIN)
                risk = -_net(S, E)                            # perte nette au stop, en %
                r = dict(info, t=idx[f], E=E, S=S, risque=risk,
                         nerv=NERV[ft - 1] if ft >= 1 else np.nan, vol24=VOL24[ft - 1] if ft >= 1 else np.nan)   # avant l'achat
                if var == "base": r["reb"], r["treb"] = rebond(ft, E)
                for t, x in X.items():
                    k = _k(t)
                    # durée en heures, de l'ouverture de l'achat à la clôture de la bougie de sortie (heures réelles)
                    r[f"r{k}"], r[f"m{k}"], r[f"d{k}"] = ((x[0], x[1], (Ti[x[2]] - Ti[ft]).total_seconds() / 3600 + 0.25) if x
                                                          else (np.nan, "en cours", np.nan))
                    r[f"e{k}"] = r[f"r{k}"] / risk * 10            # € pour 10 € risqués
                    if x: r[f"z{k}"] = Ti[x[2]]                    # heure (ouverture) de la bougie de sortie
                if var == "ch20":                                 # moitié vendue à +5 %, moitié à +10 % (même stop)
                    a5, a10 = X[0.05], X[0.10]
                    r["rmix"] = (a5[0] + a10[0]) / 2 if a5 and a10 else np.nan
                    r["mmix"] = ("en cours" if not (a5 and a10) else "objectif" if a10[1] == "objectif" else
                                 "stop" if a5[1] == "stop" else "moitié")
                    r["dmix"] = max(r["d5"], r["d10"]) if a5 and a10 else np.nan
                    r["emix"] = r["rmix"] / risk * 10
                rows.append(r)
                if any(x is None for x in X.values()):
                    live.append(dict(info, état="en cours", t=idx[f], E=E, S=S)); busy_until = n
                else:
                    # bougie de décision qui contient la dernière sortie (bougie 15 min) : pas de nouvel achat avant la suivante
                    busy_until = int(idx.searchsorted(Ti[max(x[2] for x in X.values())], side="right")) - 1
                done = True
                break
            if not done and kend >= n:
                live.append(dict(crypto=sym, signal=t0, état=f"RSI 1 h < 30 : surveiller une divergence {tf} min",
                                 fin=t0 + pd.Timedelta(hours=48), var=var))
    # ÉTAT ACTUEL (pour le scan en direct) : où en est la crypto dans la méthode, à la clôture de la dernière bougie 15 min
    now = idx[-1] + B
    # RSI 1 h de l'heure en cours (pas finie) : comme TradingView l'affiche en direct, à titre indicatif
    hc = H.c
    if idx[-1].floor("h") not in H.index:
        hc = pd.concat([hc, pd.Series([c[-1]], index=[idx[-1].floor("h")])])
    r1_live = rsi(hc).iat[-1]
    stt = dict(crypto=sym, maj=now, prix=c[-1], rsi15=r15[-1], rsi1h=r1v[-1], rsi1h_t=known[-1], rsi1h_live=r1_live)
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
    return pd.DataFrame(rows), live, (idx[-1] - idx[0]).days, stt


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
    return L, f"top {n} par {lab}, sans {' ni '.join(NO_TRADE)}" + (f" (seulement {len(L)} reçues)" if len(L) < n else "")


def scan(syms, workers=8, progress=None):
    """État actuel de chaque crypto dans la méthode (10 jours de bougies 15 min suffisent). Renvoie (états triés, sans données)."""
    out, miss = [], [f"{s} (pas tradée)" for s in syms if s in NO_TRADE]
    syms = [s for s in syms if s not in NO_TRADE]
    with ThreadPoolExecutor(workers) as pool:
        futs = [(s, pool.submit(_coin, s, 10)) for s in syms]
        for i, (s, fu) in enumerate(futs):
            try:
                out.append(fu.result()[3])
            except Exception as e:
                miss.append(f"{s} ({str(e)[:100] or type(e).__name__})")
            if progress: progress((i + 1) / len(futs), f"{i + 1}/{len(futs)} cryptos lues")
    S = pd.DataFrame(out)
    if len(S): S = S.sort_values(["code", "proche"]).reset_index(drop=True)
    return S, miss


def run(syms, days=DAYS, progress=None, workers=6, decal=0, tf=15):
    """tf : bougies de la divergence (15 ou 30 min). Renvoie (trades, à surveiller, cryptos sans données, historique en jours)."""
    parts, live, miss, hist, done = [], [], [], {}, 0
    miss += [f"{s} (pas tradée)" for s in syms if s in NO_TRADE]
    syms = [s for s in syms if s not in NO_TRADE]
    with ThreadPoolExecutor(workers) as pool:
        futs = [(s, pool.submit(_coin, s, days, decal, tf)) for s in syms]
        for s, fu in futs:
            try:
                out = fu.result()
                if len(out[0]): parts.append(out[0])
                live += out[1]; hist[s] = out[2]
            except Exception as e:                            # raison affichée dans le rapport
                miss.append(f"{s} ({str(e)[:100] or type(e).__name__})")
            done += 1
            if progress: progress(done, len(futs))
    T = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if decal: live = []                                   # période passée : rien « à faire aujourd'hui »
    if len(T):
        mid = T.t.min() + (T.t.max() - T.t.min()) / 2
        T["période"] = np.where(T.t < mid, "A", "B")
    return T, pd.DataFrame(live), miss, hist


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


def _dur(hh):
    """Durée en heures → « 15 min », « 2 h », « 3 j 4 h »."""
    if hh < 1: return f"{hh * 60:.0f}\u00a0min"     # espace insécable : pas confondu avec l'unité des bougies (report)
    if hh < 48: return f"{hh:.0f} h"
    return f"{hh // 24:.0f} j {hh % 24:.0f} h"


def report(V, live, miss, hist, tf=15):
    """tf : unité des bougies de la divergence ; le texte est écrit pour 15 min et adapté pour 30 min."""
    rep = _report(V, live, miss, hist)
    if tf == 15: return rep
    rep = rep.replace("creux 2 de 30 min à 4 h après", "creux 2 de 1 h à 4 h après")
    rep = rep.replace("bougie d'achat - 15 min", f"bougie d'achat - {tf} min")
    return rep.replace("15 min", f"{tf} min").replace("15 MIN", f"{tf} MIN")


def _slip(X, k):
    """€ pour 10 € risqués avec 0,2 % de plus perdu à chaque ordre (écart achat / vente sur une petite crypto après un crash)."""
    q = (1 + X[f"r{k}"] / 100) * (1 + COST) / (1 - COST)          # prix de sortie / prix d'achat
    adj = lambda x: x * (1 - COST - SLIP) / (1 + COST + SLIP) - 1
    return _agg(pd.DataFrame({"e": adj(q) / -adj(X.S / X.E) * 10}), "e")


def _ligne(X, k, lab, need=None):
    """Une ligne de résultat en € pour 10 € risqués : tout, A, B, durée, avec glissement."""
    if not len(X) or f"e{k}" not in X: return f"   • {lab} : pas de trade"
    A, B, g = _agg(X[X["période"] == "A"], f"e{k}"), _agg(X[X["période"] == "B"], f"e{k}"), _agg(X, f"e{k}")
    if not g["n"]: return f"   • {lab} : pas de trade"
    ok = A["n"] >= MIN_N and B["n"] >= MIN_N
    flag = "⭐" if ok and A["m"] > 0 and B["m"] - B["marge"] > 0 else "✅" if ok and A["m"] > 0 and B["m"] > 0 else "•"
    mg = lambda G: f" ± {G['marge']:.2f}" if np.isfinite(G["marge"]) else ""
    fa = f"{A['m']:+.2f} € ({A['win']:.0f} % gagnants, {A['n']})" if A["n"] else "pas de trade"
    fb = f"{B['m']:+.2f}{mg(B)} € ({B['win']:.0f} % gagnants, {B['n']})" if B["n"] else "pas de trade"
    es = _slip(X, k)
    du = X[f"d{k}"].median()
    return (f"   {flag} {lab}{f' (il faut {need:.0f} %)' if need else ''} : tout {g['m']:+.2f}{mg(g)} € ({g['n']} trades, "
            f"{g['win']:.0f} % gagnants) · A {fa} · B {fb}" + (f" · durée médiane {_dur(du)}" if np.isfinite(du) else "")
            + f" · avec 0,2 % de glissement : {es['m']:+.2f} €"
            + (f" · {(X.mmix == 'moitié').mean() * 100:.0f} % ont touché +5 % puis le stop (≈ 0 €, comptés non gagnants)"
               if k == "mix" and "mmix" in X else ""))


def _slipv(X, k):
    """€ pour 10 € risqués avec un glissement par ordre qui dépend du volume 24 h de la crypto à l'achat (SLIP_VOL)."""
    sl = slip_of(X.vol24)
    q = (1 + X[f"r{k}"].to_numpy() / 100) * (1 + COST) / (1 - COST)
    adj = lambda x: x * (1 - COST - sl) / (1 + COST + sl) - 1
    return pd.Series(adj(q) / -adj((X.S / X.E).to_numpy()) * 10, index=X.index)


NERV_LAB = ("moins agitées", "normales", "plus agitées")       # que d'habitude


def nerv_lines(X, k, lab):
    """Test agitation (20/12) : trades coupés en 3 groupes de même taille selon l'agitation AVANT l'achat (24 h ÷ 7 jours) ;
    € pour 10 € risqués, avec un glissement selon le volume. Règle fixée avant les résultats : plus agitées − moins agitées > sa marge."""
    X = X[X.nerv.notna() & X[f"e{k}"].notna()]
    if len(X) < 3 * 10: return [f"   {lab} : trop peu de trades ({len(X)})"]
    X = X.assign(_g=pd.qcut(X.nerv.rank(method="first"), 3, labels=NERV_LAB), _s=_slipv(X, k))
    L, G = [f"   {lab} ({len(X)} trades)"], {}
    for g, Y in X.groupby("_g", observed=True):
        a, b = _agg(Y, f"e{k}"), _agg(Y, "_s"); G[g] = b
        L.append(f"   • {g} (24 h ÷ 7 jours : ×{Y.nerv.min():.2f} à ×{Y.nerv.max():.2f}, volume 24 h médian "
                 f"{Y.vol24.median() / 1e6:.0f} M$) : {a['m']:+.2f} ± {a['marge']:.2f} € · avec glissement selon le volume "
                 f"{b['m']:+.2f} ± {b['marge']:.2f} € · {a['n']} trades, {a['win']:.0f} % gagnants, "
                 f"{(Y[f'm{k}'] == 'stop').mean() * 100:.0f} % stoppés")
    d = G["plus agitées"]["m"] - G["moins agitées"]["m"]
    mg = float(np.hypot(G["plus agitées"]["marge"], G["moins agitées"]["marge"]))
    vd = ("✅ plus agitées MEILLEURES, au-delà de la marge" if d - mg > 0 else "❌ plus agitées MOINS bonnes, au-delà de la marge"
          if d + mg < 0 else "≈ pas de différence nette (dans la marge d'erreur)")
    L.append(f"   ➜ plus agitées − moins agitées (avec glissement) : {d:+.2f} ± {mg:.2f} € par trade · {vd}")
    return L


def _report(V, live, miss, hist):
    if not len(V): return "Aucun trade : pas de données ou pas de signal." + ("\nSans données : " + " · ".join(miss) if miss else "")
    T = V[V["var"] == "base"].copy()
    F = V[V["var"] == "ch20"].copy()
    a, b = V.t.min().tz_convert(TZ), V.t.max().tz_convert(TZ)
    L = [f"📉 RSI 1 h < 30 + DIVERGENCE 15 MIN · {len(hist)} cryptos · {a:%d/%m/%y} → {b:%d/%m/%y} · {len(F)} trades 🔥, "
         f"{len(T)} trades signal simple",
         "Signal : clôture 1 h avec RSI < 30, puis dans les 48 h une divergence haussière RSI 15 min sur les clôtures (creux 1 avec RSI "
         "15 min < 30 pendant que le RSI 1 h est encore sous 30, creux 2 de 30 min à 4 h après, plus bas ou au plus +0,5 %, RSI d'au "
         "moins 3 points plus haut, sans RSI > 50 entre les deux) → achat à la clôture du creux 2. Stop −5 % (alarme puis vente au "
         "marché), objectif en ordre limite, pas de limite de temps, 0,1 % par ordre. € = gagnés ou perdus par trade pour 10 € "
         "risqués. A = 1re moitié de la période, B = 2de moitié. ✅ = positif sur A et B (30 trades minimum chacun) ; ⭐ = B positif "
         "même au bas de sa marge.", ""]
    # ---- la règle 🔥 ----
    L.append(f"🔥 RÈGLE GROSSE CHUTE : achat au creux 2 seulement si sa clôture est au moins {CHUTE} % sous le plus haut des 24 h. "
             "Choisie sur le top 200 des 12 derniers mois du 14/12/26 : ne la juge que sur la période de contrôle ou hors du top 200.")
    if len(F):
        for t in TARGETS:
            L.append(_ligne(F, _k(t), f"+{_p(t)} %", be(t)))
        L.append("   ➜ " + _ligne(F, "mix", "moitié +5 % / moitié +10 % (la règle suivie)").strip())
        g = _agg(F, "emix")
        if g["n"] >= 2 * MIN_N:
            vd = ("positive même au bas de la marge" if g["m"] - g["marge"] > 0 else
                  "positive, mais la marge d'erreur va sous zéro" if g["m"] > 0 else "pas positive : ne pas la trader")
            L.append(f"   VERDICT : {g['m']:+.2f} ± {g['marge']:.2f} € par trade pour 10 € risqués, {vd}.")
        else:
            L.append("   VERDICT : pas assez de trades pour conclure (60 au moins).")
    else:
        L.append("   aucun trade")
    # ---- le signal simple, pour comparer ----
    L += ["", "SIGNAL SIMPLE (sans condition de chute, pour comparer : il perd après frais dans tous les tests)"]
    for t in MAIN:
        L.append(_ligne(T, _k(t), f"+{_p(t)} %", be(t)))
    # ---- tableaux de chute ----
    if len(T) and T.chute.notna().any():
        L += ["", "TAILLE DE LA CHUTE AVANT LE SIGNAL (du plus haut des 24 h d'avant à la clôture du creux 2, connue avant l'achat ; "
                  "signal simple, stop −5 % ; « remonte » = plus haut atteint après l'achat avant le stop −5 %, sur 48 h au plus)"]
        T["_c"] = pd.cut(T.chute, [-np.inf, -30, -20, -10, np.inf], right=False,
                         labels=["chute de 30 % ou plus", "chute de 20 à 30 %", "chute de 10 à 20 %", "chute de moins de 10 %"])
        for z, X in T.groupby("_c", observed=True):
            rb = X.reb.dropna()
            pr = " · ".join(f"+{p_} % atteint {(rb >= p_).mean() * 100:.0f} %" for p_ in (2, 3, 5, 10)) if len(rb) else "–"
            L.append(f"• {z} ({len(X)} trade{'s' if len(X) > 1 else ''}, plus haut des 24 h atteint {_dur(X.dchute.median())} avant "
                     f"en médiane, {', '.join(sorted(X.crypto.value_counts().index[:5]))}{'…' if X.crypto.nunique() > 5 else ''})")
            L.append("   " + _grp("", "objectif +2 %", X, "e2", "€").strip())
            L.append("   " + _grp("", "objectif +5 %", X, "e5", "€").strip())
            if len(rb):
                L.append(f"   remonte avant le stop : médiane +{rb.median():.1f} % (atteint en {_dur(X.treb.median())}) · {pr}")
    if "nerv" in V:
        L += ["", "🧪 TEST AGITATION (20/12) : agitation = amplitude moyenne d'une heure (plus haut − plus bas) sur les 24 h AVANT "
                  "l'achat ÷ la même sur les 7 jours avant (×1,5 = 50 % plus agitée que d'habitude ; les 24 h comprennent la chute). "
                  "Trades coupés en 3 groupes de même taille. Glissement par ordre : 0,1 % si volume 24 h ≥ 50 M$, 0,2 % de "
                  "10 à 50 M$, 0,4 % sous 10 M$ (volume d'une seule plateforme : prudent). Règle fixée avant les résultats : les "
                  "plus agitées doivent battre les moins agitées d'au moins la marge d'erreur, avec glissement, dans les 4 tests (top 300 et "
                  "301-500, 12 derniers mois et contrôle) ou une fois regroupés, sans changer de sens."]
        L += nerv_lines(F, "mix", "🔥 règle grosse chute, moitié +5 % / moitié +10 %")
        L += nerv_lines(T, "5", "signal simple, objectif +5 % (pour comparer)")
    if miss: L += ["", "Sans données (crypto exclue du test) : " + " · ".join(miss)]
    return "\n".join(L)
