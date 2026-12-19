"""Onglet « Longs / Shorts » : vraies positions perp Hyperliquid des plus gros comptes, par tranche de prix.

Hyperliquid est sur une blockchain : les positions de chaque compte sont publiques (taille, prix d'entrée, levier, prix de
liquidation). On lit la liste des comptes du classement Hyperliquid, on garde les N plus gros (valeur du compte), puis
on lit leurs positions (« clearinghouseState »). Une seule lecture donne toutes les cryptos.
Limites : seulement les plus gros comptes (pas tout le marché), seulement Hyperliquid, et la photo de maintenant (pas
d'historique). Une position en marge croisée bien couverte n'a pas de prix de liquidation (Hyperliquid renvoie null)."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import SESSION

INFO = "https://api.hyperliquid.xyz/info"
BOARD = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
N_ACCOUNTS = 500


def _post(body, timeout=20):
    """POST à l'API info d'Hyperliquid, avec patience si trop de requêtes (1200 « poids » par minute)."""
    for att in range(4):
        try:
            r = SESSION.post(INFO, json=body, timeout=timeout)
            if r.status_code == 429:
                time.sleep(5 * (att + 1)); continue
            if r.status_code != 200: return None
            return r.json()
        except Exception:
            time.sleep(1)
    return None


def accounts(n=N_ACCOUNTS):
    """Adresses des n plus gros comptes du classement Hyperliquid (valeur du compte)."""
    r = SESSION.get(BOARD, timeout=40)
    if r.status_code != 200: raise RuntimeError(f"classement Hyperliquid indisponible (HTTP {r.status_code}) : réessaie dans une minute.")
    rows = r.json().get("leaderboardRows", [])
    rows = [(x.get("ethAddress"), float(x.get("accountValue") or 0)) for x in rows if x.get("ethAddress")]
    return [a for a, _v in sorted(rows, key=lambda t: -t[1])[:n]]


def _positions(addr):
    j = _post({"type": "clearinghouseState", "user": addr})
    out = []
    for p in (j or {}).get("assetPositions", []):
        q = p.get("position") or {}
        try:
            sz = float(q.get("szi") or 0)
        except ValueError:
            continue
        if not sz: continue
        lq = q.get("liquidationPx")
        out.append({"compte": addr, "coin": q.get("coin"), "côté": "long" if sz > 0 else "short", "taille": abs(sz),
                    "entrée": float(q.get("entryPx") or np.nan), "liquidation": float(lq) if lq not in (None, "") else np.nan,
                    "levier": float((q.get("leverage") or {}).get("value") or np.nan),
                    "encore ouvert $": float(q.get("positionValue") or 0)})
    return out


def load(n=N_ACCOUNTS, workers=4, progress=None):
    """(toutes les positions des n plus gros comptes, prix actuels par coin, nombre de comptes lus)."""
    say = progress or (lambda *a: None)
    say(0.02, "Classement Hyperliquid…")
    addrs = accounts(n)
    if not addrs: raise RuntimeError("classement Hyperliquid vide : réessaie dans une minute.")
    rows, done = [], 0
    with ThreadPoolExecutor(workers) as pool:
        for res in pool.map(_positions, addrs):
            rows += res; done += 1
            if done % 10 == 0: say(0.05 + 0.9 * done / len(addrs), f"Positions des comptes {done}/{len(addrs)}")
    mids = _post({"type": "allMids"}) or {}
    say(1.0, "Terminé")
    P = pd.DataFrame(rows, columns=["compte", "coin", "côté", "taille", "entrée", "liquidation", "levier", "encore ouvert $"])
    return P, {k: float(v) for k, v in mids.items() if not k.startswith("@")}, len(addrs)


def coin_of(sym, coins):
    """Nom Hyperliquid de la crypto tapée : PEPE → kPEPE (cotée par 1000 sur Hyperliquid), sinon le même nom."""
    if sym in coins: return sym, 1
    for pre, k in (("k", 1000), ("1000", 1000)):
        if pre + sym in coins: return pre + sym, k
    return None, 1


def nice_step(lo, hi, n=30):
    """Pas de prix « rond » (1, 2, 2,5, 5 × 10^k) pour environ n tranches entre lo et hi."""
    raw = max(hi - lo, abs(hi) * 1e-3) / n
    k = 10 ** np.floor(np.log10(raw))
    return float(min((m * k for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw)))


def buckets(P, col, step):
    """Montant des positions par tranche de prix (col = « entrée » ou « liquidation ») : DataFrame prix bas, short $, long $."""
    X = P[(P["encore ouvert $"] > 0) & P[col].notna()]
    if not len(X): return pd.DataFrame(columns=["prix", "short", "long"])
    b = np.round(np.floor(X[col] / step) * step, 10)
    T = X.assign(b=b).pivot_table(index="b", columns="côté", values="encore ouvert $", aggfunc="sum", fill_value=0.0)
    for c in ("short", "long"):
        if c not in T: T[c] = 0.0
    full = np.round(np.arange(T.index.min(), T.index.max() + step / 2, step), 10)
    T = T.reindex(full, fill_value=0.0) if len(full) <= 400 else T
    return T.rename_axis("prix").reset_index()[["prix", "short", "long"]]


# ---------- historique : photos horaires faites par GitHub Actions (hlsnap.py), lues sur la branche « data » ----------
HIST = "https://raw.githubusercontent.com/c92330892-wq/scanner/data/hl/"
KEY = ["compte", "coin", "côté"]
PERIODS = {"Toutes les positions ouvertes": None, "Ouvertes ces 24 h": 24, "Ouvertes ces 7 jours": 24 * 7, "Ouvertes ces 30 jours": 24 * 30}


def history():
    """(tranches, meta) des photos horaires : quand chaque position encore ouverte a été ouverte ou augmentée, et à quel prix."""
    import io
    m = SESSION.get(HIST + "meta.json", timeout=30)
    if m.status_code == 404: raise RuntimeError("historique pas encore créé : la première photo horaire n'a pas encore tourné.")
    if m.status_code != 200: raise RuntimeError(f"historique illisible (HTTP {m.status_code}) : réessaie dans une minute.")
    r = SESSION.get(HIST + "tranches.csv.gz", timeout=60)
    if r.status_code != 200: raise RuntimeError(f"historique illisible (HTTP {r.status_code}) : réessaie dans une minute.")
    return pd.read_csv(io.BytesIO(r.content), compression="gzip"), m.json()


def recent(P, tr, mids, since):
    """Parts des positions ENCORE OUVERTES (photo P de maintenant) ouvertes ou augmentées depuis `since` (secondes),
    au format de P : entrée = prix de la tranche, liquidation/levier = ceux de la position, montant au prix actuel.
    Si la position a été réduite depuis la dernière photo, ses tranches sont réduites au prorata ; si elle a grossi depuis,
    la partie ajoutée n'est pas encore datée (prochaine photo)."""
    cols = list(P.columns)
    tot = tr.groupby(KEY, as_index=False).taille.sum().rename(columns={"taille": "tot"})
    R = tr[tr.t.notna() & (tr.t >= since)].merge(tot, on=KEY) \
        .merge(P[KEY + ["taille", "liquidation", "levier"]].rename(columns={"taille": "live"}), on=KEY)
    if not len(R): return P.iloc[0:0]
    sz = R.taille * (R.live / R.tot).clip(upper=1.0)
    px = R.coin.map(mids).astype(float)
    return pd.DataFrame({"compte": R.compte, "coin": R.coin, "côté": R["côté"], "taille": sz, "entrée": R.prix,
                         "liquidation": R.liquidation, "levier": R.levier, "encore ouvert $": sz * px})[cols]
