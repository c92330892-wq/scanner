"""Photo horaire des positions Hyperliquid, lancée par GitHub Actions (.github/workflows/hlsnap.yml).

Hyperliquid ne garde pas l'historique des positions : on le construit. Toutes les heures on lit les positions des 500 plus
gros comptes et on compare avec la photo précédente. Pour chaque position encore ouverte on garde ses « tranches » :
quand elle a été ouverte ou augmentée, de combien (en coins) et à quel prix.
  - position nouvelle (compte déjà suivi)  → tranche à l'heure de la photo, au prix d'entrée ;
  - position augmentée                      → tranche de la partie ajoutée, au prix moyen de l'ajout ;
  - position réduite                        → toutes ses tranches réduites dans la même proportion ;
  - position fermée ou retournée            → ses tranches sont effacées (la nouvelle, dans l'autre sens, est une tranche) ;
  - compte qui entre dans la liste, ou tranche de plus de 30 jours → date inconnue (t vide : « ancienne »).
  - compte illisible à cette photo          → rien ne change pour lui (pas de fausse fermeture).
Une ouverture est datée à la photo qui la voit : jusqu'à environ 1 h de retard (plus si GitHub retarde la tâche).
Fichiers écrits dans le dossier donné (branche « data », dossier hl/) : tranches.csv.gz, positions.csv.gz, meta.json.
Ce script n'utilise ni streamlit ni clé : seulement l'API publique d'Hyperliquid."""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

INFO = "https://api.hyperliquid.xyz/info"
BOARD = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
N = 500                  # plus gros comptes (valeur du compte)
EXTRA = 300              # comptes sortis du top 500 mais avec des tranches récentes : encore suivis (au plus)
KEEP_DAYS = 30
KEY = ["compte", "coin", "côté"]
TR_COLS = KEY + ["t", "taille", "prix"]
POS_COLS = KEY + ["taille", "entrée", "liquidation", "levier"]

S = requests.Session()
S.headers["User-Agent"] = "scanner-hl-snapshot"


def _post(body):
    for att in range(5):
        try:
            r = S.post(INFO, json=body, timeout=20)
            if r.status_code == 429:
                time.sleep(10 * (att + 1)); continue
            if r.status_code == 200: return r.json()
        except Exception:
            pass
        time.sleep(2)
    return None


def board(n=N):
    r = S.get(BOARD, timeout=60); r.raise_for_status()
    rows = [(x.get("ethAddress"), float(x.get("accountValue") or 0)) for x in r.json().get("leaderboardRows", []) if x.get("ethAddress")]
    return [a for a, _v in sorted(rows, key=lambda t: -t[1])[:n]]


def fetch(addr):
    """Positions d'un compte, ou None si la lecture a échoué (≠ aucune position)."""
    j = _post({"type": "clearinghouseState", "user": addr})
    if not isinstance(j, dict) or "assetPositions" not in j: return None
    out = []
    for p in j["assetPositions"]:
        q = p.get("position") or {}
        try:
            sz, e = float(q.get("szi") or 0), float(q.get("entryPx") or "nan")
        except ValueError:
            continue
        if not sz or not np.isfinite(e) or e <= 0: continue
        lq = q.get("liquidationPx")
        out.append((addr, q.get("coin"), "long" if sz > 0 else "short", abs(sz), e,
                    float(lq) if lq not in (None, "") else np.nan, float((q.get("leverage") or {}).get("value") or np.nan)))
    return out


def _merge_old(tr):
    """Regroupe les tranches sans date d'une même position (taille additionnée, prix moyen pondéré)."""
    old = tr[tr.t.isna()]
    if not len(old): return tr
    g = old.assign(v=old.taille * old.prix).groupby(KEY, as_index=False).agg(taille=("taille", "sum"), v=("v", "sum"))
    g = g.assign(t=np.nan, prix=g.v / g.taille)[TR_COLS]
    return pd.concat([tr[tr.t.notna()], g], ignore_index=True)[TR_COLS]


def update(prev, tr, new, ok, tracked, t):
    """prev : positions de la photo d'avant ; tr : tranches ; new : positions lues maintenant (comptes `ok` seulement) ;
    tracked : comptes suivis à la photo d'avant ; t : heure de la photo (secondes). → (positions, tranches)."""
    ok = set(ok)
    keep_p = prev[~prev.compte.isin(ok)]                        # comptes illisibles cette fois : inchangés
    keep_t = tr[~tr.compte.isin(ok)]
    P = prev.set_index(KEY)
    T = {k: g for k, g in tr[tr.compte.isin(ok)].groupby(KEY)}
    out = []
    for r in new.itertuples(index=False):
        k = (r.compte, r.coin, r.côté)
        g = T.get(k)
        if k in P.index and (g is None or not len(g)):          # déjà vue mais sans tranche (ne devrait pas arriver) : ancienne
            g = pd.DataFrame([[*k, np.nan, float(P.at[k, "taille"]), float(P.at[k, "entrée"])]], columns=TR_COLS)
        if k in P.index:
            s0, e0 = float(P.at[k, "taille"]), float(P.at[k, "entrée"])
            ds = r.taille - s0
            if ds > 1e-9 * max(s0, 1e-12):                      # augmentée : la partie ajoutée, à son prix moyen
                px = (r.entrée * r.taille - e0 * s0) / ds
                if not np.isfinite(px) or px <= 0 or not (0.5 * r.entrée < px < 2 * r.entrée): px = r.entrée
                g = pd.concat([g, pd.DataFrame([[*k, t, ds, px]], columns=TR_COLS)])
            elif ds < 0:                                        # réduite : toutes les tranches au prorata
                g = g.assign(taille=g.taille * r.taille / g.taille.sum())
            out.append(g)
        else:                                                   # nouvelle (ou retournée) ; date inconnue si compte pas encore suivi
            out.append(pd.DataFrame([[*k, t if r.compte in tracked else np.nan, r.taille, r.entrée]], columns=TR_COLS))
    tr2 = pd.concat([keep_t, *out], ignore_index=True)[TR_COLS] if out or len(keep_t) else pd.DataFrame(columns=TR_COLS)
    tr2.loc[tr2.t < t - KEEP_DAYS * 86400, "t"] = np.nan        # plus de 30 jours : « ancienne »
    p2 = pd.concat([keep_p, new[POS_COLS]], ignore_index=True)[POS_COLS]
    return p2, _merge_old(tr2.astype({"t": float, "taille": float, "prix": float}))


def _read(path, cols):
    try:
        return pd.read_csv(path)[cols]
    except Exception:
        return pd.DataFrame(columns=cols)


def main(d):
    os.makedirs(d, exist_ok=True)
    t = float(int(time.time()))
    prev, tr = _read(f"{d}/positions.csv.gz", POS_COLS), _read(f"{d}/tranches.csv.gz", TR_COLS)
    try:
        meta = json.load(open(f"{d}/meta.json"))
    except Exception:
        meta = {}
    top = board()
    if len(top) < 100: sys.exit(f"classement trop court ({len(top)})")
    recent = tr[tr.t.notna() & ~tr.compte.isin(top)].groupby("compte").t.max().sort_values(ascending=False)
    accts = top + list(recent.index[:EXTRA])
    with ThreadPoolExecutor(2) as pool:                          # ≈ 2 lectures / s : sous la limite de 1200 « poids » / min
        res = list(pool.map(lambda a: (time.sleep(0.4), fetch(a))[1], accts))
    ok = [a for a, r in zip(accts, res) if r is not None]
    if len(ok) < 0.5 * len(accts): sys.exit(f"trop de comptes illisibles ({len(accts) - len(ok)}/{len(accts)})")
    new = pd.DataFrame([x for r in res if r for x in r], columns=POS_COLS)
    p2, tr2 = update(prev, tr, new, ok, set(meta.get("comptes", [])), t)
    p2, tr2 = p2[p2.compte.isin(accts)], tr2[tr2.compte.isin(accts)]   # comptes plus suivis : oubliés
    mids = _post({"type": "allMids"}) or {}
    p2.to_csv(f"{d}/positions.csv.gz", index=False)
    tr2.to_csv(f"{d}/tranches.csv.gz", index=False)
    json.dump({"t": t, "debut": meta.get("debut", t), "photos": meta.get("photos", 0) + 1, "comptes": accts,
               "illisibles": len(accts) - len(ok), "mids": {k: v for k, v in mids.items() if not k.startswith("@")}},
              open(f"{d}/meta.json", "w"))
    print(f"{len(ok)}/{len(accts)} comptes, {len(p2)} positions, {int(tr2.t.notna().sum())} tranches datées")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "hl")
