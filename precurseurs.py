"""Qu'est-ce qui annonçait la hausse ? Pour quelques cryptos, on repère la plus forte hausse des dernières 24 h
(du plus bas au plus haut, en M5), puis on regarde quels indicateurs se sont allumés avant ou au début du mouvement,
et ce qui a prévenu de la rechute après le sommet. Tout est calculé avec ce qui était connu à chaque bougie."""
import numpy as np
import pandas as pd

import flows
import setups
from monsetup import detect_cross, detect_double

DEFAULT = "AERO INJ ETH BTC XRP AVAX"
TZ = "Europe/Paris"
LOOK_H = 24          # on cherche la hausse dans les 24 dernières heures
BEFORE_H = 3         # indicateurs regardés à partir de 3 h avant le plus bas


def _move(df, hours=LOOK_H, bar_min=5):
    """Plus forte hausse plus bas → plus haut dans la fenêtre : (i_bas, j_haut, hausse %)."""
    n = len(df); s = max(0, n - hours * 60 // bar_min)
    lo, hi = df.low.to_numpy()[s:], df.high.to_numpy()[s:]
    best, bi, bj, m, mi = 0.0, 0, 0, lo[0], 0
    for j in range(1, len(hi)):
        g = hi[j] / m - 1                       # le plus bas doit précéder la bougie du sommet
        if g > best: best, bi, bj = g, mi, j
        if lo[j] < m: m, mi = lo[j], j
    return s + bi, s + bj, best * 100


def _first(mask, a, b):
    """Première bougie de [a, b] où mask est vrai (et ne l'était pas juste avant), ou None."""
    for k in range(max(a, 1), b + 1):
        if mask[k] and not mask[k - 1]: return k
    return None


def _net_roll(df, bars):
    if "buy_usd" not in df or df.buy_usd.isna().all(): return None
    v = df.vol_usd.rolling(bars).sum(); b = df.buy_usd.rolling(bars).sum()
    return ((2 * b - v) / v * 100).to_numpy()


def events(df, btc, i, j, bar_min=5):
    """Signaux haussiers allumés entre 3 h avant le plus bas et le sommet : [(nom, bougie)]."""
    n = len(df); a = max(1, i - BEFORE_H * 60 // bar_min)
    cl, e20, e50, e200, r = (df[c].to_numpy() for c in ("close", "EMA20", "EMA50", "EMA200", "RSI"))
    vol = df.volume.to_numpy(); h1 = 60 // bar_min
    med = pd.Series(vol).rolling(50).median().shift(1).to_numpy()
    out = []
    for d in setups.divergences(df, hours=(n - a) * bar_min / 60 + 1, bar_min=bar_min):
        k = df.index.get_loc(d["entrée"])
        if a <= k <= j: out.append(("divergence RSI haussière", k)); break
    for name, m in (("EMA20 passe au-dessus de l'EMA50", e20 > e50), ("clôture au-dessus de l'EMA200", cl > e200),
                    ("RSI au-dessus de 60", r > 60), ("volume ≥ 3 × la normale", vol >= 3 * med)):
        k = _first(m, a, j)
        if k is not None: out.append((name, k))
    for name, S in (("croisement (ton setup)", detect_cross(df)), ("double signal (ton setup)", detect_double(df))):
        k = next((s["conf"] for s in S if a <= s["conf"] <= j), None)
        if k is not None: out.append((name, k))
    net = _net_roll(df, h1)
    if net is not None:
        k = _first(net >= 10, a, j)
        if k is not None: out.append(("spot acheteur (1 h, achats − ventes ≥ +10 %)", k))
    if btc is not None:
        b = btc.close.reindex(df.index).ffill().to_numpy()
        rel = (cl / np.roll(cl, h1) - b / np.roll(b, h1)) * 100
        rel[:h1] = np.nan
        k = _first(rel >= 1, a, j)
        if k is not None: out.append(("plus fort que BTC (≥ +1 point en 1 h)", k))
    return sorted(out, key=lambda x: x[1])


def warnings(df, j, bar_min=5):
    """Signaux de rechute entre 1 h avant le sommet et maintenant."""
    n = len(df); a = max(1, j - 60 // bar_min)
    cl, e20, e50, r = (df[c].to_numpy() for c in ("close", "EMA20", "EMA50", "RSI"))
    out = []
    k = next((x for x in range(a, j + 1) if r[x] >= 75), None)
    if k is not None: out.append(("RSI ≥ 75 (étiré)", k))
    for name, m in (("clôture sous l'EMA20", cl < e20), ("EMA20 passe sous l'EMA50", e20 < e50)):
        k = _first(m, j, n - 1)
        if k is not None: out.append((name, k))
    net = _net_roll(df, 60 // bar_min)
    if net is not None:
        k = _first(net <= -10, a, n - 1)
        if k is not None: out.append(("spot vendeur (1 h, achats − ventes ≤ −10 %)", k))
    return sorted(out, key=lambda x: x[1])


def run(syms, tf="5m", with_flows=True, progress=None):
    import data
    say = progress or (lambda *a: None)
    bar_min = data.TF_MIN[tf]
    need = list(dict.fromkeys(list(syms) + ["BTC"]))
    say(0.05, "Bougies…")
    D = data.many_candles(need, tf, (LOOK_H + BEFORE_H + 30) * 60 // bar_min)
    FL = {}
    if with_flows:
        FL = flows.fetch_all([s for s in syms if s in D], pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3),
                             progress=lambda i, k: say(0.3 + 0.6 * i / k, f"Flux futures / Corée {i}/{k}"))
    btc = setups.enrich(D["BTC"][0]) if "BTC" in D else None
    out = []
    for s in syms:
        if s not in D: out.append({"crypto": s, "erreur": "pas de données"}); continue
        df, price = D[s]; df = setups.enrich(df)
        i, j, g = _move(df, bar_min=bar_min)
        lo, hi = df.low.iat[i], df.high.iat[j]
        ev = []
        for name, k in events(df, None if s == "BTC" else btc, i, j, bar_min):
            p = df.close.iat[k]
            ev.append({"signal": name, "heure": df.index[k], "minutes vs bas": (k - i) * bar_min, "prix": p,
                       "hausse restante %": (hi - p) / (hi - lo) * 100 if hi > lo else np.nan})
        wn = [{"signal": name, "heure": df.index[k], "minutes vs sommet": (k - j) * bar_min, "prix": df.close.iat[k],
               "baisse depuis sommet %": (df.close.iat[k] / hi - 1) * 100} for name, k in warnings(df, j, bar_min)]
        close_h = pd.Series(df.close.to_numpy(), index=df.index + pd.Timedelta(minutes=bar_min))
        F = dict(FL.get(s) or {}, _usdt=FL.get("_usdt")) if with_flows else None
        snap = {}
        if with_flows:
            for lab, k in (("3 h avant le bas", max(0, i - 180 // bar_min)), ("au plus bas", i),
                           ("1 h après le bas", min(len(df) - 1, i + 60 // bar_min)), ("au sommet", j)):
                snap[lab] = flows.at_signal(F, df, k, bar_min, close_h)
        bb = None
        if btc is not None and s != "BTC":
            b = btc.close
            bi = b.index.searchsorted(df.index[i]); bj = b.index.searchsorted(df.index[j])
            if 0 < bi < len(b) and bj < len(b): bb = (b.iat[bj] / b.iat[bi] - 1) * 100
        out.append({"crypto": s, "prix": price, "bas": lo, "t bas": df.index[i], "haut": hi, "t haut": df.index[j], "hausse %": g,
                    "depuis le sommet %": (price / hi - 1) * 100, "BTC pendant %": bb, "signaux": pd.DataFrame(ev),
                    "alertes": pd.DataFrame(wn), "flux": pd.DataFrame(snap).T if snap else None, "tf": tf})
    say(1.0, "Terminé")
    return out


def summary(R):
    """Pour chaque signal : chez combien de cryptos il est apparu tôt (avant le bas ou avec ≥ 75 % de la hausse restante)."""
    rows = {}
    ok = [r for r in R if "erreur" not in r]
    for r in ok:
        for _, e in r["signaux"].iterrows():
            x = rows.setdefault(e.signal, {"signal": e.signal, "présent": 0, "tôt": 0, "restant": []})
            x["présent"] += 1; x["restant"].append(e["hausse restante %"])
            if e["minutes vs bas"] <= 0 or e["hausse restante %"] >= 75: x["tôt"] += 1
    if not rows: return pd.DataFrame()
    t = pd.DataFrame(rows.values())
    t["hausse restante médiane %"] = t.pop("restant").map(np.nanmedian)
    t["sur"] = len(ok)
    return t.sort_values(["tôt", "hausse restante médiane %"], ascending=False).reset_index(drop=True)


FL_SHOW = ("spot net 1 h %", "OI 4 h %", "L/S comptes", "acheteurs futures 4 h %", "liq shorts 4 h %", "funding %", "prime KR %")


def text(R):
    L = []
    t = lambda x: x.tz_convert(TZ).strftime("%d/%m %H:%M")
    for r in R:
        if "erreur" in r: L.append(f"\n{r['crypto']} : {r['erreur']}"); continue
        L.append(f"\n{r['crypto']} · hausse {r['hausse %']:+.1f} % du {t(r['t bas'])} ({r['bas']:.6g}) au {t(r['t haut'])} ({r['haut']:.6g})"
                 + (f" · BTC pendant ce temps {r['BTC pendant %']:+.1f} %" if r["BTC pendant %"] is not None else "")
                 + f" · maintenant {r['depuis le sommet %']:+.1f} % sous le sommet")
        if len(r["signaux"]):
            L.append("  Signaux avant / pendant la hausse (minutes par rapport au plus bas · % de la hausse qu'il restait) :")
            for _, e in r["signaux"].iterrows():
                L.append(f"   {t(e.heure)} ({e['minutes vs bas']:+.0f} min) {e.signal} · prix {e.prix:.6g} · reste {e['hausse restante %']:.0f} %")
        else:
            L.append("  Aucun signal avant le sommet.")
        if len(r["alertes"]):
            L.append("  Après le sommet (minutes par rapport au sommet · baisse depuis le sommet) :")
            for _, e in r["alertes"].iterrows():
                L.append(f"   {t(e.heure)} ({e['minutes vs sommet']:+.0f} min) {e.signal} · {e['baisse depuis sommet %']:+.1f} %")
        F = r["flux"]
        if F is not None and len(F):
            L.append("  Flux (3 h avant le bas | au bas | 1 h après | au sommet) :")
            for c in FL_SHOW:
                if c in F and F[c].notna().any():
                    L.append(f"   {c} : " + " | ".join("–" if pd.isna(v) else f"{v:+.3g}" for v in F[c]))
    S = summary(R)
    if len(S):
        L.append("\nBILAN : signal apparu tôt (avant le bas ou avec ≥ 75 % de la hausse encore à faire) chez combien de cryptos")
        for _, x in S.iterrows():
            L.append(f"  {x.signal} : tôt {x['tôt']}/{x.sur} · présent {x['présent']}/{x.sur} · hausse restante médiane {x['hausse restante médiane %']:.0f} %")
    return "\n".join(L).strip()
