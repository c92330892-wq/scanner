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


def firings(df, btc, a, b, bar_min=5):
    """Tous les allumages des signaux haussiers entre les bougies a et b : [(nom, bougie)]."""
    n = len(df); a = max(1, a)
    cl, e20, e50, e200, r = (df[c].to_numpy() for c in ("close", "EMA20", "EMA50", "EMA200", "RSI"))
    vol = df.volume.to_numpy(); h1 = 60 // bar_min
    med = pd.Series(vol).rolling(50).median().shift(1).to_numpy()
    out = []
    for d in setups.divergences(df, hours=(n - a) * bar_min / 60 + 1, bar_min=bar_min):
        k = df.index.get_loc(d["entrée"])
        if a <= k <= b: out.append(("divergence RSI haussière", k))
    masks = [("EMA20 passe au-dessus de l'EMA50", e20 > e50), ("clôture au-dessus de l'EMA200", cl > e200),
             ("RSI au-dessus de 60", r > 60), ("volume ≥ 3 × la normale", vol >= 3 * med)]
    net = _net_roll(df, h1)
    if net is not None: masks.append(("spot acheteur (1 h, achats − ventes ≥ +10 %)", net >= 10))
    if btc is not None:
        bc = btc.close.reindex(df.index).ffill().to_numpy()
        rel = (cl / np.roll(cl, h1) - bc / np.roll(bc, h1)) * 100
        rel[:h1] = np.nan
        masks.append(("plus fort que BTC (≥ +1 point en 1 h)", rel >= 1))
    for name, m in masks:
        out += [(name, k) for k in range(a, b + 1) if m[k] and not m[k - 1]]
    for name, S in (("croisement (ton setup)", detect_cross(df)), ("double signal (ton setup)", detect_double(df))):
        out += [(name, x["conf"]) for x in S if a <= x["conf"] <= b]
    return sorted(out, key=lambda x: x[1])


def events(df, btc, i, j, bar_min=5):
    """Premier allumage de chaque signal entre 3 h avant le plus bas et le sommet."""
    seen, out = set(), []
    for name, k in firings(df, btc, i - BEFORE_H * 60 // bar_min, j, bar_min):
        if name not in seen: seen.add(name); out.append((name, k))
    return out


AHEAD_H = 6          # une alerte est « bonne » si une vraie hausse suit dans les 6 h


def target_pct(df, bar_min=5):
    """Hausse qui compte pour cette crypto : 3 × son mouvement habituel en 1 h (au moins 1 %)."""
    h1 = 60 // bar_min
    m = (df.close / df.close.shift(h1) - 1).abs().median() * 100
    return max(1.0, 3 * m) if np.isfinite(m) else 2.0


def reliability(df, btc, bar_min=5):
    """Sur tout l'historique chargé : pour chaque signal, combien de fois il s'est allumé et combien de fois une vraie
    hausse a suivi (+X % dans les 6 h avant de perdre X/2 %). « hasard » = même chose en entrant à n'importe quelle bougie."""
    X = target_pct(df, bar_min); H = AHEAD_H * 60 // bar_min
    hi, lo, cl = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    n = len(df); a = 250; b = n - 1 - H
    if b <= a: return X, {}, (0, 0)
    def good(k):
        up, dn = cl[k] * (1 + X / 100), cl[k] * (1 - X / 200)
        for t in range(k + 1, k + H + 1):
            if lo[t] <= dn: return False
            if hi[t] >= up: return True
        return False
    out = {}
    for name, k in firings(df, btc, a, b, bar_min):
        x = out.setdefault(name, [0, 0]); x[0] += 1; x[1] += good(k)
    base = [good(k) for k in range(a, b + 1)]
    return X, out, (len(base), sum(base))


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
    D = data.many_candles(need, tf, max(1000, (LOOK_H + BEFORE_H + 30) * 60 // bar_min))   # ~3,5 jours en M5 pour compter les fausses alertes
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
        X, rel_, base = reliability(df, None if s == "BTC" else btc, bar_min)
        out.append({"fiab": rel_, "base": base, "X %": X, "crypto": s, "prix": price, "bas": lo, "t bas": df.index[i], "haut": hi, "t haut": df.index[j], "hausse %": g,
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


def reliability_table(R):
    """Toutes cryptos ensemble : allumages, suivis d'une vraie hausse, et taux au hasard."""
    ok = [r for r in R if "erreur" not in r and r.get("fiab") is not None]
    if not ok: return pd.DataFrame()
    agg = {}
    for r in ok:
        for name, (k, g) in r["fiab"].items():
            x = agg.setdefault(name, [0, 0]); x[0] += k; x[1] += g
    nb = sum(r["base"][0] for r in ok); gb = sum(r["base"][1] for r in ok)
    hz = gb / nb * 100 if nb else np.nan
    t = pd.DataFrame([{"signal": k, "allumé": v[0], "hausses": v[1], "réussite %": v[1] / v[0] * 100 if v[0] else np.nan}
                      for k, v in agg.items()])
    if not len(t): return t
    t["hasard %"] = hz
    # écart retenu s'il dépasse 10 points ET 2 marges d'erreur (sinon ça peut être le hasard du petit échantillon)
    p = hz / 100 if np.isfinite(hz) else 0.5
    marge = np.maximum(10, 2 * np.sqrt(p * (1 - p) / t["allumé"].clip(lower=1)) * 100)
    t["fiable ?"] = np.where(t["allumé"] < 15, "⚪ trop peu de cas",
                    np.where(t["réussite %"] >= hz + marge, "🟢 mieux que le hasard",
                    np.where(t["réussite %"] <= hz - marge, "🔴 moins bien que le hasard", "🟡 comme le hasard")))
    return t.sort_values("réussite %", ascending=False).reset_index(drop=True)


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
    T = reliability_table(R)
    if len(T):
        bm = {"5m": 5, "15m": 15, "1h": 60}.get(next((r["tf"] for r in R if "tf" in r), "5m"), 5)
        days = max((r["base"][0] for r in R if "base" in r), default=0) * bm / 1440
        L.append(f"\nFAUSSES ALERTES (≈ {days:.1f} j par crypto) : après chaque allumage, une vraie hausse a-t-elle suivi ? "
                 "(+X % dans les 6 h avant de perdre X/2 % ; X adapté à chaque crypto : "
                 + ", ".join(f"{r['crypto']} {r['X %']:.1f} %" for r in R if "X %" in r) + ")")
        for _, x in T.iterrows():
            L.append(f"  {x['fiable ?']} {x.signal} : {x['hausses']}/{x['allumé']} = {x['réussite %']:.0f} % (hasard {x['hasard %']:.0f} %)")
    S = summary(R)
    if len(S):
        L.append("\nBILAN : signal apparu tôt (avant le bas ou avec ≥ 75 % de la hausse encore à faire) chez combien de cryptos")
        for _, x in S.iterrows():
            L.append(f"  {x.signal} : tôt {x['tôt']}/{x.sur} · présent {x['présent']}/{x.sur} · hausse restante médiane {x['hausse restante médiane %']:.0f} %")
    return "\n".join(L).strip()
