"""Qu'est-ce qui distingue les signaux qui partent de ceux qui échouent ?

Pour chaque signal (« croisement » : EMA serrées + croisement de l'EMA20 ; « double » : croisement + clôture au-dessus
des moyennes), on note ce qu'on savait au moment d'entrer (volume, volatilité,
écart des EMA, heure, BTC, distance à la résistance… et, en option, les flux : achats spot, futures, Corée — voir flows.py)
et ce qui s'est passé ensuite (hausse max en 4 h, résultat de la sortie du setup). Puis, critère par critère, on coupe les signaux en 3 groupes (bas / moyen / haut) et on compare.
Pour ne pas se faire piéger par le hasard, on le fait séparément sur la 1re et la 2e moitié de l'historique :
un critère n'est retenu que s'il donne le même résultat sur les deux moitiés.
"""
import numpy as np
import pandas as pd

import flows
import setups
from monsetup import detect_cross, detect_double, double_line, double_exit, two_step, target, resistances

FEATS = {
    "volume x": "volume de la bougie du croisement / volume normal (médiane 50 bougies)",
    "volatilité %": "ATR en % du prix",
    "écart EMA (ATR)": "écart EMA200 − EMA20 pendant la zone serrée (médiane), en ATR",
    "corps bougie (ATR)": "taille de la bougie du croisement, en ATR",
    "RSI": "RSI au croisement",
    "pente EMA200 %": "variation de l'EMA200 sur les 50 dernières bougies",
    "sous le haut 24 h %": "distance au plus haut des 24 dernières heures",
    "1re résistance %": "distance à la 1re résistance au-dessus (FVG ou ancien sommet)",
    "BTC 4 h %": "variation de BTC sur les 4 dernières heures",
    "liquidité 24 h M$": "volume échangé sur 24 h (millions $)",
    "heure (UTC)": "heure du signal",
    "déjà monté 4 h %": "hausse entre le plus bas des 4 dernières heures et l'entrée",
    "déjà monté (ATR)": "même chose, en ATR (tient compte de la volatilité de la crypto)",
}


SETUP_NAME = {"croisement": "croisement (sortie en 2 temps)", "double": "double signal (sortie double)"}


def all_feats(x):
    """Critères présents dans le tableau des cas (ceux des flux seulement s'ils ont été mesurés)."""
    return [f for f in list(FEATS) + list(flows.FLOW_FEATS) if f in x]


def collect(top_n=100, tf="5m", days=20, progress=None, only=None, setup="croisement", with_flows=False):
    """Rejoue le setup (« croisement » ou « double ») et mesure chaque signal. with_flows : ajoute les flux
    (spot, futures, Corée) connus au moment du signal (plus lent : historique Gate et Upbit à télécharger)."""
    import data
    say = progress or (lambda *a: None)
    bar_min = data.TF_MIN[tf]; bpd = 1440 // bar_min; H = 2 * bpd; h4 = 240 // bar_min
    say(0.02, "Liste des cryptos…")
    U, _src = data.universe_for(top_n, only)
    syms = U.crypto.tolist()
    if "BTC" not in syms: syms.append("BTC")
    D = data.many_candles(syms, tf, days * bpd + 300 + H, _src,
                          progress=lambda i, k: say(0.05 + (0.55 if with_flows else 0.85) * i / k, f"Historique {i}/{k}"))
    FL = {}
    if with_flows:
        t0 = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days + 3)
        FL = flows.fetch_all([s for s in D if s != "BTC" or "BTC" in U.crypto.values], t0,
                             progress=lambda i, k: say(0.6 + 0.3 * i / k, f"Flux futures / Corée {i}/{k}"))
    say(0.92, "Mesure des signaux…")
    btc = D.get("BTC", (None,))[0]
    btc_c = btc.close if btc is not None else None
    rows = []
    for sym, (df, _) in D.items():
        if len(df) < 400 or sym == "BTC" and "BTC" not in U.crypto.values: continue
        df = setups.enrich(df)
        hi, lo, cl, op, e20 = (df[c].to_numpy() for c in ("high", "low", "close", "open", "EMA20"))
        A = df.ATR.to_numpy(); vol = df.volume.to_numpy()
        vusd = df["vol_usd"].to_numpy() if "vol_usd" in df else vol * cl
        E = {p: df[f"EMA{p}"].to_numpy() for p in (20, 200)}
        start = len(df) - days * bpd - H
        if setup == "double":
            sigs = detect_double(df); d20, d50, dlow = double_line(df)
        else:
            sigs = detect_cross(df)
        close_h = pd.Series(cl, index=df.index + pd.Timedelta(minutes=bar_min))
        F = dict(FL.get(sym) or {}, _usdt=FL.get("_usdt")) if with_flows else None
        for s in sigs:
            k, e, stop = s["conf"], s["entry"], s["stop"]
            if k < start or k + H > len(df) - 1 or k < 300: continue
            if setup == "double":
                rr = double_exit(lo, cl, d20, d50, dlow, k, e, stop, H)
            else:
                t1, _ = target(df.iloc[:k + 1], e, stop, bar_min, "1re")
                rr = two_step(hi, lo, cl, e20, k, e, stop, t1, H)
            if not rr: continue
            med = np.median(vol[k - 50:k])
            rs = [v for v, _ in resistances(df.iloc[:k + 1], e, bar_min) if v > e * 1.003]
            b = np.nan
            if btc_c is not None:
                t = df.index[k]
                i = btc_c.index.searchsorted(t, side="right") - 1
                if i - h4 >= 0: b = (btc_c.iat[i] / btc_c.iat[i - h4] - 1) * 100
            w = df[["open", "high", "low", "close", "EMA20", "EMA50", "EMA100", "EMA200"]].iloc[max(0, k - 500):k + 1 + h4 * 3]
            rows.append({"_win": w, "stop": stop, "entrée": e,
                "crypto": sym, "date": df.index[k], "R": rr[0], "gagné": rr[0] > 0,
                "hausse max 4 h %": (hi[k + 1:k + 1 + h4].max() / e - 1) * 100,
                "baisse max 4 h %": (lo[k + 1:k + 1 + h4].min() / e - 1) * 100,
                "risque %": (e - stop) / e * 100,
                "volume x": vol[k] / med if med > 0 else np.nan,
                "volatilité %": A[k] / cl[k] * 100,
                "écart EMA (ATR)": float(np.median(np.clip((E[200][s["c0"]:k] - E[20][s["c0"]:k]) / A[s["c0"]:k], 0, None))) if k > s["c0"] else np.nan,
                "corps bougie (ATR)": (cl[k] - op[k]) / A[k],
                "RSI": float(df.RSI.iat[k]),
                "pente EMA200 %": (E[200][k] / E[200][k - 50] - 1) * 100,
                "sous le haut 24 h %": (cl[k] / hi[max(0, k - bpd):k + 1].max() - 1) * 100,
                "1re résistance %": (rs[0] / e - 1) * 100 if rs else np.nan,
                "BTC 4 h %": b,
                "liquidité 24 h M$": vusd[max(0, k - bpd):k + 1].sum() / 1e6,
                "heure (UTC)": df.index[k].hour,
                "déjà monté 4 h %": (e / lo[k - h4:k + 1].min() - 1) * 100,
                "déjà monté (ATR)": (e - lo[k - h4:k + 1].min()) / A[k],
                **(flows.at_signal(F, df, k, bar_min, close_h) if with_flows else {}),
            })
    say(1.0, "Terminé")
    x = pd.DataFrame(rows)
    if len(x):
        x = x.sort_values("date")
        x["moitié"] = np.where(x.date < x.date.iloc[len(x) // 2], "1re", "2e")
    return dict(tf=tf, days=days, n=len(D), cas=x, setup=setup, flows=with_flows)


def examples(x, kind="ratés", n=5):
    """Les n signaux les plus récents qui ont raté (stop touché, R ≤ −0,8) ou qui ont bien marché (R ≥ 1)."""
    if not len(x): return x
    y = x[x.R <= -0.8] if kind == "ratés" else x[x.R >= 1]
    return y.sort_values("date", ascending=False).head(n)


def analyse(x, min_gap=0.2):
    """Pour chaque critère : 3 groupes (tiers) fixés sur la 1re moitié, résultats sur chaque moitié."""
    out = []
    if len(x) < 60: return pd.DataFrame()
    for f in all_feats(x):
        z = x.dropna(subset=[f]).sort_values("date")       # moitiés recalculées sur les cas où le critère est connu
        if len(z) < 60: continue
        half = z.date < z.date.iloc[len(z) // 2]
        a, b = z[half], z[~half]
        y = a[f]
        if y.nunique() < 3: continue
        q1, q2 = np.quantile(y, [1 / 3, 2 / 3])
        if q1 == q2: continue
        cut = lambda v: np.where(v <= q1, "bas", np.where(v <= q2, "moyen", "haut"))
        res = {}
        for lab, w in (("1re", a), ("2e", b)):
            g = w.groupby(cut(w[f])).R.agg(["mean", "size", "std"])
            res[lab] = g
        def get(lab, grp, col): return res[lab][col].get(grp, np.nan)
        r = {"critère": f, "seuils": f"≤ {q1:.3g} | ≤ {q2:.3g} | >", "cas": len(z)}
        for grp in ("bas", "moyen", "haut"):
            r[f"{grp} 1re"] = round(get("1re", grp, "mean"), 2)
            r[f"{grp} 2e"] = round(get("2e", grp, "mean"), 2)
            r[f"n {grp}"] = int(np.nansum([get("1re", grp, "size"), get("2e", grp, "size")]))
        best1 = max(("bas", "moyen", "haut"), key=lambda g: np.nan_to_num(r[f"{g} 1re"], nan=-9))
        best2 = max(("bas", "moyen", "haut"), key=lambda g: np.nan_to_num(r[f"{g} 2e"], nan=-9))
        worst1 = min(("bas", "moyen", "haut"), key=lambda g: np.nan_to_num(r[f"{g} 1re"], nan=9))
        gap1 = r[f"{best1} 1re"] - r[f"{worst1} 1re"]
        gap2 = r[f"{best1} 2e"] - r[f"{worst1} 2e"]
        def se(lab):        # marge d'erreur de l'écart entre le meilleur et le pire groupe
            v = [get(lab, g, "std") ** 2 / max(get(lab, g, "size"), 1) for g in (best1, worst1)]
            return float(np.sqrt(np.nansum(v)))
        # retenu seulement si : même groupe gagnant sur les 2 moitiés, écart ≥ 0,2 R ET ≥ 2 marges d'erreur sur chaque moitié
        stable = (best1 == best2 and gap1 >= max(min_gap, 2 * se("1re")) and gap2 >= max(min_gap, 2 * se("2e"))
                  and min(r[f"n {best1}"], r[f"n {worst1}"]) >= 30)
        r["verdict"] = (f"🟢 {best1}" if stable and r[f"{best1} 2e"] > 0 else f"🟡 {best1}" if stable else "⚪")
        r["écart"] = round(np.nanmin([gap1, gap2]), 2)
        out.append(r)
    t = pd.DataFrame(out)
    if not len(t): return t
    t["_r"] = t.verdict.str[0].map({"🟢": 0, "🟡": 1}).fillna(2)
    return t.sort_values(["_r", "écart"], ascending=[True, False]).drop(columns="_r")


COMBO = (("pente EMA200 %", "≤", 2), ("volatilité %", ">", 1), ("déjà monté (ATR)", "≤", 2))   # seuil = tiers n° de la 1re moitié


def combos(x):
    """Filtres seuls puis combinés. Seuils fixés sur la 1re moitié, résultats sur les deux moitiés."""
    a = x[x.moitié == "1re"]
    th = {f: np.nanquantile(a[f], q / 3) for f, _, q in COMBO}
    lab = {"pente EMA200 %": "EMA200 en baisse", "volatilité %": "volatilité pas trop faible", "déjà monté (ATR)": "pas déjà trop monté"}
    masks = {f: (x[f] <= th[f]) if op == "≤" else (x[f] > th[f]) for f, op, _ in COMBO}
    out = []
    def row(name, m):
        r = {"filtre": name}
        for h in ("1re", "2e"):
            z = x[m & (x.moitié == h)]
            r[f"R {h}"] = round(z.R.mean(), 2) if len(z) else np.nan
            r[f"n {h}"] = len(z)
            r[f"gagnants {h} %"] = round(z.gagné.mean() * 100) if len(z) else np.nan
        out.append(r)
    row("tous les signaux", pd.Series(True, index=x.index))
    for f, op, _ in COMBO:
        row(f"{lab[f]} ({f} {op} {th[f]:.3g})", masks[f])
    m = masks["pente EMA200 %"] & masks["volatilité %"]
    row("EMA200 en baisse + volatilité", m)
    row("les 3 ensemble", m & masks["déjà monté (ATR)"])
    return pd.DataFrame(out)


def text(V):
    x = V["cas"]
    if not len(x): return "Aucun signal."
    t = analyse(x)
    g = x.gagné.mean() * 100
    lines = [f"Gagnants vs perdants · {SETUP_NAME.get(V.get('setup', 'croisement'))} · {V['tf']} · {V['days']} j · {V['n']} cryptos · {len(x)} signaux · {g:.0f} % gagnants · R moyen {x.R.mean():+.2f}",
             f"Après le signal (médianes) : hausse max 4 h +{x['hausse max 4 h %'].median():.1f} % · baisse max 4 h {x['baisse max 4 h %'].median():.1f} % · risque {x['risque %'].median():.1f} %",
             "R moyen par groupe (bas/moyen/haut), 1re moitié | 2e moitié :"]
    for _, r in t.iterrows():
        lines.append(f"{r['verdict']} {r['critère']} [{r['seuils']}] : "
                     f"bas {r['bas 1re']:+.2f}|{r['bas 2e']:+.2f} (n{r['n bas']}) · moyen {r['moyen 1re']:+.2f}|{r['moyen 2e']:+.2f} (n{r['n moyen']}) · "
                     f"haut {r['haut 1re']:+.2f}|{r['haut 2e']:+.2f} (n{r['n haut']})")
    if V.get("flows"):
        cov = [f"{f} {x[f].notna().sum()}" for f in flows.FLOW_FEATS if f in x]
        lines.append("Flux — nombre de signaux où la mesure existe (< 60 = trop peu pour conclure) : " + " · ".join(cov))
    c = combos(x)
    lines.append("Filtres (seuils fixés sur la 1re moitié) — R moyen 1re | 2e moitié :")
    for _, r in c.iterrows():
        lines.append(f"  {r['filtre']} : {r['R 1re']:+.2f} | {r['R 2e']:+.2f} (n {r['n 1re']}|{r['n 2e']}, gagnants {r['gagnants 1re %']}|{r['gagnants 2e %']} %)")
    return "\n".join(lines)
