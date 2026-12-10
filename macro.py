"""Annonces macro US (CPI, emploi, FOMC, PIB) : le prix bouge-t-il AVANT l'annonce (fuite / initiés) ?

Dates : calendriers officiels BLS (CPI, emploi), Fed (FOMC), BEA (PIB), dates réellement publiées (shutdown fin 2025 inclus).
PCE non inclus : dates non vérifiées. Heures : 8 h 30 New York (CPI, emploi, PIB), 14 h New York (FOMC).
À compléter quand les calendriers 2027 seront publiés (voir KNOWN_UNTIL)."""
import warnings

import numpy as np
import pandas as pd

ET = "America/New_York"
KINDS = {"CPI": ("inflation US (CPI)", "08:30"), "EMPLOI": ("emploi US (NFP, chômage)", "08:30"),
         "FOMC": ("taux de la Fed (FOMC)", "14:00"), "PIB": ("PIB US", "08:30")}
DATES = {
    "CPI": ["2025-12-18", "2026-01-13", "2026-02-13", "2026-03-11", "2026-04-10", "2026-05-12", "2026-06-10", "2026-07-14",
            "2026-08-12", "2026-09-11", "2026-10-14", "2026-11-10", "2026-12-10"],
    "EMPLOI": ["2025-11-20", "2025-12-16", "2026-01-09", "2026-02-11", "2026-03-06", "2026-04-03", "2026-05-08", "2026-06-05",
               "2026-07-02", "2026-08-07", "2026-09-04", "2026-10-02", "2026-11-06", "2026-12-04", "2027-01-08", "2027-02-05"],
    "FOMC": ["2025-10-29", "2025-12-10", "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16",
             "2026-10-28", "2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09"],
    "PIB": ["2026-02-20", "2026-03-13", "2026-04-09", "2026-04-30", "2026-05-28", "2026-06-25", "2026-07-30", "2026-08-26",
            "2026-09-30", "2026-10-29", "2026-11-25", "2026-12-23"],
}
KNOWN_UNTIL = {"CPI": "2026-12-10", "EMPLOI": "2027-02-05", "FOMC": "2027-06-09", "PIB": "2026-12-23"}

# fenêtres en minutes autour de l'heure de l'annonce T
WIN = {"24 h avant": (-1440, 0), "4 h avant": (-240, 0), "1 h avant": (-60, 0), "15 min avant": (-15, 0),
       "15 min après": (0, 15), "1 h après": (0, 60), "4 h après": (0, 240), "24 h après": (0, 1440)}
TF, BAR = "15m", 15
RARE = 0.9          # « mouvement anormal » : plus fort que 90 % des journées normales à la même heure


def _np(t):
    """Instants -> datetime64[ns] UTC sans fuseau (pour searchsorted)."""
    t = pd.DatetimeIndex(t)
    return (t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t).to_numpy(dtype="datetime64[ns]")


def events():
    """Toutes les annonces connues, heure UTC (l'heure d'été/hiver de New York est prise en compte)."""
    rows = []
    for k, ds in DATES.items():
        hm = KINDS[k][1]
        for d in ds:
            rows.append({"type": k, "t": pd.Timestamp(f"{d} {hm}").tz_localize(ET).tz_convert("UTC")})
    return pd.DataFrame(rows).sort_values("t", ignore_index=True)


def upcoming(hours=48, now=None):
    """Annonces dans les `hours` prochaines heures (et celles de la dernière heure : le marché digère encore)."""
    now = now or pd.Timestamp.now(tz="UTC")
    E = events()
    return E[(E.t >= now - pd.Timedelta(hours=1)) & (E.t <= now + pd.Timedelta(hours=hours))]


def near(t, before_h=4, after_h=4):
    """Pour des instants t (UTC) : 'avant' si une annonce arrive dans les `before_h` h, 'après' si une a eu lieu dans les
    `after_h` h précédentes, sinon ''."""
    T = _np(events().t); tv = _np(t)
    i = np.searchsorted(T, tv, side="right")                       # 1re annonce strictement après t
    nxt = np.where(i < len(T), T[np.minimum(i, len(T) - 1)], np.datetime64("NaT"))
    prv = np.where(i > 0, T[np.maximum(i - 1, 0)], np.datetime64("NaT"))
    bef = (nxt - tv) <= np.timedelta64(before_h * 60, "m")
    aft = (tv - prv) < np.timedelta64(after_h * 60, "m")
    return np.where(bef & ~pd.isna(nxt), "avant", np.where(aft & ~pd.isna(prv), "après", ""))


def _rets(df, ts):
    """Variations (%) de la crypto sur chaque fenêtre autour des instants ts. Prix à l'instant x = clôture de la dernière
    bougie terminée à x (bougie fermée au plus tard à x, et pas plus vieille qu'une bougie)."""
    ct = _np(df.index + pd.Timedelta(minutes=BAR)); cv = df.close.to_numpy(dtype=float)
    ts = _np(ts)

    def px(x):
        i = np.searchsorted(ct, x, side="right") - 1
        ok = (i >= 0) & (ct[np.maximum(i, 0)] > x - np.timedelta64(BAR, "m"))
        return np.where(ok, cv[np.maximum(i, 0)], np.nan)
    out = np.full((len(ts), len(WIN)), np.nan)
    for w, (a, b) in enumerate(WIN.values()):
        out[:, w] = (px(ts + np.timedelta64(b, "m")) / px(ts + np.timedelta64(a, "m")) - 1) * 100
    return out


def collect(days=365, basket=10, progress=None, source=None):
    """BTC + panier d'altcoins (top `basket` hors BTC et meme coins), bougies 15 min sur `days` jours."""
    import data
    say = progress or (lambda *a: None)
    U, src = data.universe_for(max(basket + 10, 20))
    src = source or src
    memes, _ = data.meme_coins()
    alts = [s for s in U.crypto.tolist() if s != "BTC" and s not in memes][:basket]
    n = (days + 2) * 24 * 60 // BAR
    say(0.02, "BTC en 15 min…")
    btc, _ = data.candles("BTC", TF, n, src)
    D, done = {}, 0
    for s in alts:
        done += 1; say(0.05 + 0.9 * done / max(1, len(alts)), f"{s} ({done}/{len(alts)})…")
        df, _ = data.candles(s, TF, n, src)
        if df is not None and len(df) > 1000: D[s] = df
    say(1.0, "Calcul…")
    return dict(btc=btc, alts=D, days=days)


def analyse(M, now=None):
    """Tableau par annonce + journées normales (mêmes heures, jours de semaine sans annonce ±1 jour)."""
    btc = M["btc"]
    if btc is None or not len(btc): return None
    now = now or pd.Timestamp.now(tz="UTC")
    lo = max(btc.index[0] + pd.Timedelta(days=1, hours=1), now - pd.Timedelta(days=M["days"]))
    E = events(); allT = E.t
    E = E[(E.t >= lo) & (E.t + pd.Timedelta(hours=1) <= btc.index[-1] + pd.Timedelta(minutes=BAR))].reset_index(drop=True)
    if not len(E): return None
    # journées normales : chaque jour de semaine de la période, aux mêmes heures UTC que les annonces, loin de toute annonce
    days_ = pd.date_range(lo.normalize(), btc.index[-1].normalize() - pd.Timedelta(days=1), freq="D", tz="UTC")
    bad = set()
    for t in allT:
        for dd in (-1, 0, 1): bad.add((t.normalize() + pd.Timedelta(days=dd)).date())
    days_ = [d for d in days_ if d.dayofweek < 5 and d.date() not in bad]
    tods = sorted({(t.hour, t.minute) for t in E.t})
    BL_t = {h: pd.DatetimeIndex([d + pd.Timedelta(hours=h[0], minutes=h[1]) for d in days_]) for h in tods}
    assets = {"BTC": [btc], "altcoins": list(M["alts"].values())}
    out = {}
    for name, dfs in assets.items():
        if not dfs: continue
        with warnings.catch_warnings():                 # fenêtres pas encore finies (annonce récente) : NaN, sans bruit
            warnings.simplefilter("ignore", RuntimeWarning)
            ev = np.nanmean([_rets(d, E.t) for d in dfs], axis=0)
            bl = {h: np.nanmean([_rets(d, BL_t[h]) for d in dfs], axis=0) for h in tods}
        out[name] = (ev, bl)
    E["tod"] = [(t.hour, t.minute) for t in E.t]
    return dict(E=E, R=out, n_days=len(days_), days=M["days"], n_alts=len(M["alts"]), alts=sorted(M["alts"]),
                span=(lo, btc.index[-1]))


def _rank(base, x):
    """Part des journées normales (avec données) dont le mouvement est plus petit que x."""
    base = np.abs(base[~np.isnan(base)])
    return np.mean(base < abs(x)) if len(base) else np.nan


def _group(E, ev, bl, sel):
    """Résumé pour un groupe d'annonces (masque sel)."""
    W = list(WIN); w = {k: i for i, k in enumerate(W)}
    idx = np.flatnonzero(sel & ~np.isnan(ev[:, w["4 h avant"]]) & ~np.isnan(ev[:, w["1 h après"]]))
    if not len(idx): return None
    r = {"n": len(idx)}
    # agitation : |variation| moyenne le jour d'annonce / |variation| moyenne d'une journée normale à la même heure
    r["agit"] = {}
    for k in W:
        num = np.nanmean(np.abs(ev[idx, w[k]]))
        den = np.nanmean([np.nanmean(np.abs(bl[E.tod[i]][:, w[k]])) for i in idx])
        r["agit"][k] = num / den if den > 0 else np.nan
    # mouvements anormaux AVANT : plus forts que 90 % des journées normales à la même heure
    for k in ("4 h avant", "1 h avant"):
        rank = np.array([_rank(bl[E.tod[i]][:, w[k]], ev[i, w[k]]) for i in idx])
        r[f"rare {k}"] = rank > RARE
    # sens : le mouvement des 4 h avant annonce-t-il le sens de l'heure d'après ?
    pre, post = ev[idx, w["4 h avant"]], ev[idx, w["1 h après"]]
    r["same"] = np.sign(pre) == np.sign(post)
    bs = []
    for i in idx:
        b = bl[E.tod[i]]; m = ~np.isnan(b[:, w["4 h avant"]]) & ~np.isnan(b[:, w["1 h après"]])
        bs.append(np.mean(np.sign(b[m, w["4 h avant"]]) == np.sign(b[m, w["1 h après"]])) if m.any() else np.nan)
    r["same_base"] = np.nanmean(bs)
    r["same_rare"] = r["same"][r["rare 4 h avant"]]
    # tendance moyenne (signée)
    for k in ("24 h avant", "4 h avant", "24 h après"):
        r[f"moy {k}"] = np.nanmean(ev[idx, w[k]])
        r[f"base {k}"] = np.nanmean([np.nanmean(bl[E.tod[i]][:, w[k]]) for i in idx])
    r["idx"] = idx
    return r


def _verdict(r):
    n = r["n"]; k = int(r["rare 4 h avant"].sum())
    many = k >= n * (1 - RARE) + 2 * np.sqrt(n * RARE * (1 - RARE))          # bien plus de 10 % de mouvements anormaux
    s = r["same"].mean(); p = r["same_base"]
    lead = s - p >= 2 * np.sqrt(max(p * (1 - p), 1e-9) / n)                  # le sens d'avant annonce le sens d'après
    if n < 8: return "⚪ trop peu d'annonces pour conclure"
    if many and lead: return "🔴 fuite possible : mouvements anormaux avant, dans le sens de la réaction"
    if lead: return "🟡 le sens d'avant annonce un peu le sens d'après (fuite possible, à confirmer)"
    if many: return "🟡 agitation anormale avant, mais SANS deviner le sens (positionnement, pas de fuite visible)"
    return "⚪ pas de fuite visible : avant l'annonce le marché bouge comme une journée normale"


def text(A):
    if A is None: return "Pas de données (BTC introuvable ou aucune annonce dans la période)."
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _text(A)


def _text(A):
    E = A["E"]; f = lambda t: t.tz_convert("Europe/Paris").strftime("%d/%m/%y %H:%M")
    d0, d1 = (t.tz_convert("Europe/Paris").strftime("%d/%m/%y") for t in A["span"])
    L = [f"Annonces US du {d0} au {d1} ({(A['span'][1] - A['span'][0]).days} j de données) : {len(E)} annonces ({', '.join(f'{k} {int((E.type == k).sum())}' for k in KINDS)}) · "
         f"comparées à {A['n_days']} journées normales aux mêmes heures (jours de semaine sans annonce la veille, le jour ou le lendemain).",
         f"Panier altcoins (moyenne) : {', '.join(A['alts']) or 'aucun'}.",
         "Agitation ×1 = comme une journée normale ; ×2 = deux fois plus de mouvement. « Anormal » = plus fort que 90 % des "
         "journées normales à la même heure : au hasard ~10 % des annonces.", ""]
    for name, (ev, bl) in A["R"].items():
        L.append(f"════ {name} ════")
        groups = [("TOUTES", np.ones(len(E), bool))] + [(k, (E.type == k).to_numpy()) for k in KINDS]
        for g, sel in groups:
            r = _group(E, ev, bl, sel)
            if r is None: continue
            lab = "toutes les annonces" if g == "TOUTES" else KINDS[g][0]
            ag = r["agit"]; k4 = int(r["rare 4 h avant"].sum()); k1 = int(r["rare 1 h avant"].sum())
            L.append(f"■ {lab} ({r['n']}) : {_verdict(r)}")
            L.append("   agitation avant : " + " · ".join(f"{k.replace(' avant', '')} ×{ag[k]:.1f}" for k in list(WIN)[:4]))
            L.append("   agitation après : " + " · ".join(f"{k.replace(' après', '')} ×{ag[k]:.1f}" for k in list(WIN)[4:]))
            L.append(f"   mouvements anormaux : 4 h avant {k4}/{r['n']} · 1 h avant {k1}/{r['n']} (au hasard ~{r['n'] * (1 - RARE):.1f})")
            sr = r["same_rare"]
            L.append(f"   sens des 4 h avant = sens de l'heure après : {int(r['same'].sum())}/{r['n']} ({r['same'].mean() * 100:.0f} %, "
                     f"journée normale {r['same_base'] * 100:.0f} %)" + (f" · quand l'avant est anormal : {int(sr.sum())}/{len(sr)}" if len(sr) else ""))
            L.append(f"   tendance moyenne : 24 h avant {r['moy 24 h avant']:+.2f} % (normal {r['base 24 h avant']:+.2f}) · "
                     f"4 h avant {r['moy 4 h avant']:+.2f} % (normal {r['base 4 h avant']:+.2f}) · "
                     f"24 h après {r['moy 24 h après']:+.2f} % (normal {r['base 24 h après']:+.2f})")
        L.append("")
    if "BTC" in A["R"]:
        ev, bl = A["R"]["BTC"]; w = list(WIN)
        L.append("Détail BTC, annonce par annonce (heure de Paris) — ⚠️ = mouvement anormal dans les 4 h avant :")
        for i in range(len(E)):
            if np.isnan(ev[i, w.index("4 h avant")]): continue
            rare = _rank(bl[E.tod[i]][:, w.index("4 h avant")], ev[i, w.index("4 h avant")]) > RARE
            post = ev[i, w.index("1 h après")]
            L.append(f"   {f(E.t[i])} {E.type[i]:<6} 4 h avant {ev[i, w.index('4 h avant')]:+5.2f} % · 1 h avant "
                     f"{ev[i, w.index('1 h avant')]:+5.2f} % · 1 h après " + (f"{post:+5.2f} %" if np.isfinite(post) else "  –  ")
                     + (" ⚠️" if rare else ""))
    return "\n".join(L)


def upcoming_text(hours=48, now=None):
    """Ligne d'alerte pour le scanner : annonces US proches (heure de Paris)."""
    now = now or pd.Timestamp.now(tz="UTC")
    U = upcoming(hours, now)
    stale = [k for k, d in KNOWN_UNTIL.items() if pd.Timestamp(d, tz="UTC") + pd.Timedelta(days=1) < now]   # plus aucune date connue
    out = []
    for _, r in U.iterrows():
        dh = (r.t - now).total_seconds() / 3600
        when = r.t.tz_convert("Europe/Paris").strftime("%d/%m %H:%M")
        out.append(f"{KINDS[r.type][0]} le {when} (heure de Paris) — " + (f"dans {dh:.0f} h" if dh >= 1 else
                   ("dans moins d'1 h" if dh >= 0 else "il y a moins d'1 h : le marché digère")))
    return out, stale
