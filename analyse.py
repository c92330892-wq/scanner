"""Analyse d'une crypto (type analyse_STRK) et plan de sortie d'une position."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import data, news, positions, setups
from lecture import fmt_price, news_pros_cons, positions_pros_cons

TFS = {"M5": ("5m", 5), "M15": ("15m", 15), "H1": ("1h", 60), "H4": ("4h", 240)}


def _load(sym, with_pos=True):
    with ThreadPoolExecutor(8) as pool:
        f = {k: pool.submit(data.candles, sym, tf, 1000) for k, (tf, _) in TFS.items()}
        fb = pool.submit(data.candles, "BTC", "15m", 200)
        fp = pool.submit(positions.analyse, sym) if with_pos else None
        fn = pool.submit(lambda: news.news(sym, news.coin_name(sym)))
        raw = {k: v.result() for k, v in f.items()}
        btc = fb.result()[0]
        pos = fp.result() if fp else {"R": {}, "facts": [], "verdict": [], "status": {}}
        try: nw, ns = fn.result()
        except Exception: nw, ns = pd.DataFrame(), {}
    if raw["M15"][0] is None:
        raise ValueError(f"{sym} introuvable sur Binance et OKX (paire {sym}/USDT).")
    price = raw["M15"][1]
    T = {k: setups.enrich(v[0]) for k, v in raw.items() if v[0] is not None}
    return T, price, btc, pos, nw, ns


def _levels(T, price):
    sup, res = [], []
    for k, L, days in (("H1", 5, 7), ("H4", 3, 30)):
        if k not in T: continue
        bm = TFS[k][1]
        res += setups.swing_levels(T[k], price, L, days, bm, "high", 0.3)
        sup += setups.swing_levels(T[k], price, L, days, bm, "low", 0.3)
        r = T[k].iloc[-1]
        for p in (50, 200):
            v = r[f"EMA{p}"]
            (res if v > price * 1.003 else sup if v < price * 0.997 else []).append(v)
    def merge(lv, rev):
        out = []
        for v in sorted(lv, reverse=rev):
            if not out or abs(v / out[-1] - 1) > 0.007: out.append(v)
        return out[:4]
    return merge(sup, True), merge(res, False)


def analyse(sym, with_pos=True):
    sym = sym.strip().upper()
    T, price, btc, pos, nw, ns = _load(sym, with_pos)
    rows, pros, cons = [], [], []
    for k, df in T.items():
        e = setups.ema_state(df, price, "souple")
        bd = setups.divergences(df, hours={"M5": 2, "M15": 6, "H1": 24, "H4": 72}[k], bar_min=TFS[k][1])
        bd = [d for d in bd if not d["invalidé"] and price > d["invalidation"]]
        br = setups.last_bear_div(df)
        rows.append({"unité": k, "tendance": setups.trend_label(df), "RSI": round(df.RSI.iat[-1]),
                     "compression EMA": {"comp": "🟢 oui", "break": "🚀 cassée", "near": "🟡 presque"}.get(e["statut"], "") if e else "–",
                     "divergence haussière": "✅" if bd else "–", "divergence baissière": "⚠️" if br is not None else "–"})
    up = sum(r["tendance"].startswith("📈") for r in rows if r["unité"] in ("H1", "H4"))
    dn = sum(r["tendance"].startswith("📉") for r in rows if r["unité"] in ("H1", "H4"))
    if up == 2: pros.append("tendance haussière en H1 et H4")
    if dn == 2: cons.append("tendance baissière en H1 et H4")
    for r in rows:
        if r["divergence haussière"] == "✅": pros.append(f"divergence RSI haussière en {r['unité']}")
        if r["divergence baissière"] == "⚠️": cons.append(f"divergence RSI baissière en {r['unité']}")
        if r["compression EMA"] == "🚀 cassée": pros.append(f"compression EMA cassée en {r['unité']}")
    h1 = T.get("H1")
    if h1 is not None and h1.RSI.iat[-1] > 75: cons.append("RSI H1 > 75 : étiré")
    sup, res = _levels(T, price)
    m15 = T["M15"]
    a1 = h1.ATR.iat[-1] if h1 is not None else m15.ATR.iat[-1] * 2
    plans = []
    if sup and res:
        s1 = sup[0]; stop = s1 - min(0.5 * a1, s1 * 0.03)
        t = next((r for r in res if (r - s1) / (s1 - stop) >= 1.5), res[-1])
        plans.append({"scénario": "🔽 Repli", "ordre": "achat limite", "entrée": s1, "stop": stop, "objectif": t,
                      "gain/risque": (t - s1) / (s1 - stop)})
    if res:
        r1 = res[0]; entry = r1 + 0.3 * a1; stop = max(r1 - 1.0 * a1, entry * 0.97)
        t = res[1] if len(res) > 1 and res[1] > entry + 1.5 * (entry - stop) else entry + 2 * (entry - stop)
        plans.append({"scénario": "🔼 Cassure", "ordre": "stop d'achat", "entrée": entry, "stop": stop, "objectif": t,
                      "gain/risque": (t - entry) / (entry - stop)})
    proba = []
    if plans and plans[0]["scénario"] == "🔽 Repli":
        # chances du plan Repli une fois acheté : objectif avant stop, depuis le prix d'entrée (pas depuis le prix actuel :
        # un support collé au prix donnerait une probabilité sans intérêt)
        P = plans[0]
        for h in (4, 12, 24):
            proba.append({"horizon": f"{h} h", f"{fmt_price(P['objectif'])} avant {fmt_price(P['stop'])} (repli acheté à {fmt_price(P['entrée'])})":
                          setups.p_target_first(m15, P["entrée"], P["objectif"], P["stop"], hours=h)})
    c = btc.close if btc is not None else None
    if c is not None and len(c) > 97:
        b24 = (c.iat[-1] / c.iat[-97] - 1) * 100
        if b24 >= 2: pros.append(f"BTC en hausse ({b24:+.1f} % 24 h)")
        elif b24 <= -2: cons.append(f"BTC en baisse ({b24:+.1f} % 24 h)")
    rel = {}
    if c is not None and len(c) > 97 and len(m15) > 97:
        for h, n in (("4 h", 16), ("24 h", 96)):
            # mêmes bougies clôturées des deux côtés : la comparaison porte exactement sur la même fenêtre
            rel[h] = ((m15.close.iat[-1] / m15.close.iat[-n - 1] - 1) * 100, (c.iat[-1] / c.iat[-n - 1] - 1) * 100)
    if "24 h" in rel:
        a, b = rel["24 h"]
        if a - b <= -5: cons.append(f"plus faible que BTC (24 h : {a:+.1f} % contre {b:+.1f} %)")
        elif a - b >= 5: pros.append(f"plus fort que BTC (24 h : {a:+.1f} % contre {b:+.1f} %)")
    pp, pc = positions_pros_cons(pos["R"]); pros += pp; cons += pc
    npos, ncon = news_pros_cons(ns); pros += npos; cons += ncon
    sc = len(pros) - len(cons)
    verdict = "🟢 Plutôt favorable" if sc >= 2 else "🔴 Plutôt défavorable" if sc <= -2 else "⚪ Neutre : suivre les deux scénarios"
    return {"crypto": sym, "prix": price, "tableau": pd.DataFrame(rows), "supports": sup, "résistances": res,
            "plans": plans, "proba": proba, "pros": pros, "cons": cons, "verdict": verdict, "pos": pos,
            "news": nw, "news_sum": ns, "T": T, "rel": rel}


def sortie(sym, entry, stop=None, hours_in=None, with_pos=True):
    sym = sym.strip().upper()
    T, price, btc, pos, nw, ns = _load(sym, with_pos)
    h1, m15 = T["H1"], T["M15"]
    a = h1.ATR.iat[-1]
    if not stop:
        lows = setups.swing_levels(h1, entry, 5, 7, 60, "low", 0.3)
        stop = (lows[0] - 0.3 * a) if lows else entry * 0.97
    R = entry - stop
    pnl = (price / entry - 1) * 100
    highs = setups.swing_levels(h1, entry, 5, 7, 60, "high", 1.0)
    tg = [v for v in highs if v >= entry + R] or [entry + 2 * R]       # objectifs comptés depuis l'entrée
    tg += [v for v in setups.swing_levels(h1, price, 5, 14, 60, "high", 1.0) if v > tg[-1]][:2]
    alerts, good, actions = [], [], []
    if price <= stop: alerts.append(f"⛔ prix sous le stop ({fmt_price(stop)})")
    r = h1.iloc[-1]
    if r.close < r.EMA20 and r.close < r.EMA50: alerts.append("prix sous les EMA20 et EMA50 en H1 : l'élan est perdu")
    elif r.close > r.EMA20: good.append("prix au-dessus de l'EMA20 en H1")
    for k in ("M15", "H1"):
        if setups.last_bear_div(T[k]) is not None: alerts.append(f"divergence RSI baissière en {k}")
    if h1.RSI.iat[-1] > 75: alerts.append(f"RSI H1 {h1.RSI.iat[-1]:.0f} : étiré")
    pp, pc = positions_pros_cons(pos["R"], rising=pnl > 0); good += pp; alerts += pc
    npos, ncon = news_pros_cons(ns); good += npos; alerts += ncon
    if hours_in is not None and hours_in >= 48 and pnl < 2:
        alerts.append(f"{hours_in:.0f} h en position sans vraie hausse : sortie au temps conseillée")
    # actions
    nxt = next((v for v in tg if v > price * 1.005), None)
    if price >= tg[0]:
        actions.append("Objectif 1 atteint : vends la moitié si ce n'est pas fait, stop au moins au prix d'entrée, "
                       + (f"laisse courir le reste vers {fmt_price(nxt)}." if nxt else "et suis le reste avec un stop sous l'EMA20 H1."))
    else:
        if price - entry >= R or price >= entry + 0.5 * (tg[0] - entry):
            actions.append(f"Remonte ton stop au prix d'entrée ({fmt_price(entry)}) : le trade ne peut plus perdre.")
        actions.append(f"Vends la moitié à {fmt_price(tg[0])}" + (f", le reste vers {fmt_price(tg[1])}" if len(tg) > 1 else "") + ".")
    actions.append(f"Stop : {fmt_price(stop)} ({(stop / entry - 1) * 100:+.1f} % depuis l'entrée).")
    if price <= stop or len(alerts) - len(good) >= 3:
        status = "🔴 Sortir"
    elif len(alerts) >= 2 or price >= tg[0]:
        status = "🟡 Sécuriser une partie"
    else:
        status = "🟢 Garder"
    return {"crypto": sym, "prix": price, "entrée": entry, "stop": stop, "pnl %": pnl, "objectifs": tg[:3], "statut": status,
            "alertes": alerts, "points positifs": good, "actions": actions, "pos": pos, "news": nw, "T": T,
            "proba": setups.p_target_first(m15, price, nxt, stop) if price > stop and nxt else np.nan}


def _plain(x):
    return str(x).replace("**", "")


def text(A, n_news=8):
    """Toute l'analyse en texte à copier (pour la partager sans capture d'écran)."""
    t = pd.Timestamp.now(tz="Europe/Paris").strftime("%d/%m %H:%M")
    L = [f"ANALYSE {A['crypto']} · {fmt_price(A['prix'])} · {t}", A["verdict"]]
    L += ["✅ " + p for p in A["pros"]] + ["⚠️ " + c for c in A["cons"]]
    for p in A["plans"]:
        L.append(f"{p['scénario']} : {p['ordre']} {fmt_price(p['entrée'])} · stop {fmt_price(p['stop'])} · objectif {fmt_price(p['objectif'])} "
                 f"(gain/risque {p['gain/risque']:.1f})")
    for r in A["proba"]:
        k = [x for x in r if x != "horizon"][0]; L.append(f"🎲 {r['horizon']} : {r[k]:.0f} % de toucher {k}")
    if A.get("rel"):
        L.append("\nFORCE vs BTC : " + " · ".join(f"{h} {A['crypto']} {a:+.1f} % / BTC {b:+.1f} %" for h, (a, b) in A["rel"].items()))
    L.append("\nUNITÉS")
    for _, r in A["tableau"].iterrows():
        L.append(f"{r['unité']} : {r['tendance']} · RSI {r['RSI']} · compression {r['compression EMA']} · div+ {r['divergence haussière']} · div- {r['divergence baissière']}")
    L.append("Supports : " + (" · ".join(fmt_price(v) for v in A["supports"]) or "–"))
    L.append("Résistances : " + (" · ".join(fmt_price(v) for v in A["résistances"]) or "–"))
    P = A["pos"]
    L.append("\nPOSITIONS")
    L += [_plain(v) for v in P.get("verdict", [])] + [_plain(f) for f in P.get("facts", [])]
    mv = P.get("move")
    if mv:
        L.append("\nQUI FAIT BOUGER LE PRIX")
        L += [_plain(x) for x in mv["texte"]]
    TL = P.get("timeline")
    if TL is not None and len(TL):
        L.append("\nHEURE PAR HEURE (Binance + OKX ; net = achats − ventes au marché, en k$)")
        for h, r in TL.iterrows():
            parts = [f"{r['prix %']:+.1f}%"]
            if "OI %" in r and pd.notna(r["OI %"]): parts.append(f"OI {r['OI %']:+.1f}%")
            if "net spot $" in r and pd.notna(r["net spot $"]): parts.append(f"spot {r['net spot $'] / 1e3:+.0f}k")
            if "net futures $" in r and pd.notna(r["net futures $"]): parts.append(f"fut {r['net futures $'] / 1e3:+.0f}k")
            if "Upbit $" in r and pd.notna(r["Upbit $"]): parts.append(f"Upbit {r['Upbit $'] / 1e3:.0f}k")
            if "prime KR %" in r and pd.notna(r["prime KR %"]): parts.append(f"KR {r['prime KR %']:+.2f}%")
            L.append(f"{h} {fmt_price(r['prix'])} · " + " · ".join(parts))
    st_ = P.get("status") or {}
    if st_: L.append(f"Sources : {sum(v == '✅' for v in st_.values())}/{len(st_)} ont répondu")
    nw = A.get("news")
    if nw is not None and len(nw):
        L.append("\nACTUALITÉ")
        for _, r in nw.head(n_news).iterrows():
            d = r.date.tz_convert("Europe/Paris").strftime("%d/%m %H:%M") if pd.notna(r.date) else ""
            L.append(f"{d} · {r.titre} · {r.source}")
    return "\n".join(L)
