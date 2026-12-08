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
    if sup and res:
        for h in (4, 12, 24):
            proba.append({"horizon": f"{h} h", f"{fmt_price(res[0])} avant {fmt_price(sup[0])}":
                          setups.p_target_first(m15, price, res[0], sup[0], hours=h)})
    c = btc.close if btc is not None else None
    if c is not None and len(c) > 97:
        b24 = (c.iat[-1] / c.iat[-97] - 1) * 100
        if b24 >= 2: pros.append(f"BTC en hausse ({b24:+.1f} % 24 h)")
        elif b24 <= -2: cons.append(f"BTC en baisse ({b24:+.1f} % 24 h)")
    pp, pc = positions_pros_cons(pos["R"]); pros += pp; cons += pc
    npos, ncon = news_pros_cons(ns); pros += npos; cons += ncon
    sc = len(pros) - len(cons)
    verdict = "🟢 Plutôt favorable" if sc >= 2 else "🔴 Plutôt défavorable" if sc <= -2 else "⚪ Neutre : suivre les deux scénarios"
    return {"crypto": sym, "prix": price, "tableau": pd.DataFrame(rows), "supports": sup, "résistances": res,
            "plans": plans, "proba": proba, "pros": pros, "cons": cons, "verdict": verdict, "pos": pos,
            "news": nw, "news_sum": ns, "T": T}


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
