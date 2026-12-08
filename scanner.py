"""Scanner combiné : setups (compression EMA, divergence RSI) → positions + actualité → verdict et plan."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import data, news, positions, setups
from lecture import news_pros_cons, positions_pros_cons

DIV_HOURS = 6          # divergences dont l'entrée date de moins de 6 h
DETAIL_MAX = 10        # cryptos analysées en détail (positions + actualité)
RR_MIN = 1.5
LATE_PCT = 3.0
HORIZON_H = 48
TF_DAYS = {"5m": 1, "15m": 3, "1h": 7, "4h": 30}
TF_MIN = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
TFL = {"5m": "M5", "15m": "M15", "1h": "H1", "4h": "H4"}


def btc_context(m15):
    if m15 is None: return np.nan, np.nan
    c = m15.close
    def ch(h):
        past = c[c.index <= c.index[-1] - pd.Timedelta(hours=h)]
        return (c.iat[-1] / past.iat[-1] - 1) * 100 if len(past) else np.nan
    return ch(24), ch(4)


def plan_div(m15e, price, d):
    stop = d["invalidation"]
    tg = setups.swing_levels(m15e, price, L=8, days=3, bar_min=15)
    t1 = tg[0] if tg else price * 1.05
    return {"type d'entrée": "au marché", "entrée": price, "stop": stop, "objectifs": [t1] + tg[1:2],
            "entrée max": (t1 + RR_MIN * stop) / (1 + RR_MIN),
            "sortie au temps": d["entrée"] + pd.Timedelta(hours=HORIZON_H)}


def plan_ema(dfe, price, e, tf):
    a = e["ATR"]
    if e["statut"] == "break":
        entry = price
        stop = min(e["bas compression"], e["EMA20"]) - 0.5 * a
        kind = "au marché"
    else:   # compression pas encore cassée : ordre stop d'achat au-dessus de l'EMA200
        entry = e["EMA200"] + 0.3 * a
        stop = e["bas compression"] - 0.3 * a
        kind = "ordre stop d'achat (déclenché seulement si le prix casse l'EMA200)"
    tg = setups.swing_levels(dfe, entry, L=5, days=TF_DAYS.get(tf, 3), bar_min=TF_MIN.get(tf, data.TF_MIN.get(tf, 15)))
    risk = entry - stop
    t1 = tg[0] if tg and tg[0] > entry + risk else entry + 2 * risk   # objectif trop proche → 2R
    return {"type d'entrée": kind, "entrée": entry, "stop": stop, "objectifs": [t1] + [x for x in tg if x > t1][:1],
            "entrée max": (t1 + RR_MIN * stop) / (1 + RR_MIN), "sortie au temps": None}


def scan(top_n=150, ema_tf="1h", preset="normal", progress=None):
    t0 = time.time()
    say = progress or (lambda *a: None)
    say(0.02, "Liste des cryptos…")
    U = data.universe(top_n)
    syms = U.crypto.tolist()
    src = U.source.iat[0] if len(U) else "binance"
    say(0.05, f"Bougies M15 de {len(syms)} cryptos…")
    M15 = data.many_candles(syms + (["BTC"] if "BTC" not in syms else []), "15m", 1000, src,
                            progress=lambda i, n: say(0.05 + 0.35 * i / n, f"Bougies M15 : {i}/{n}"))
    if ema_tf == "15m":
        TFD = M15
    else:
        TFD = data.many_candles(syms, ema_tf, 1000, src,
                                progress=lambda i, n: say(0.40 + 0.30 * i / n, f"Bougies {ema_tf.upper()} : {i}/{n}"))
    btc24, btc4 = btc_context(M15.get("BTC", (None,))[0])

    say(0.72, "Recherche des setups…")
    cands, near, div_other, invalid = [], [], [], []
    errors = []
    for s in syms:
        if s not in M15: continue
        try:
            m15, price = M15[s]
            m15e = setups.enrich(m15)
            ds = [d for d in setups.divergences(m15e, DIV_HOURS)]
            d_ok = [d for d in ds if not d["invalidé"] and price > d["invalidation"]]
            d_bad = [d for d in ds if d not in d_ok]
            e, dfe = None, None
            if s in TFD:
                dfe = setups.enrich(TFD[s][0]) if ema_tf != "15m" else m15e
                e = setups.ema_state(dfe, price, preset)
            cross = setups.ema_cross_up(m15e)
            div = d_ok[-1] if d_ok else None
            base = {"crypto": s, "prix": price, "m15": m15e, "dfe": dfe, "ema": e, "div": div, "cross": cross}
            if d_bad and not d_ok:
                invalid.append({"crypto": s, "entrée": d_bad[-1]["entrée"], "invalidation": d_bad[-1]["invalidation"], "prix": price})
            if e and e["statut"] == "break":
                cands.append(dict(base, setup="🚀 Cassure de compression EMA", prio=0))
            elif div and div["retenu"]:
                cands.append(dict(base, setup="🔀 Divergence RSI M15", prio=1))
            elif e and e["statut"] == "comp":
                cands.append(dict(base, setup="🟢 Compression EMA", prio=2))
            else:
                if e and e["statut"] == "near": near.append({"crypto": s, "prix": price, "écart %": e["écart %"], "score": e["score"]})
                if div and not div["retenu"]: div_other.append({"crypto": s, "baisse préalable %": div["baisse préalable %"], "prix": price})
        except Exception as ex:          # une crypto aux données bizarres ne doit pas faire échouer tout le scan
            errors.append(f"{s} : {type(ex).__name__} {ex}")

    cands.sort(key=lambda c: (c["prio"], c["ema"]["score"] if c["ema"] else 0))
    detail = cands[:DETAIL_MAX]

    say(0.78, f"Positions et actualité de {len(detail)} cryptos…")
    def enrich_one(c):
        try: c["pos"] = positions.analyse(c["crypto"])
        except Exception as ex: c["pos"] = {"R": {}, "facts": [], "verdict": [f"positions indisponibles ({type(ex).__name__})"], "status": {}}
        try:
            name = news.coin_name(c["crypto"])
            c["news"], c["news_sum"] = news.news(c["crypto"], name)
        except Exception:
            c["news"], c["news_sum"] = pd.DataFrame(), {}
        return c
    with ThreadPoolExecutor(4) as pool:
        detail = list(pool.map(enrich_one, detail))

    say(0.95, "Verdicts…")
    ok = []
    for c in detail:
        try:
            ok.append(read(c, btc24, btc4, ema_tf))
        except Exception as ex:
            errors.append(f"{c['crypto']} : {type(ex).__name__} {ex}")
    detail = ok
    order = {"🟢": 0, "🟡": 1, "🔴": 2}
    detail.sort(key=lambda c: (order[c["verdict"][0]], c["prio"]))
    say(1.0, "Terminé")
    return {"detail": detail, "autres": cands[DETAIL_MAX:], "near": sorted(near, key=lambda x: x["score"]),
            "div_other": div_other, "invalid": invalid, "btc24": btc24, "btc4": btc4, "n": len(M15), "src": src,
            "ema_tf": ema_tf, "preset": preset, "erreurs": errors, "durée": time.time() - t0, "heure": pd.Timestamp.now(tz="Europe/Paris")}


def read(c, btc24, btc4, ema_tf):
    price, d, e = c["prix"], c["div"], c["ema"]
    pros, cons = [], []
    if c["prio"] == 1:
        p = plan_div(c["m15"], price, d)
        drop = d["baisse préalable %"]
        if -30 <= drop <= -20: pros.append(f"baisse préalable {drop:.0f} % : zone idéale (58 % de réussite sur 30 j)")
        elif drop < -30: cons.append(f"baisse préalable {drop:.0f} % : plus un effondrement qu'une capitulation")
        else: pros.append(f"baisse préalable {drop:.0f} % : profil retenu")
        if btc4 <= -1: pros.append("BTC en baisse sur 4 h : capitulation commune, meilleur cas historique (66 %)")
        late = (price / d["prix entrée"] - 1) * 100
        if late > LATE_PCT: cons.append(f"déjà +{late:.1f} % depuis le signal")
    else:
        p = plan_ema(c["dfe"], price, e, ema_tf)
        if e["statut"] == "break": pros.append(f"compression cassée il y a {e['cassure il y a']} bougie(s) {TFL.get(ema_tf, ema_tf)}")
        if d and d["retenu"]: pros.append("divergence RSI M15 en même temps")
    if c["cross"] is not None: pros.append("EMA20 vient de croiser l'EMA50 en M15 " + ("(bougie qui vient de clôturer)" if c["cross"] == 0 else f"(il y a {c['cross']} bougie(s))"))
    if btc24 >= 2: pros.append(f"BTC en hausse ({btc24:+.1f} % sur 24 h)")
    elif btc24 <= -2 and c["prio"] != 1: cons.append(f"BTC en baisse ({btc24:+.1f} % sur 24 h)")
    entry, stop, t1 = p["entrée"], p["stop"], p["objectifs"][0]
    risk = (entry - stop) / entry * 100
    rr = (t1 - entry) / (entry - stop) if entry > stop else np.nan
    p.update({"risque %": -risk, "gain 1 %": (t1 / entry - 1) * 100, "gain/risque": rr})
    (pros if rr >= RR_MIN else cons).append(f"gain/risque {rr:.1f}")
    if risk < 1: cons.append(f"stop très serré ({risk:.1f} %) : une mèche suffit")
    if risk > 10: cons.append(f"stop large ({risk:.0f} %)")
    if c["prio"] < 2:
        pr = setups.p_target_first(c["m15"], price, t1, stop)
        p["proba objectif 1"] = pr
        if pr >= 45: pros.append(f"{pr:.0f} % de chances de toucher l'objectif 1 avant le stop (24 h)")
        elif pr < 30: cons.append(f"seulement {pr:.0f} % de chances de toucher l'objectif 1 avant le stop")
    pp, pc = positions_pros_cons(c["pos"]["R"]); pros += pp; cons += pc
    npos, ncon = news_pros_cons(c.get("news_sum")); pros += npos; cons += ncon
    sc = len(pros) - len(cons)
    need = 2 if c["prio"] == 1 else 3      # compression EMA non validée sur l'historique : un argument de plus exigé
    if c["prio"] == 2:
        v = "🟡 Préparer un ordre" if sc >= 1 else "🔴 Passer"
    elif (sc >= need and rr >= RR_MIN and not (c["prio"] == 1 and (price / d["prix entrée"] - 1) * 100 > LATE_PCT)
          and not (p.get("proba objectif 1", 100) < 30)):
        v = "🟢 Entrée possible"
    elif sc >= 0:
        v = "🟡 À surveiller"
    else:
        v = "🔴 Passer"
    if v.startswith("🟡") and c["prio"] == 1 and price > p["entrée max"]:
        p["conseil"] = f"⏳ attendre un repli : ordre limite vers {p['entrée max']:.6g}"
    c.update(plan=p, pros=pros, cons=cons, verdict=v, score=sc)
    return c
