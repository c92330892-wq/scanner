"""Positions : funding, open interest, spot vs futures, achats agressifs, long/short, liquidations, prime coréenne."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import QUOTE, get_json

HOURS, SHORT_H = 72, 4
OI_FLAT = 1.0          # variation d'open interest sous ±1 % = stable (pas de conclusion)


def _ts(x, unit="ms"):
    return pd.to_datetime(pd.to_numeric(pd.Series(x)), unit=unit, utc=True)


def _requests(sym):
    pair, inst = sym + QUOTE, f"{sym}-{QUOTE}-SWAP"
    bn = "https://fapi.binance.com"
    return {
        "bn_spot": ("https://data-api.binance.vision/api/v3/klines", dict(symbol=pair, interval="1h", limit=HOURS)),
        "bn_perp": (bn + "/fapi/v1/klines", dict(symbol=pair, interval="1h", limit=HOURS)),
        "bn_fund_now": (bn + "/fapi/v1/premiumIndex", dict(symbol=pair)),
        "bn_oi": (bn + "/futures/data/openInterestHist", dict(symbol=pair, period="1h", limit=HOURS)),
        "bn_ls_acc": (bn + "/futures/data/globalLongShortAccountRatio", dict(symbol=pair, period="1h", limit=HOURS)),
        "bn_ls_top": (bn + "/futures/data/topLongShortPositionRatio", dict(symbol=pair, period="1h", limit=HOURS)),
        "okx_spot": ("https://www.okx.com/api/v5/market/candles", dict(instId=f"{sym}-{QUOTE}", bar="1H", limit=HOURS)),
        "okx_perp": ("https://www.okx.com/api/v5/market/candles", dict(instId=inst, bar="1H", limit=HOURS)),
        "okx_fund_now": ("https://www.okx.com/api/v5/public/funding-rate", dict(instId=inst)),
        "okx_fund": ("https://www.okx.com/api/v5/public/funding-rate-history", dict(instId=inst, limit=30)),
        "okx_oi": ("https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume", dict(ccy=sym, period="1H")),
        "okx_ls": ("https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio", dict(ccy=sym, period="1H")),
        "okx_tk_spot": ("https://www.okx.com/api/v5/rubik/stat/taker-volume", dict(ccy=sym, instType="SPOT", period="1H")),
        "okx_tk_perp": ("https://www.okx.com/api/v5/rubik/stat/taker-volume", dict(ccy=sym, instType="CONTRACTS", period="1H")),
        "gate": ("https://api.gateio.ws/api/v4/futures/usdt/contract_stats", dict(contract=f"{sym}_{QUOTE}", interval="1h", limit=HOURS)),
        "gate_fund": ("https://api.gateio.ws/api/v4/futures/usdt/funding_rate", dict(contract=f"{sym}_{QUOTE}", limit=30)),
        "bybit": ("https://api.bybit.com/v5/market/tickers", dict(category="linear", symbol=pair)),
        "up": ("https://api.upbit.com/v1/candles/minutes/60", dict(market=f"KRW-{sym}", count=HOURS)),
        "up_usdt": ("https://api.upbit.com/v1/candles/minutes/60", dict(market="KRW-USDT", count=HOURS)),
    }


def _okx_data(j):
    return j["data"] if isinstance(j, dict) and j.get("code") in ("0", 0) and j.get("data") else None


def fetch(sym):
    reqs = _requests(sym)
    with ThreadPoolExecutor(10) as pool:
        futs = {k: pool.submit(get_json, u, p, 10) for k, (u, p) in reqs.items()}
        raw = {k: f.result() for k, f in futs.items()}
    J = {k: v[0] for k, v in raw.items()}
    status = {k: ("✅" if v[0] else "❌ " + v[1]) for k, v in raw.items()}
    D = {}

    def kl(j):
        if not isinstance(j, list) or not j: return None
        d = pd.DataFrame([x[:11] for x in j], columns=["t", "o", "h", "l", "c", "v", "ct", "qv", "n", "tbv", "tbqv"])
        out = pd.DataFrame({"close": d.c.astype(float).to_numpy(), "vol_usd": d.qv.astype(float).to_numpy(),
                            "buy_usd": d.tbqv.astype(float).to_numpy()}, index=_ts(d.t))
        return out
    D["bn_spot"], D["bn_perp"] = kl(J["bn_spot"]), kl(J["bn_perp"])
    D["bn_fund_now"] = float(J["bn_fund_now"]["lastFundingRate"]) * 100 if isinstance(J["bn_fund_now"], dict) and "lastFundingRate" in J["bn_fund_now"] else None
    D["bn_oi"] = (pd.Series([float(x["sumOpenInterestValue"]) for x in J["bn_oi"]], index=_ts([x["timestamp"] for x in J["bn_oi"]]))
                  if isinstance(J["bn_oi"], list) and J["bn_oi"] else None)
    for k in ("bn_ls_acc", "bn_ls_top"):
        j = J[k]
        D[k] = pd.Series([float(x["longShortRatio"]) for x in j], index=_ts([x["timestamp"] for x in j])) if isinstance(j, list) and j else None

    def okc(j, perp):
        d = _okx_data(j)
        if not d: return None
        d = pd.DataFrame([x[:8] for x in d], columns=["t", "o", "h", "l", "c", "vol", "volCcy", "volQuote"])
        usd = d.volQuote.astype(float) if perp else d.volCcy.astype(float)
        return pd.DataFrame({"close": d.c.astype(float).to_numpy(), "vol_usd": usd.to_numpy()}, index=_ts(d.t)).sort_index()
    D["okx_spot"], D["okx_perp"] = okc(J["okx_spot"], False), okc(J["okx_perp"], True)
    d = _okx_data(J["okx_fund_now"]); D["okx_fund_now"] = float(d[0]["fundingRate"]) * 100 if d else None
    d = _okx_data(J["okx_fund"])
    D["okx_fund"] = (pd.Series([float(x["realizedRate"] or x["fundingRate"]) * 100 for x in d], index=_ts([x["fundingTime"] for x in d])).sort_index()
                     if d else None)
    d = _okx_data(J["okx_oi"])
    D["okx_oi"] = pd.Series([float(x[1]) for x in d], index=_ts([x[0] for x in d])).sort_index() if d else None
    d = _okx_data(J["okx_ls"])
    D["okx_ls"] = pd.Series([float(x[1]) for x in d], index=_ts([x[0] for x in d])).sort_index() if d else None
    for k in ("okx_tk_spot", "okx_tk_perp"):
        d = _okx_data(J[k])
        D[k] = (pd.DataFrame([[float(x[1]), float(x[2])] for x in d], index=_ts([x[0] for x in d]), columns=["sell", "buy"]).sort_index()
                if d else None)
    j = J["gate"]
    if isinstance(j, list) and j:
        g = pd.DataFrame(j); g.index = _ts(g.pop("time"), unit="s"); D["gate"] = g.sort_index().apply(pd.to_numeric, errors="coerce")
    else:
        D["gate"] = None
    j = J["gate_fund"]
    D["gate_fund"] = pd.Series([float(x["r"]) * 100 for x in j], index=_ts([x["t"] for x in j], unit="s")).sort_index() if isinstance(j, list) and j else None
    j = J["bybit"]
    D["bybit"] = j["result"]["list"][0] if isinstance(j, dict) and j.get("result", {}).get("list") else None
    for k in ("up", "up_usdt"):
        j = J[k]
        if isinstance(j, list) and j:
            d = pd.DataFrame(j)
            s = pd.DataFrame({"close": d.trade_price.astype(float).to_numpy(), "vol_krw": d.candle_acc_trade_price.astype(float).to_numpy()},
                             index=pd.to_datetime(d.candle_date_time_utc, utc=True))
            D[k] = s.sort_index()
        else:
            D[k] = None
    cut = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=HOURS + 24)
    for k in ("okx_oi", "okx_ls", "okx_tk_spot", "okx_tk_perp", "okx_fund", "gate_fund"):
        if D.get(k) is not None: D[k] = D[k][D[k].index >= cut]
    return D, status


def _last_h(s, h):
    if s is None or not len(s): return s
    return s[s.index > s.index[-1] - pd.Timedelta(hours=h)]


def _chg(s, h):
    if s is None or len(s) < 2: return np.nan
    past = s[s.index <= s.index[-1] - pd.Timedelta(hours=h)]
    return (s.iat[-1] / past.iat[-1] - 1) * 100 if len(past) and past.iat[-1] else np.nan


def analyse(sym):
    """Renvoie {'R': mesures, 'facts': [markdown], 'verdict': [markdown], 'status': {...}, 'D': données}."""
    D, status = fetch(sym)
    R, F, V = {}, [], []
    price = next((D[k].close for k in ("bn_spot", "okx_spot", "bn_perp", "okx_perp") if D[k] is not None), None)
    PRICE = price.iat[-1] if price is not None else np.nan
    R["prix"] = PRICE

    # funding
    funds = {k: v for k, v in [("Binance", D["bn_fund_now"]), ("OKX", D["okx_fund_now"]),
                               ("Gate", D["gate_fund"].iat[-1] if D["gate_fund"] is not None and len(D["gate_fund"]) else None),
                               ("Bybit", float(D["bybit"]["fundingRate"]) * 100 if D["bybit"] and D["bybit"].get("fundingRate") else None)]
             if v is not None}
    if funds:
        f = float(np.mean(list(funds.values()))); R["funding"] = f
        if f < -0.01:   m = "🟢 **négatif** : beaucoup de shorts → carburant pour un rachat de shorts si le prix monte"
        elif f < 0:     m = "⚪ légèrement négatif : un peu plus de shorts que de longs"
        elif f < 0.02:  m = "⚪ neutre"
        elif f < 0.05:  m = "🟡 positif : les acheteurs à levier dominent"
        else:           m = "🔴 **très positif** : trop de longs à levier → risque de purge"
        F.append("**Funding** : " + " · ".join(f"{k} {v:+.4f} %" for k, v in funds.items()) + f" → {m}")

    # open interest vs prix
    oi = (D["bn_oi"] if D["bn_oi"] is not None else D["okx_oi"] if D["okx_oi"] is not None
          else D["gate"].open_interest_usd if D["gate"] is not None and "open_interest_usd" in D["gate"] else None)
    if oi is not None and price is not None:
        for h in (SHORT_H, 24):
            dp, doi = _chg(price, h), _chg(oi, h)
            if np.isnan(dp) or np.isnan(doi): continue
            if abs(doi) < OI_FLAT:    m = "⚪ open interest **stable** : pas de levier ajouté ni retiré"
            elif dp >= 0 and doi > 0: m = "📈 nouveaux **longs** à levier"
            elif dp >= 0:             m = "🔁 **rachat de shorts** (hausse fragile si le spot ne suit pas)"
            elif doi > 0:             m = "📉 nouveaux **shorts**"
            else:                     m = "🧹 longs qui sortent / **liquidations** (purge du levier)"
            F.append(f"**{h} h** : prix {dp:+.1f} % · open interest {doi:+.1f} % → {m}")
            R[f"prix {h}h"], R[f"OI {h}h"] = dp, doi
        R["OI $"] = oi.iat[-1]

    # spot vs futures
    def vs(df, h, col="vol_usd"): return _last_h(df[col], h).sum() if df is not None else 0.0
    up_usd = None
    if D["up"] is not None and D["up_usdt"] is not None:
        rate = D["up_usdt"].close.reindex(D["up"].index, method="ffill")
        up_usd = (D["up"].vol_krw / rate).rename("vol_usd").to_frame()
    for h in (SHORT_H, 24):
        upv = vs(up_usd, h) if up_usd is not None else 0.0
        spot = vs(D["bn_spot"], h) + vs(D["okx_spot"], h) + upv
        perp = vs(D["bn_perp"], h) + vs(D["okx_perp"], h)
        if spot and perp:
            ratio = perp / spot; R[f"futures/spot {h}h"] = ratio
            # repères : sur les alts, 3 à 10 × est courant (OKX/Binance futures très liquides)
            m = "🔴 levier très dominant" if ratio > 10 else "🟢 spot important (vrais achats/ventes)" if ratio < 3 else "⚪ normal pour un alt"
            F.append(f"**Volume {h} h** (Binance + OKX + Upbit seulement, pas tout le marché) : futures {perp / 1e6:.1f} M$ · spot {spot / 1e6:.1f} M$ (dont Upbit {upv / 1e6:.1f} M$) → {ratio:.1f} × · {m}")
            if h == 24 and spot: R["part Upbit %"] = upv / spot * 100

    # achats agressifs
    def bs(df, h, buy="buy_usd", tot="vol_usd"):
        if df is None: return np.nan
        x = _last_h(df, h); return x[buy].sum() / x[tot].sum() * 100 if x[tot].sum() else np.nan
    parts = []
    for lab, v in [("spot Binance", bs(D["bn_spot"], SHORT_H)), ("futures Binance", bs(D["bn_perp"], SHORT_H)),
                   ("spot OKX", bs(D["okx_tk_spot"].assign(t=lambda d: d.buy + d.sell) if D["okx_tk_spot"] is not None else None, SHORT_H, "buy", "t")),
                   ("futures OKX", bs(D["okx_tk_perp"].assign(t=lambda d: d.buy + d.sell) if D["okx_tk_perp"] is not None else None, SHORT_H, "buy", "t"))]:
        if not np.isnan(v):
            parts.append(f"{lab} {'🟢' if v > 52 else '🔴' if v < 48 else '⚪'} {v:.0f} %"); R[f"achats {lab}"] = v
    if parts: F.append(f"**Achats au marché {SHORT_H} h** : " + " · ".join(parts))

    # long / short
    ls = []
    for lab, s in [("comptes Binance", D["bn_ls_acc"]), ("gros traders Binance", D["bn_ls_top"]), ("comptes OKX", D["okx_ls"]),
                   ("comptes Gate", D["gate"].lsr_account if D["gate"] is not None and "lsr_account" in D["gate"] else None)]:
        if s is not None and len(s):
            prev = s[s.index <= s.index[-1] - pd.Timedelta(hours=24)]
            ls.append(f"{lab} **{s.iat[-1]:.2f}**" + (f" (24 h avant {prev.iat[-1]:.2f})" if len(prev) else ""))
            R[f"L/S {lab}"] = s.iat[-1]
            if len(prev): R[f"L/S {lab} 24h avant"] = prev.iat[-1]
    if ls: F.append("**Long/short** (> 1 = plus de longs) : " + " · ".join(ls))

    # liquidations (Gate)
    g = D["gate"]
    if g is not None and {"long_liq_usd", "short_liq_usd"} <= set(g.columns):
        x = _last_h(g, 24); L, S = x.long_liq_usd.sum(), x.short_liq_usd.sum()
        if L + S > 0:
            m = ("⚪ montants trop faibles pour conclure" if L + S < 20_000 else
                 "🔴 surtout des longs" if L > 2 * S else "🟢 surtout des shorts (squeeze)" if S > 2 * L else "⚪ équilibré")
            F.append(f"**Liquidations 24 h** (Gate) : longs {L / 1e3:.0f} k$ · shorts {S / 1e3:.0f} k$ → {m}")

    # prime coréenne
    if D["up"] is not None and D["up_usdt"] is not None and not np.isnan(PRICE):
        usd = D["up"].close / D["up_usdt"].close.reindex(D["up"].index, method="ffill")
        prem = (usd.iat[-1] / PRICE - 1) * 100; R["prime coréenne"] = prem
        p4 = None
        if price is not None and len(usd) > 5:
            ref = price.reindex(usd.index, method="ffill")
            p4 = (usd.iat[-5] / ref.iat[-5] - 1) * 100 if pd.notna(ref.iat[-5]) else None
            R["prime coréenne 4h avant"] = p4
        m = "🟢 demande coréenne forte" if prem > 2 else "🟡 Corée acheteuse" if prem > 0.5 else "🔴 Corée vendeuse" if prem < -1 else "⚪ neutre"
        F.append(f"**Prime coréenne** (Upbit vs Binance) : {prem:+.2f} %" + (f" (4 h avant {p4:+.2f} %)" if p4 is not None else "") + f" → {m}")

    # résumé
    dp, doi = R.get(f"prix {SHORT_H}h"), R.get(f"OI {SHORT_H}h")
    if dp is not None and doi is not None:
        N = nets(D); ns4, nf4 = (float(_last_h(N[c], SHORT_H).sum()) if c in N else np.nan for c in ("net spot $", "net futures $"))
        if abs(doi) < OI_FLAT and np.isfinite(nf4) and abs(nf4) > 2 * abs(ns4 if np.isfinite(ns4) else 0) and abs(nf4) >= 50_000:
            k_ = lambda v: f"{v / 1e3:+,.0f} k$".replace(",", " ") if np.isfinite(v) else "?"
            V.append(f"Open interest stable, mais ce sont les **futures** qui {'achètent' if nf4 > 0 else 'vendent'} au marché "
                     f"({k_(nf4)} en {SHORT_H} h, spot {k_(ns4)}) : des positions à levier changent de main, ce n'est pas le spot qui mène.")
        elif abs(doi) < OI_FLAT:
            V.append("Le mouvement récent vient surtout du **spot** (open interest stable) : prises de profit ou vrais achats, pas du levier.")
        elif dp > 0 and doi < 0:
            V.append("La hausse récente ressemble à un **rachat de shorts** : elle s'essouffle souvent si le spot ne prend pas le relais.")
        elif dp > 0:
            V.append("La hausse récente est portée par de **nouveaux longs à levier** : surveiller le funding.")
        elif doi > 0:
            V.append("La baisse récente vient de **nouveaux shorts** : si le prix rebondit, ils peuvent devoir racheter (squeeze).")
        else:
            V.append("La baisse récente est une **purge du levier** : souvent proche d'un creux de court terme une fois terminée.")
    pk, pk4 = R.get("prime coréenne"), R.get("prime coréenne 4h avant")
    if pk is not None and pk4 is not None and R.get("part Upbit %", 0) > 15:
        if pk - pk4 > 0.7: V.append(f"La **Corée accélère** (prime {pk4:+.1f} → {pk:+.1f} %, Upbit = {R['part Upbit %']:.0f} % du spot) : moteur haussier.")
        elif pk4 - pk > 0.7: V.append(f"La **demande coréenne retombe** (prime {pk4:+.1f} → {pk:+.1f} %) : le moteur s'éteint.")
    if not V: V.append("Pas assez de données pour conclure.")
    TL = timeline(D, price, oi, up_usd)
    if TL is not None and len(TL) and {"prix %", "OI %"} <= set(TL.columns):
        R["prix 1h"], R["OI 1h"] = TL["prix %"].iat[-1], TL["OI %"].iat[-1]
    mv = since_low(TL, D)
    return {"R": R, "facts": F, "verdict": V, "status": status, "D": D, "timeline": TL, "move": mv}


def _net(df):
    """Achats nets au marché en $ (acheteurs agressifs − vendeurs agressifs), bougies Binance."""
    return (2 * df.buy_usd - df.vol_usd) if df is not None else None


def _net_okx(tk, kl):
    """OKX : part nette des achats au marché × volume en $ de l'heure (indépendant de l'unité du flux OKX)."""
    if tk is None or kl is None or not len(tk) or not len(kl): return None
    tot = tk.buy + tk.sell
    share = ((tk.buy - tk.sell) / tot.where(tot > 0)).reindex(kl.index)
    return (share * kl.vol_usd).dropna()


def nets(D):
    """Achats nets en $ par heure : spot et futures, Binance + OKX (ce qui répond)."""
    out = {}
    for lab, parts in (("net spot $", (_net(D.get("bn_spot")), _net_okx(D.get("okx_tk_spot"), D.get("okx_spot")))),
                       ("net futures $", (_net(D.get("bn_perp")), _net_okx(D.get("okx_tk_perp"), D.get("okx_perp"))))):
        parts = [x for x in parts if x is not None and len(x)]
        if parts: out[lab] = pd.concat(parts, axis=1).sum(axis=1, min_count=1)
    return out


def timeline(D, price, oi, up_usd, hours=12):
    """Heure par heure : prix, open interest, achats nets spot / futures (Binance), volume Upbit, prime coréenne."""
    if price is None or len(price) < 3: return None
    idx = price.index[-(hours + 1):]
    T = pd.DataFrame(index=idx)
    T["prix"] = price.reindex(idx)
    T["prix %"] = price.pct_change().reindex(idx) * 100
    if oi is not None and len(oi) > 2:
        o = oi.reindex(price.index, method="ffill")
        T["OI %"] = o.pct_change().reindex(idx) * 100
    for lab, n in nets(D).items(): T[lab] = n.reindex(idx)
    if up_usd is not None:
        T["Upbit $"] = up_usd.vol_usd.reindex(idx)
        if D.get("up") is not None and D.get("up_usdt") is not None:
            usd = D["up"].close / D["up_usdt"].close.reindex(D["up"].index, method="ffill")
            T["prime KR %"] = (usd.reindex(idx) / T.prix - 1) * 100
    T = T.iloc[1:]
    T.index = T.index.tz_convert("Europe/Paris").strftime("%d/%m %Hh")
    return T


def since_low(TL, D, look=24):
    """Depuis le plus bas des 24 dernières heures : qui a fait monter le prix ?"""
    s = D.get("bn_spot") if D.get("bn_spot") is not None else D.get("okx_spot")
    if s is None or len(s) < 6: return None
    x = s.close.iloc[-look:]
    i = x.values.argmin()
    if i >= len(x) - 1: return {"texte": ["Le prix est sur son plus bas des 24 h : pas encore de rebond à expliquer."]}
    t0 = x.index[i]; h = len(x) - 1 - i
    M = {"depuis": t0.tz_convert("Europe/Paris").strftime("%d/%m %Hh"), "heures": h, "prix %": (x.iat[-1] / x.iat[i] - 1) * 100}
    oi = D.get("bn_oi") if D.get("bn_oi") is not None else D.get("okx_oi")
    if oi is not None and len(oi):
        a = oi[oi.index <= t0]
        if len(a) and a.iat[-1]: M["OI %"] = (oi.iat[-1] / a.iat[-1] - 1) * 100
    for lab, n in nets(D).items(): M[lab] = n[n.index > t0].sum()
    g = D.get("gate")
    if g is not None and {"long_liq_usd", "short_liq_usd"} <= set(g.columns):
        y = g[g.index > t0]; M["liq shorts $"], M["liq longs $"] = y.short_liq_usd.sum(), y.long_liq_usd.sum()
    if D.get("up") is not None and D.get("up_usdt") is not None:
        # prime au plus bas puis maintenant (même convention que le tableau heure par heure : bougies indexées par leur début)
        kr = (D["up"].close / D["up_usdt"].close.reindex(D["up"].index, method="ffill") / s.close.reindex(D["up"].index) - 1) * 100
        kr = kr[kr.index >= t0].dropna()
        if len(kr) >= 2: M["prime KR"] = (kr.iat[0], kr.iat[-1])
    # lecture
    L = [f"Depuis le plus bas ({M['depuis']}, il y a {h} h) : prix {M['prix %']:+.1f} %"]
    doi = M.get("OI %"); ns, nf = M.get("net spot $"), M.get("net futures $")
    if doi is not None:
        L.append(f"open interest {doi:+.1f} % → " + ("des shorts se ferment (rachat de shorts)" if doi < -OI_FLAT and M["prix %"] > 0
                 else "de nouveaux longs à levier entrent" if doi > OI_FLAT and M["prix %"] > 0
                 else "levier stable (ni ajouté ni retiré)" if abs(doi) <= OI_FLAT
                 else "nouveaux shorts" if doi > 0 else "des longs sortent"))
    if ns is not None and nf is not None:
        L.append(f"achats nets (Binance + OKX) : spot {ns / 1e6:+.2f} M$ · futures {nf / 1e6:+.2f} M$ → "
                 + (("les deux poussent, surtout les **futures**" if nf > ns else "les deux poussent, surtout le **spot** (vrais acheteurs)")
                    if ns > 0 and nf > 0
                    else "le **spot** pousse (vrais acheteurs)" if ns > 0 and ns >= abs(nf) * 0.5
                    else "ce sont les **futures** qui poussent" if nf > 0 and ns <= 0
                    else ("vendeurs au marché majoritaires malgré la hausse : ce sont des ordres d'achat limites qui absorbent "
                          "(ou le prix suit BTC), pas des acheteurs pressés" if M["prix %"] >= 0.5 else "les vendeurs pressés dominent")))
    if "liq shorts $" in M and M["liq shorts $"] + M["liq longs $"] > 0:
        L.append(f"liquidations Gate : shorts {M['liq shorts $'] / 1e3:.0f} k$ · longs {M['liq longs $'] / 1e3:.0f} k$"
                 + (" → shorts liquidés (squeeze)" if M["liq shorts $"] > 2 * M["liq longs $"] else ""))
    if "prime KR" in M:
        a, b = M["prime KR"]
        L.append(f"prime coréenne {a:+.2f} % → {b:+.2f} % → " + ("la Corée achète plus fort" if b - a > 0.5 else
                 "la Corée lâche" if a - b > 0.5 else "pas de changement côté Corée"))
    if TL is not None and len(TL) and {"prix %", "OI %"} <= set(TL.columns):
        r = TL.iloc[-1]; dp1, do1 = r["prix %"], r["OI %"]
        if pd.notna(dp1) and pd.notna(do1) and abs(do1) >= OI_FLAT:
            lab = ("nouveaux longs" if dp1 >= 0 and do1 > 0 else "rachat de shorts" if dp1 >= 0
                   else "nouveaux shorts (ou longs piégés)" if do1 > 0 else "longs qui sortent")
            L.append(f"dernière heure ({TL.index[-1]}, en cours) : prix {dp1:+.1f} % · open interest {do1:+.1f} % → **{lab}**")
    M["texte"] = L
    return M
