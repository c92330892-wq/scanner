"""Historique des flux pour rejouer le passé : futures Gate (open interest, long/short, acheteurs agressifs,
liquidations, funding) et Upbit (prime coréenne, part de la Corée dans le volume).

Règle anti-triche : pour un signal clôturé à l'heure T, on n'utilise que des données publiées avant T
(stats futures arrêtées à T − 1 h, bougies Upbit terminées avant T, funding déjà versé)."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import threading

from data import QUOTE, SESSION, get_json

GATE = "https://api.gateio.ws/api/v4/futures/usdt"
UPBIT = "https://api.upbit.com/v1"
HL = "https://api.hyperliquid.xyz/info"
_UP_LOCK, _UP_LAST = threading.Lock(), [0.0]


def _upbit_wait():
    """Upbit : 10 requêtes / s maximum, tous fils confondus (plusieurs cryptos sont lues en parallèle)."""
    with _UP_LOCK:
        d = _UP_LAST[0] + 0.13 - time.time()
        if d > 0: time.sleep(d)
        _UP_LAST[0] = time.time()
LAG = pd.Timedelta(hours=1)        # une stat Gate « 1 h » horodatée t peut couvrir l'heure qui suit t


def gate_stats(sym, start):
    """Stats horaires Gate depuis `start` (DataFrame indexé par l'heure UTC) ou None."""
    rows, frm = [], int(start.timestamp())
    end = int(pd.Timestamp.now(tz="UTC").timestamp())
    for _ in range(40):
        j, _st = get_json(GATE + "/contract_stats", dict(contract=f"{sym}_{QUOTE}", interval="1h", **{"from": frm}, limit=100), 15)
        if not isinstance(j, list) or not j: break
        rows += j
        last = max(int(x.get("time", 0)) for x in j)
        if last + 3600 <= frm or last + 3600 > end: break
        frm = last + 3600
    if not rows: return None
    g = pd.DataFrame(rows)
    if "time" not in g: return None
    g.index = pd.to_datetime(pd.to_numeric(g.pop("time")), unit="s", utc=True)
    g = g[~g.index.duplicated()].sort_index().apply(pd.to_numeric, errors="coerce")
    return g[g.index >= start - pd.Timedelta(hours=30)]


def gate_funding(sym):
    j, _st = get_json(GATE + "/funding_rate", dict(contract=f"{sym}_{QUOTE}", limit=1000), 15)
    if not isinstance(j, list) or not j: return None
    s = pd.Series([float(x["r"]) * 100 for x in j], index=pd.to_datetime([int(x["t"]) for x in j], unit="s", utc=True))
    return s[~s.index.duplicated()].sort_index()


def gate_funding_hist(sym, start, pages=15):
    """Funding Gate depuis `start` : on remonte le temps par paquets de 1000 (paramètre `to`). Si l'API ignore `to`
    (aucun point plus ancien), on s'arrête : on garde alors ce qu'on a, sans erreur."""
    out, to = [], None
    for _ in range(pages):
        prm = dict(contract=f"{sym}_{QUOTE}", limit=1000)
        if to is not None: prm["to"] = to
        j, _st = get_json(GATE + "/funding_rate", prm, 15)
        if not isinstance(j, list) or not j: break
        ts = [int(x["t"]) for x in j]
        old = min(ts)
        if out and old >= min(int(x["t"]) for x in out): break          # rien de plus ancien : l'API ignore `to`
        out += j
        if old <= start.timestamp(): break
        to = old - 1
    if not out: return None
    s = pd.Series([float(x["r"]) * 100 for x in out], index=pd.to_datetime([int(x["t"]) for x in out], unit="s", utc=True))
    return s[~s.index.duplicated()].sort_index()


def upbit_markets():
    j, _st = get_json(UPBIT + "/market/all", dict(isDetails="false"), 15)
    return {x["market"].split("-", 1)[1] for x in j if str(x.get("market", "")).startswith("KRW-")} if isinstance(j, list) else set()


def upbit_hours(market, start):
    """Bougies 1 h Upbit (close en KRW, volume en KRW) depuis `start`, indexées par l'heure de début UTC."""
    rows, to = [], None
    for _ in range(30):
        p = dict(market=market, count=200)
        if to: p["to"] = to
        _upbit_wait()
        j, _st = get_json(UPBIT + "/candles/minutes/60", p, 15)
        if not isinstance(j, list) or not j: break
        rows += j
        first = min(x["candle_date_time_utc"] for x in j)
        if pd.Timestamp(first, tz="UTC") <= start or len(j) < 200: break
        to = first + "Z"
    if not rows: return None
    d = pd.DataFrame(rows)
    s = pd.DataFrame({"close": d.trade_price.astype(float).to_numpy(), "vol_krw": d.candle_acc_trade_price.astype(float).to_numpy()},
                     index=pd.to_datetime(d.candle_date_time_utc, utc=True))
    return s[~s.index.duplicated()].sort_index()


_HL_LOCK, _HL_LOG = threading.Lock(), []      # Hyperliquid : 1200 de « poids » par minute et par IP
HL_BUDGET = 1000                                 # on reste en dessous (marge)


def _hl_wait(weight):
    """Attend que la minute glissante laisse la place pour une requête de ce poids (tous fils confondus)."""
    while True:
        with _HL_LOCK:
            now = time.time()
            _HL_LOG[:] = [(t, w) for t, w in _HL_LOG if t > now - 60]
            if sum(w for _t, w in _HL_LOG) + weight <= HL_BUDGET:
                _HL_LOG.append((now, weight)); return
            wait = _HL_LOG[0][0] + 60 - now
        time.sleep(max(0.2, wait))


def _hl(body, weight=20):
    """POST Hyperliquid /info (ne lève jamais) : json ou None. weight = poids estimé de la requête."""
    for attempt in range(3):
        _hl_wait(weight)
        try:
            r = SESSION.post(HL, json=body, timeout=20)
            if r.status_code == 429 and attempt < 2: time.sleep(10); continue
            return r.json() if r.status_code == 200 else None
        except Exception:
            if attempt < 2: time.sleep(1); continue
            return None
    return None


def hl_universe():
    """Noms des perps Hyperliquid (ensemble vide si injoignable)."""
    j = _hl({"type": "meta"})
    return {x["name"] for x in j.get("universe", [])} if isinstance(j, dict) else set()


def hl_coin(sym, universe):
    """Nom du perp Hyperliquid (BTC, ou kPEPE pour les tokens à tout petit prix, cotés par 1000) ou None."""
    return sym if sym in universe else ("k" + sym if "k" + sym in universe else None)


def hl_candles(coin, start):
    """Bougies 1 h du perp Hyperliquid depuis `start` (Hyperliquid ne garde que les 5000 dernières) : close (ramené
    au prix d'un token : kPEPE ÷ 1000), volume en $. Une requête suffit en général (poids ≈ 20 + 1 par 60 bougies)."""
    rows, t = [], int(start.timestamp() * 1000)
    end = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    for _ in range(4):
        j = _hl({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": t, "endTime": end}},
                weight=20 + (end - t) // 3_600_000 // 60 + 1)
        if not isinstance(j, list) or not j: break
        rows += j
        last = max(int(x["t"]) for x in j)
        if last + 3_600_000 >= end or last < t: break
        t = last + 3_600_000
    if not rows: return None
    d = pd.DataFrame(rows)
    c = pd.to_numeric(d.c, errors="coerce").to_numpy() / (1000 if coin.startswith("k") else 1)
    out = pd.DataFrame({"close": c, "vol_usd": pd.to_numeric(d.v, errors="coerce").to_numpy() * (1000 if coin.startswith("k") else 1) * c},
                       index=pd.to_datetime(pd.to_numeric(d.t), unit="ms", utc=True))
    return out[~out.index.duplicated()].sort_index()


def fetch_all(syms, start, progress=None, korea=True):
    """{crypto: {'gate', 'fund', 'up'}} + {'_usdt': KRW-USDT} pour la période depuis `start` (korea=False : sans Upbit)."""
    say = progress or (lambda *a: None)
    kr = upbit_markets() if korea else set()
    out = {s: {} for s in syms}
    jobs = [(s, "gate") for s in syms] + [(s, "fund") for s in syms] + [(s, "up") for s in syms if s in kr]
    def run(job):
        s, k = job
        try:
            if k == "gate": return gate_stats(s, start)
            if k == "fund": return gate_funding(s)
            return upbit_hours(f"KRW-{s}", start)
        except Exception:
            return None
    usdt = upbit_hours("KRW-USDT", start) if kr else None
    with ThreadPoolExecutor(6) as pool:
        for i, (job, r) in enumerate(zip(jobs, pool.map(run, jobs))):
            out[job[0]][job[1]] = r
            say(i + 1, len(jobs))
    out["_usdt"] = usdt
    return out


FLOW_FEATS = {
    "spot net 1 h %": "achats − ventes au marché sur le spot Binance, dernière heure, en % du volume",
    "spot net 4 h %": "même chose sur 4 h",
    "OI 4 h %": "variation des positions ouvertes futures (Gate, en contrats) sur 4 h",
    "OI 24 h %": "même chose sur 24 h",
    "L/S comptes": "comptes acheteurs / vendeurs sur les futures Gate (> 1 = plus de comptes à l'achat)",
    "acheteurs futures 4 h %": "part des achats au marché sur les futures Gate, 4 h (50 = équilibre)",
    "liq shorts 4 h %": "part des liquidations de vendeurs dans les liquidations des 4 h (Gate)",
    "funding %": "dernier funding Gate (négatif = les vendeurs paient)",
    "prime KR %": "écart du prix Upbit (Corée) avec le prix mondial",
    "prime KR 4 h (pts)": "évolution de la prime coréenne sur 4 h",
    "part Corée 24 h %": "volume Upbit / (Upbit + spot Binance) sur 24 h",
    "prime HL %": "écart du perp Hyperliquid avec le spot Binance, dernière heure terminée (positif = acheteurs à levier pressés)",
    "prime HL 8 h %": "même écart en moyenne sur 8 h (ce qui fait le funding : positif = les acheteurs paient)",
    "volume HL / spot 24 h": "volume du perp Hyperliquid / volume spot Binance sur 24 h (élevé = hausse portée par le levier)",
    "volume HL 1 h ×": "volume Hyperliquid de la dernière heure terminée / médiane des 7 jours",
}


def _asof(s, t):
    """Dernière valeur de s à t (inclus) ou NaN."""
    if s is None or not len(s): return np.nan
    i = s.index.searchsorted(t, side="right") - 1
    return s.iat[i] if i >= 0 else np.nan


def _chg(s, t, h):
    a, b = _asof(s, t), _asof(s, t - pd.Timedelta(hours=h))
    return (a / b - 1) * 100 if b and np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan


def at_signal(F, df, k, bar_min, close_h=None):
    """Mesures de flux au signal (bougie k de df, clôturée à T = début + durée)."""
    T = df.index[k] + pd.Timedelta(minutes=bar_min)
    out = dict.fromkeys(FLOW_FEATS, np.nan)
    # spot Binance (taker buy) : bougies de la dernière heure / des 4 dernières heures jusqu'à k inclus
    if "buy_usd" in df:
        b, v = df.buy_usd.to_numpy(), df.vol_usd.to_numpy()
        for h, lab in ((1, "spot net 1 h %"), (4, "spot net 4 h %")):
            n = max(1, 60 * h // bar_min); sv = v[k - n + 1:k + 1].sum(); sb = b[k - n + 1:k + 1].sum()
            if sv > 0 and np.isfinite(sb): out[lab] = (2 * sb - sv) / sv * 100
    g = F.get("gate")
    if g is not None and len(g):
        tg = T - LAG
        oi = g["open_interest"] if "open_interest" in g else g.get("open_interest_usd")
        if oi is not None:
            oi = oi[oi > 0]
            out["OI 4 h %"], out["OI 24 h %"] = _chg(oi, tg, 4), _chg(oi, tg, 24)
        if "lsr_account" in g: out["L/S comptes"] = _asof(g.lsr_account[g.lsr_account > 0], tg)
        w = g[(g.index <= tg) & (g.index > tg - pd.Timedelta(hours=4))]
        if len(w) >= 3:
            if "lsr_taker" in w:
                r = w.lsr_taker[w.lsr_taker > 0]
                if len(r): out["acheteurs futures 4 h %"] = float((r / (1 + r)).mean() * 100)
            if {"long_liq_usd", "short_liq_usd"} <= set(w.columns):
                L, S = w.long_liq_usd.sum(), w.short_liq_usd.sum()
                if L + S > 0: out["liq shorts 4 h %"] = S / (L + S) * 100
    out["funding %"] = _asof(F.get("fund"), T)
    up, usdt = F.get("up"), F.get("_usdt")
    if up is not None and usdt is not None and len(up) and close_h is not None:
        tu = T.floor("h") - pd.Timedelta(hours=1)               # début de la dernière bougie Upbit 1 h terminée avant T
        def prem(t):
            # même heure partout : bougies indexées par leur heure de DÉBUT, toutes clôturées à t + 1 h ≤ T
            a, u, c = _asof(up.close, t), _asof(usdt.close, t), _asof(close_h, t)
            return (a / u / c - 1) * 100 if u and c and np.isfinite(a) else np.nan
        # la bougie Upbit doit exister à cette heure-là (sinon la crypto n'était pas listée ou pas échangée)
        if tu in up.index:
            out["prime KR %"] = prem(tu)
            if tu - pd.Timedelta(hours=4) in up.index:
                out["prime KR 4 h (pts)"] = out["prime KR %"] - prem(tu - pd.Timedelta(hours=4))
        w = up[(up.index <= tu) & (up.index > tu - pd.Timedelta(hours=24))]
        if len(w) >= 12:
            kr_usd = (w.vol_krw / usdt.close.reindex(w.index).ffill().bfill()).sum()
            bn = df.vol_usd.to_numpy()[max(0, k - 1440 // bar_min + 1):k + 1].sum()
            if np.isfinite(kr_usd) and kr_usd + bn > 0: out["part Corée 24 h %"] = kr_usd / (kr_usd + bn) * 100
    # Hyperliquid : bougies 1 h terminées avant T (début ≤ T − 1 h). Prime = perp Hyperliquid / spot Binance de la même heure.
    hc = F.get("hl")
    if hc is not None and len(hc):
        th = T.floor("h") - pd.Timedelta(hours=1)               # début de la dernière bougie 1 h terminée avant T
        if close_h is not None:
            b = close_h.reindex(hc.index)
            pr = (hc.close / b - 1) * 100
            pr = pr[(pr.abs() < 20)]                                # écart absurde = autre token sous le même nom
            if th in pr.index: out["prime HL %"] = pr[th]
            w8 = pr[(pr.index <= th) & (pr.index > th - pd.Timedelta(hours=8))]
            if len(w8) >= 6: out["prime HL 8 h %"] = w8.mean()
        w24 = hc[(hc.index <= th) & (hc.index > th - pd.Timedelta(hours=24))]
        if len(w24) >= 12:
            bn = df.vol_usd.to_numpy()[max(0, k - 1440 // bar_min + 1):k + 1].sum()
            if bn > 0: out["volume HL / spot 24 h"] = w24.vol_usd.sum() / bn
        w7 = hc[(hc.index < th) & (hc.index > th - pd.Timedelta(days=7))].vol_usd
        if th in hc.index and len(w7) >= 48 and w7.median() > 0:
            out["volume HL 1 h ×"] = hc.vol_usd[th] / w7.median()
    return out
