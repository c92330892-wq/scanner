"""Récupération des données de marché (publiques, sans clé)."""
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

QUOTE = "USDT"
TIMEOUT = 12
UA = {"User-Agent": "Mozilla/5.0 (scanner-app)"}
SESSION = requests.Session()
SESSION.headers.update(UA)

# Binance : le miroir public répond depuis les serveurs américains (api.binance.com renvoie 451)
BINANCE_HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"]
TF_BINANCE = {"5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}
TF_OKX = {"5m": "5m", "15m": "15m", "1h": "1H", "4h": "4H", "1d": "1Dutc"}
TF_MIN = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}

STABLES = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "EURI", "USD1", "XUSD", "PAXG", "XAUT", "AEUR", "USDE",
           "BFUSD", "RLUSD", "USDS", "PYUSD", "GBP", "TRY", "BRL", "USDT", "UST", "USTC", "FRAX", "USDD", "EURC", "GUSD",
           "LUSD", "USDB", "USDG", "USD0", "USDF", "USDTB", "U", "WBTC", "WBETH", "BETH", "STETH",
           # monnaies stables hors dollar, or / argent tokenisés, fonds tokenisés (bons du Trésor, crédit) : pas des cryptos à trader
           "EURCV", "JPYC", "JPYSC", "BRZ", "BRLA", "BRLV", "CHFAU", "USX", "DOLA", "CASH", "YLDS", "KAU", "KAG", "XAUM", "PGOLD",
           "USYC", "BUIDL", "OUSG", "USTB", "USTBL", "EUTBL", "JAAA", "VBILL", "MTBILL", "THBILL", "ACRED", "FIGR_HELOC",
           "SAFO", "EURSAFO", "GBPSAFO", "MF-ONE", "BRSRV", "MGLOBAL", "MGLO", "FIDD", "SOFID", "MAG7.SSI",
           "ZCHF", "EURE", "TGBP", "XDOL", "REUSDE", "FXSAVE", "ARMUSDCS", "BCSPX", "ETHVP"}
# Actions tokenisées (CRWVB, TSLAX, NVDAON…) : on compare au ticker boursier, avec ou sans suffixe B / X / ON
STOCKS = {"AAPL", "TSLA", "NVDA", "MSFT", "AMZN", "GOOGL", "GOOG", "META", "NFLX", "AMD", "INTC", "COIN", "MSTR", "HOOD",
          "CRWV", "CRCL", "PLTR", "SPY", "QQQ", "IWM", "GLD", "SLV", "DIA", "VOO", "AVGO", "ORCL", "UBER", "ABNB", "BABA",
          "PYPL", "SHOP", "SNOW", "CRM", "ADBE", "DIS", "NKE", "KO", "PEP", "MCD", "WMT", "JPM", "GS", "BRK", "LLY", "UNH",
          "XOM", "CVX", "TSM", "ASML", "ARM", "SMCI", "QCOM", "IBM", "GME", "AMC", "RDDT", "RBLX", "CRWD", "NET",
          "PANW", "ACN", "JNJ", "MRK", "PFE", "ABBV", "TMO", "COST", "BAC", "WFC", "CSCO", "TXN", "LIN", "APP", "SOFI",
          "RIVN", "LCID", "NIO", "CAT", "LMT", "RTX", "NOC", "OKLO", "IONQ", "RGTI", "QBTS", "HIMS", "CVNA", "ASTS",
          "RKLB", "SPOT", "DELL", "HPQ", "ANET", "MRVL", "KLAC", "LRCX", "AMAT", "SNPS", "CDNS", "BMNR", "SBET", "GLXY",
          "CIFR", "IREN", "MARA", "RIOT", "CLSK", "HUT", "BITF", "WULF", "CORZ", "BTDR", "SBUX", "TGT", "ZM",
          "SNDK", "SKHY", "SOXL", "SOXS", "SPCX", "NBIS", "KORU", "EWY", "BNC", "MUB", "ANTB", "SNXX", "TQQQ", "SQQQ", "MU"}


def is_stock(sym):
    return sym in STOCKS or any(len(t) >= 3 and sym in (t + "B", t + "X", t + "ON") for t in STOCKS)


def excluded(sym):
    lev = re.fullmatch(r"(BTC|ETH|BNB|XRP|ADA|DOT|LINK|TRX|LTC|XLM|EOS|SXP|FIL|YFI|AAVE|UNI|SUSHI|1INCH|BCH|XTZ)(UP|DOWN|BULL|BEAR)", sym)
    return (not sym or sym in STABLES or is_stock(sym) or bool(lev)      # tokens à levier (BTCUP…) mais pas JUP
            or sym.startswith("USD") or sym.endswith("USD")
            or bool(re.fullmatch(r"PC\d{5,}|SN\d{1,3}", sym)))   # PC0000031… : produits tokenisés ; SN9… : sous-réseaux Bittensor, pas en bourse                        # PC0000031… : produits tokenisés, pas des cryptos


def get_json(url, params=None, timeout=TIMEOUT):
    """GET qui ne lève jamais : renvoie (json ou None, message d'état)."""
    for attempt in range(3):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code in (418, 429) and attempt < 2:      # trop de requêtes : on patiente puis on réessaie
                time.sleep(min(float(r.headers.get("Retry-After", 2) or 2), 10) if hasattr(r, "headers") else 2)
                continue
            if r.status_code != 200:
                return None, f"HTTP {r.status_code}"
            return r.json(), "ok"
        except Exception as e:  # réseau, JSON invalide…
            if attempt < 2 and type(e).__name__ in ("ConnectionError", "ReadTimeout", "ChunkedEncodingError"):
                time.sleep(1); continue
            return None, type(e).__name__
    return None, "trop de requêtes"


# ---------- univers ----------
def universe(n=150):
    """Top n paires USDT spot Binance par volume 24h (repli : OKX)."""
    for h in BINANCE_HOSTS:
        j, st = get_json(h + "/api/v3/ticker/24hr", timeout=20)
        if isinstance(j, list) and j:
            # seulement les paires réellement en cotation (une paire retirée, ex. FTM devenu S, peut encore apparaître)
            info, _ = get_json(h + "/api/v3/exchangeInfo", dict(symbolStatus="TRADING"), timeout=20)
            live = {x["symbol"] for x in info.get("symbols", [])} if isinstance(info, dict) else None
            rows = [(t["symbol"][:-4], float(t["quoteVolume"]), float(t["lastPrice"]), float(t["priceChangePercent"]))
                    for t in j if t["symbol"].endswith(QUOTE) and int(t.get("count", 1)) > 0
                    and (live is None or t["symbol"] in live)]
            df = pd.DataFrame(rows, columns=["crypto", "volume 24h $", "prix", "var 24h %"])
            df = df[~df.crypto.map(excluded)].sort_values("volume 24h $", ascending=False).head(n)
            df["source"] = "binance"
            return df.reset_index(drop=True)
    j, st = get_json("https://www.okx.com/api/v5/market/tickers", dict(instType="SPOT"), timeout=20)
    if j and j.get("data"):
        rows = []
        for t in j["data"]:
            base, _, q = t["instId"].partition("-")
            if q != QUOTE: continue
            last, op = float(t["last"] or 0), float(t["sodUtc0"] or 0)
            rows.append((base, float(t["volCcy24h"] or 0), last, (last / op - 1) * 100 if op else np.nan))
        df = pd.DataFrame(rows, columns=["crypto", "volume 24h $", "prix", "var 24h %"])
        df = df[~df.crypto.map(excluded)].sort_values("volume 24h $", ascending=False).head(n)
        df["source"] = "okx"
        return df.reset_index(drop=True)
    raise RuntimeError("Ni Binance ni OKX ne répondent : vérifie la connexion du serveur.")


# ---------- capitalisation (CoinGecko, repli CoinPaprika : ni Binance ni OKX ne la donnent) ----------
NOT_COIN = re.compile(r"wrapped|staked|bridged|restak|liquid stak|\bpeg|tokenized|xstock|treasury|t-bills?\b|money market|"
                      r"\bfund\b|government|securities|\bcredit\b|digital liquidity|\bheloc\b|\b(gold|silver)\b", re.I)


# meme coins connus (secours si CoinGecko ne répond pas ; complété par la catégorie « meme-token » de CoinGecko)
MEMES = set("""DOGE SHIB PEPE FLOKI BONK WIF BOME MEME PEOPLE TURBO NEIRO NEIROCTO 1000SATS BANANAS31 MOG POPCAT PNUT ACT
GOAT MEW BRETT TRUMP MELANIA PENGU FARTCOIN SPX DOGS CAT HIPPO MUBARAK BROCCOLI BROCCOLI714 TUT CHEEMS BABYDOGE 1000CAT
1000PEPE 1000BONK 1000FLOKI 1000SHIB 1000RATS RATS LADYS WEN MYRO SLERF BOOK SUNDOG MOODENG CHILLGUY GIGA PONKE MICHI
AIDOGE DEGEN TOSHI KEKIUS MAGA BAN LUCE FWOG PIPPIN SNEK CORGIAI KOMA DOGINME USELESS MEMEFI BOOP TROLL WHY
MARSCOIN""".split())
_MEME_CACHE = {}


def meme_coins():
    """Ensemble des meme coins (catégorie CoinGecko « meme-token » + liste de secours), gardé 12 h. Renvoie (set, source)."""
    import time
    if _MEME_CACHE.get("t", 0) > time.time() - 12 * 3600: return _MEME_CACHE["s"], _MEME_CACHE["src"]
    got = set()
    for page in (1, 2, 3):
        j, _st = get_json("https://api.coingecko.com/api/v3/coins/markets",
                          dict(vs_currency="usd", category="meme-token", order="market_cap_desc", per_page=250, page=page), timeout=20)
        if not isinstance(j, list) or not j: break
        got |= {str(x.get("symbol", "")).upper() for x in j}
    src = "CoinGecko + liste" if got else "liste de secours (CoinGecko ne répond pas)"
    s = (got | MEMES) - {""}
    _MEME_CACHE.update(t=time.time(), s=s, src=src)
    return s, src


def market_caps(n=200):
    """Top n cryptos par capitalisation : rang, crypto, nom, prix, market cap $, var 1 h % et 24 h % (sans stablecoins
    ni tokens « emballés » / stakés, qui doublonnent BTC, ETH…). Renvoie (DataFrame, source)."""
    rows, src = [], None

    def _ok(rs):                                   # cryptos gardées (sans stablecoins, emballés, produits non crypto)
        d = pd.DataFrame(rs, columns=["rang", "crypto", "nom", "prix", "market cap $", "1 h", "24 h"])
        mc = pd.to_numeric(d["market cap $"], errors="coerce")
        return d[(mc > 0) & ~d.crypto.map(excluded) & ~d.nom.fillna("").str.contains(NOT_COIN)].crypto.nunique()
    # 250 par page, autant de pages qu'il faut pour garder n cryptos après les exclusions (6 pages au plus). CoinGecko limite
    # les requêtes : une page refusée est redemandée après 15 puis 30 s (sinon la liste serait coupée sans le dire)
    for page in range(1, 7):
        for att in range(3):
            j, st = get_json("https://api.coingecko.com/api/v3/coins/markets",
                             dict(vs_currency="usd", order="market_cap_desc", per_page=250, page=page,
                                  price_change_percentage="1h,24h"), timeout=20)
            if isinstance(j, list) or page == 1: break      # page 1 refusée : repli CoinPaprika tout de suite
            if att < 2: time.sleep(15 * (att + 1))
        if not isinstance(j, list) or not j: break
        src = "CoinGecko"
        for x in j:
            rows.append((x.get("market_cap_rank"), str(x.get("symbol", "")).upper(), x.get("name", ""), x.get("current_price"),
                         x.get("market_cap"), x.get("price_change_percentage_1h_in_currency"),
                         x.get("price_change_percentage_24h_in_currency", x.get("price_change_percentage_24h"))))
        if _ok(rows) >= n: break
        time.sleep(1.5)
    if not rows:
        j, st = get_json("https://api.coinpaprika.com/v1/tickers", dict(quotes="USD"), timeout=25)
        if isinstance(j, list) and j:
            src = "CoinPaprika"
            for x in sorted(j, key=lambda x: x.get("rank") or 10 ** 9)[:600]:
                q = (x.get("quotes") or {}).get("USD") or {}
                rows.append((x.get("rank"), str(x.get("symbol", "")).upper(), x.get("name", ""), q.get("price"),
                             q.get("market_cap"), q.get("percent_change_1h"), q.get("percent_change_24h")))
    if not rows:
        raise RuntimeError("CoinGecko et CoinPaprika ne répondent pas : réessaie dans une minute.")
    df = pd.DataFrame(rows, columns=["rang", "crypto", "nom", "prix", "market cap $", "1 h", "24 h"])
    for c in ("rang", "prix", "market cap $", "1 h", "24 h"): df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["market cap $"] > 0) & ~df.crypto.map(excluded) & ~df.nom.fillna("").str.contains(NOT_COIN)]
    df = df.sort_values("market cap $", ascending=False).drop_duplicates("crypto").head(n).reset_index(drop=True)
    return df, src


# ---------- bougies ----------
ALIAS = {"ZCASH": "ZEC", "POLYGON": "POL", "MATIC": "POL", "BITCOIN": "BTC", "ETHEREUM": "ETH", "SOLANA": "SOL"}


def parse_list(txt):
    """« near, UNI bch » -> ['NEAR', 'UNI', 'BCH'] (noms courants convertis : ZCASH -> ZEC…)."""
    out = []
    for w in re.split(r"[\s,;/]+", txt.upper()):
        w = w.replace("USDT", "").strip()
        if w: out.append(ALIAS.get(w, w))
    return list(dict.fromkeys(out))


def universe_for(top_n=100, only=None):
    """Top n cryptos, ou seulement celles de `only` (même si elles ne sont pas dans le top). Renvoie (U, source)."""
    if not only:
        U = universe(top_n); return U, U.source.iat[0]
    U = universe(300); src = U.source.iat[0]
    have = U[U.crypto.isin(only)]
    miss = [c for c in only if c not in set(have.crypto)]
    extra = pd.DataFrame({"crypto": miss, "source": src}) if miss else None
    return (pd.concat([have, extra], ignore_index=True) if extra is not None else have), src


def _frame(rows, cols):
    df = pd.DataFrame(rows, columns=cols)
    df.index = pd.to_datetime(pd.to_numeric(df.pop("t")), unit="ms", utc=True)
    return df.astype(float).sort_index()


def candles_binance(sym, tf, n=1000):
    for h in BINANCE_HOSTS:
        j, st = get_json(h + "/api/v3/klines", dict(symbol=sym + QUOTE, interval=TF_BINANCE[tf], limit=min(n, 1000)))
        if isinstance(j, list) and j:
            rows = j
            while len(rows) < n:                     # plus de 1000 bougies : on remonte le temps par paquets
                k, st = get_json(h + "/api/v3/klines", dict(symbol=sym + QUOTE, interval=TF_BINANCE[tf],
                                                         limit=min(n - len(rows), 1000), endTime=rows[0][0] - 1))
                if not isinstance(k, list) or not k: break
                rows = k + rows
            # x[10] = achats au marché (taker buy) en USDT : sert à mesurer qui pousse le prix
            rows = [[x[0], x[1], x[2], x[3], x[4], x[5], x[7], x[10] if len(x) > 10 else "nan"] for x in rows]
            return _frame(rows, ["t", "open", "high", "low", "close", "volume", "vol_usd", "buy_usd"])
    return None


def candles_okx(sym, tf, n=1000):
    inst, bar = f"{sym}-{QUOTE}", TF_OKX[tf]
    j, st = get_json("https://www.okx.com/api/v5/market/candles", dict(instId=inst, bar=bar, limit=300))
    if not j or not j.get("data"): return None
    rows = j["data"]
    while len(rows) < n:
        j, st = get_json("https://www.okx.com/api/v5/market/history-candles", dict(instId=inst, bar=bar, after=rows[-1][0], limit=100))
        if not j or not j.get("data"): break
        rows += j["data"]; time.sleep(0.12)
    rows = [[x[0], x[1], x[2], x[3], x[4], x[5], x[7], "nan"] for x in rows]          # OKX ne donne pas les achats au marché
    return _frame(rows, ["t", "open", "high", "low", "close", "volume", "vol_usd", "buy_usd"]).tail(n)


GATE_SPOT = "https://api.gateio.ws/api/v4/spot/candlesticks"


def candles_gate(sym, tf, n=1000):
    """Gate.io spot : cryptos absentes de Binance et d'OKX (ex. BTW, RAIN, PIEVERSE). Pas d'achats au marché."""
    step = TF_MIN[tf] * 60
    to = int(time.time()) // step * step + step          # fin = après la bougie en cours
    rows = []
    while len(rows) < n:
        k = min(1000, n - len(rows))                     # Gate : 1000 bougies max par requête, fenêtre from / to
        j, st = get_json(GATE_SPOT, {"currency_pair": f"{sym}_{QUOTE}", "interval": tf, "from": to - k * step, "to": to - 1})
        if not isinstance(j, list) or not j: break
        rows = j + rows; to -= k * step
        if len(j) < k: break                             # plus d'historique
    if not rows: return None
    # Gate : [t (s), volume en USDT, close, high, low, open, volume en crypto, …]
    rows = [[int(x[0]) * 1000, x[5], x[3], x[4], x[2], x[6] if len(x) > 6 else "nan", x[1], "nan"] for x in rows]
    df = _frame(rows, ["t", "open", "high", "low", "close", "volume", "vol_usd", "buy_usd"])
    return df[~df.index.duplicated()].tail(n)


def candles(sym, tf, n=1000, source="binance", fetchers=None):
    """Renvoie (bougies clôturées, dernier prix) ou (None, None). fetchers : ordre des sources imposé (sinon Binance, OKX, Gate)."""
    order = fetchers or ((candles_binance, candles_okx) if source != "okx" else (candles_okx, candles_binance)) + (candles_gate,)
    for f in order:
        df = f(sym, tf, n)
        if df is not None and len(df) > 30:
            df = df[~df.index.duplicated()]
            if df.index[-1] < pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=3 * TF_MIN[tf] + 10):
                continue                   # données figées : paire suspendue ou retirée de la cotation
            price = df.close.iat[-1]
            if df.index[-1] + pd.Timedelta(minutes=TF_MIN[tf]) > pd.Timestamp.now(tz="UTC"):
                df = df.iloc[:-1]          # bougie en cours retirée des calculs
            return df, price
    return None, None


def many_candles(syms, tf, n=1000, source="binance", workers=10, progress=None):
    out, done = {}, 0
    with ThreadPoolExecutor(workers) as pool:
        futs = {s: pool.submit(candles, s, tf, n, source) for s in syms}
        for s, f in futs.items():
            try:
                df, p = f.result()
                if df is not None: out[s] = (df, p)
            except Exception:
                pass
            done += 1
            if progress: progress(done, len(syms))
    return out
