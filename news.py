"""Actualités (Google News, sans clé) : ton, unlocks, listings."""
import html
import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import numpy as np
import pandas as pd

from data import SESSION, get_json

POS = {"surge": 2, "soar": 2, "rally": 2, "jump": 1, "gain": 1, "rise": 1, "bull": 1, "breakout": 2, "partnership": 2,
       "launch": 1, "upgrade": 1, "integrat": 1, "listing": 2, "lists": 2, "adopt": 1, "record": 1, "approv": 1,
       "buyback": 2, "etf": 1, "hausse": 1, "envol": 2, "bondit": 2, "grimpe": 1, "partenariat": 2, "rachat": 1}
NEG = {"hack": -3, "exploit": -3, "drop": -1, "fall": -1, "plunge": -2, "crash": -2, "slump": -2, "bear": -1,
       "lawsuit": -2, "delist": -3, "outage": -2, "sell-off": -2, "selloff": -2, "dump": -2, "decline": -1, "tumble": -2,
       "baisse": -1, "chute": -2, "plonge": -2, "piratage": -3, "panne": -2, "sec sues": -2}


# déblocage de tokens : « unlock(s) », ou « unlocking / unlocked » suivi d'un montant ou de tokens
# (« Unlocking Multichain » = ouvrir au multichaîne, pas un déblocage)
UNLOCK = r"\bunlocks?\b|\bunlock(?:ing|ed)\b.{0,25}(?:token|\$|\d)|déblocage"


def tone(t):
    t = t.lower()
    return max(-3, min(3, sum(w for k, w in {**POS, **NEG}.items() if k in t) - 2 * bool(re.search(UNLOCK, t))))


# tickers qui sont aussi des mots courants : nom du projet imposé (la recherche par ticker ramène autre chose)
NAMES = {"AERO": "Aerodrome", "S": "Sonic", "ME": "Magic Eden", "MOVE": "Movement", "ONE": "Harmony", "GAS": "NeoGas",
         "SUN": "Sun Token", "JOE": "Trader Joe", "DOG": "Dog Go to the Moon", "BOME": "Book of Meme", "IO": "io.net",
         "HOME": "Defi App", "INIT": "Initia", "SENT": "Sentient", "TREE": "Treehouse", "NIL": "Nillion", "FF": "Falcon Finance",
         "ZK": "ZKsync", "TIA": "Celestia", "HYPE": "Hyperliquid", "APE": "ApeCoin", "NEAR": "NEAR Protocol", "OP": "Optimism",
         "ARB": "Arbitrum", "SAGA": "Saga", "EDEN": "OpenEden", "AT": "APRO", "PORTAL": "Portal", "WIN": "WINkLink", "CAKE": "PancakeSwap"}
CONTEXT = "(crypto OR token OR blockchain OR coin OR DeFi)"


def coin_name(sym):
    """Nom complet via CoinGecko (pour éviter les homonymes : 'S', 'M', 'ME'…)."""
    if sym.upper() in NAMES: return NAMES[sym.upper()]
    j, _ = get_json("https://api.coingecko.com/api/v3/search", dict(query=sym), timeout=10)
    if not j: return None
    c = [x for x in j.get("coins", []) if x.get("symbol", "").upper() == sym.upper()]
    c.sort(key=lambda x: x.get("market_cap_rank") or 10 ** 9)
    return c[0]["name"] if c else None


LISTING = r"\blist(?:s|ing|ed)\b|\b(?:will|to) list\b|cotation|coinbase adds"


def news(sym, name=None, days=7):
    """DataFrame date/titre/source/lien/ton + résumé (score, unlock, listing)."""
    name = NAMES.get(sym.upper(), name)
    # toujours avec un mot du monde crypto : « Aero », « Sonic », « Portal »… ramènent sinon de l'aviation ou du jeu vidéo
    q = (f'"{name}" {CONTEXT}' if name and len(name) > 2 else f'"{sym}" {CONTEXT}')
    items = []
    for hl, gl, ceid in (("fr", "FR", "FR:fr"), ("en-US", "US", "US:en")):
        url = f"https://news.google.com/rss/search?q={quote(q + f' when:{days}d')}&hl={hl}&gl={gl}&ceid={ceid}"
        try:
            r = SESSION.get(url, timeout=10)
            if r.status_code != 200: continue
            root = ET.fromstring(r.content)
        except Exception:
            continue
        for it in root.iter("item"):
            title = html.unescape(it.findtext("title") or "")
            try:
                dt = pd.Timestamp(parsedate_to_datetime(it.findtext("pubDate"))).tz_convert("UTC")
            except Exception:
                dt = pd.NaT
            src = it.findtext("source") or "Google News"
            items.append({"date": dt, "titre": title, "source": src, "lien": it.findtext("link") or ""})
    df = pd.DataFrame(items, columns=["date", "titre", "source", "lien"])
    now = pd.Timestamp.now(tz="UTC")
    summary = {"score": 0.0, "unlock": False, "listing": False, "hack": False, "n": 0}
    if not len(df): return df, summary
    df = df[df.date.isna() | (df.date >= now - pd.Timedelta(days=days))]
    # garde les titres qui parlent vraiment de la crypto (nom, ou ticker en majuscules) et écarte cours / convertisseurs / pronostics
    from precurseurs import NOISE, _relevant
    df = _relevant(df, sym.upper(), name if name and len(name) > 2 else None)
    df = df[~df.titre.str.lower().str.contains(NOISE)]
    if not len(df): return df.reset_index(drop=True), summary
    df["clé"] = df.titre.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str[:60]
    df = df.drop_duplicates("clé").drop(columns="clé").sort_values("date", ascending=False).reset_index(drop=True)
    df["ton"] = df.titre.map(tone)
    age = ((now - df.date).dt.total_seconds() / 3600).fillna(96)
    w = np.exp(-age / 48) * (age <= 72)
    low = df.titre.str.lower()
    summary = {"score": float((w * df.ton).sum() / w.sum() / 3) if w.sum() > 0 else 0.0,
               "n": len(df)}
    # titre de l'article le plus récent pour chaque alerte, pour juger soi-même s'il concerne bien la crypto
    for key, m in (("unlock", low.str.contains(UNLOCK)),
                   ("listing", low.str.contains(LISTING) & ~low.str.contains("delist")),
                   ("hack", low.str.contains(r"\bhack|exploit|piratage") & (age <= 72))):
        summary[key] = df.titre[m].iloc[0] if m.any() else False
    # listing : ne compte comme bonne nouvelle que s'il est récent (≤ 48 h) et que le titre ne raconte pas déjà la hausse
    # (« +110 % en une semaine grâce au listing » = déjà dans le prix)
    if summary["listing"]:
        m = low.str.contains(LISTING) & ~low.str.contains("delist")
        fresh = m & (age <= 48) & ~low.str.contains(r"\d+(?:[.,]\d+)? ?%")
        summary["listing"] = df.titre[fresh].iloc[0] if fresh.any() else False
        summary["listing_old"] = df.titre[m].iloc[0] if not fresh.any() else False
    return df, summary
