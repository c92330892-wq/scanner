"""🧭 Narratifs : où va l'argent ? Catégories CoinGecko triées par évolution 24 h, puis, pour un narratif, les cryptos
qui attirent l'argent et celles qui ne sont pas encore parties."""
import re
import time

import pandas as pd

from data import get_json, excluded, NOT_COIN

CG = "https://api.coingecko.com/api/v3"
MIN_CAP = 300e6          # narratif trop petit en dessous : quelques tokens, chiffres bruités
LIQ_VOL, LIQ_CAP = 1e6, 10e6   # crypto « tradable » : au moins 1 M$ échangés en 24 h et 10 M$ de capitalisation
# pas des narratifs : paniers d'investisseurs, stablecoins, tokens emballés / stakés, catégories techniques
NOT_NARR = re.compile(r"portfolio|holdings|stablecoin|wrapped|bridged|tokenized|liquid stak|restak|\bpeg|"
                      r"proof of (work|stake)|binance launch|alleged|fan token|launchpad", re.I)
ECO = re.compile(r"ecosystem", re.I)


def categories():
    """Narratifs (catégories CoinGecko) d'au moins 300 M$ : id, narratif, 24 h %, market cap $, volume $, en tête.
    « 24 h % » = évolution de la capitalisation totale du narratif (les plus grosses cryptos pèsent le plus)."""
    j, st = get_json(CG + "/coins/categories", dict(order="market_cap_change_24h_desc"), timeout=20)
    if not isinstance(j, list) or not j:
        raise RuntimeError(f"CoinGecko ne répond pas ({st}) : réessaie dans une minute.")
    rows = []
    for x in j:
        name = str(x.get("name") or "")
        rows.append((x.get("id"), name, x.get("market_cap_change_24h"), x.get("market_cap"), x.get("volume_24h"),
                     ", ".join(str(c).replace("-", " ") for c in (x.get("top_3_coins_id") or [])[:3]), bool(ECO.search(name))))
    df = pd.DataFrame(rows, columns=["id", "narratif", "24 h", "market cap $", "volume $", "en tête", "écosystème"])
    for c in ("24 h", "market cap $", "volume $"): df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df.id.notna() & (df["market cap $"] >= MIN_CAP) & df["24 h"].notna() & ~df.narratif.str.contains(NOT_NARR)]
    return df.sort_values("24 h", ascending=False).reset_index(drop=True), pd.Timestamp.now(tz="UTC")


def members(cat_id, n=100):
    """Cryptos d'un narratif (les n plus grosses) : crypto, nom, prix, market cap $, volume $, 1 h, 24 h, 7 j, rotation %."""
    j, st = None, ""
    for _ in range(2):
        j, st = get_json(CG + "/coins/markets", dict(vs_currency="usd", category=cat_id, order="market_cap_desc", per_page=n,
                                                      page=1, price_change_percentage="1h,24h,7d"), timeout=20)
        if isinstance(j, list): break
        time.sleep(2)
    if not isinstance(j, list):
        raise RuntimeError(f"CoinGecko ne répond pas ({st}) : réessaie dans une minute.")
    rows = [(str(x.get("symbol", "")).upper(), x.get("name", ""), x.get("current_price"), x.get("market_cap"), x.get("total_volume"),
             x.get("price_change_percentage_1h_in_currency"),
             x.get("price_change_percentage_24h_in_currency", x.get("price_change_percentage_24h")),
             x.get("price_change_percentage_7d_in_currency")) for x in j]
    df = pd.DataFrame(rows, columns=["crypto", "nom", "prix", "market cap $", "volume $", "1 h", "24 h", "7 j"])
    for c in df.columns[2:]: df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["market cap $"] > 0) & ~df.crypto.map(excluded) & ~df.nom.fillna("").str.contains(NOT_COIN)]
    df = df.drop_duplicates("crypto").reset_index(drop=True)
    df["rotation %"] = df["volume $"] / df["market cap $"] * 100      # part de la capitalisation échangée en 24 h
    return df


def split(df):
    """Lit un narratif. Renvoie dict : liquides, médiane 24 h / 1 h, part en hausse, top 5 « attirent l'argent »,
    top 5 « pas encore partis » et un message."""
    L = df[(df["volume $"] >= LIQ_VOL) & (df["market cap $"] >= LIQ_CAP) & df["24 h"].notna()].copy()
    out = dict(n=len(L), med=float("nan"), med1=float("nan"), up=float("nan"), leaders=L.head(0), late=L.head(0), msg="")
    if len(L) < 3:
        out["msg"] = "Moins de 3 cryptos assez échangées dans ce narratif : pas de lecture possible."
        return out
    med, med1 = L["24 h"].median(), L["1 h"].median()
    out.update(med=med, med1=med1, up=(L["24 h"] > 0).mean() * 100)
    # 🚀 attirent l'argent : les plus fortes hausses 24 h, au-dessus de la crypto typique du narratif
    out["leaders"] = L[L["24 h"] > max(med, 0)].sort_values("24 h", ascending=False).head(5)
    if med < 1:
        out["msg"] = (f"La crypto typique du narratif fait {med:+.1f} % en 24 h : le narratif ne monte pas vraiment, "
                      "il n'y a rien à « rattraper ».")
        return out
    # ⏳ pas encore partis : nettement en retard sur le narratif (moins de la moitié de sa hausse), sans être en chute
    # (> −5 %), ni déjà partis plus tôt dans la semaine (7 j < +30 %). Les plus grosses d'abord : plus suivies, plus liquides.
    late = L[(L["24 h"] <= med / 2) & (L["24 h"] > -5) & ~(L["7 j"] > 30)].copy()
    late["démarre"] = late["1 h"] > (med1 if med1 == med1 else 0) + 0.5     # bouge plus que les autres sur la dernière heure
    out["late"] = late.sort_values(["démarre", "market cap $"], ascending=False).head(5)
    out["msg"] = ("Les « pas encore partis » peuvent rattraper SI l'argent continue d'entrer dans le narratif. Ce n'est pas "
                  "garanti : un retard a parfois une raison (mauvaise nouvelle, déblocage de tokens, peu d'intérêt). "
                  "Regarde le graphique et l'actualité avant.")
    return out


def text(name, chg, S, t0):
    f = lambda R: " · ".join(f"{r.crypto} {r['24 h']:+.1f} %" for _, r in R.iterrows()) or "aucune"
    return "\n".join([
        f"Narratif {name} · capitalisation {chg:+.1f} % en 24 h · {t0.tz_convert('Europe/Paris'):%d/%m %H:%M} (CoinGecko)",
        f"{S['n']} cryptos assez échangées · crypto typique {S['med']:+.1f} % · {S['up']:.0f} % en hausse",
        "🚀 Attirent l'argent : " + f(S["leaders"]),
        "⏳ Pas encore parties : " + f(S["late"]),
        S["msg"]])
