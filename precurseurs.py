"""Qu'est-ce qui annonçait la hausse ? Pour quelques cryptos, on repère la plus forte hausse des dernières 24 h
(du plus bas au plus haut, en M5), puis on regarde quels indicateurs se sont allumés avant ou au début du mouvement,
et ce qui a prévenu de la rechute après le sommet. Tout est calculé avec ce qui était connu à chaque bougie."""
import re

import numpy as np
import pandas as pd

import flows
import setups
from monsetup import detect_cross, detect_double

DEFAULT = "AERO INJ ETH BTC XRP AVAX"
TZ = "Europe/Paris"
LOOK_H = 24          # on cherche la hausse dans les 24 dernières heures
BEFORE_H = 3         # indicateurs regardés à partir de 3 h avant le plus bas


def _move(df, hours=LOOK_H, bar_min=5):
    """Plus forte hausse plus bas → plus haut dans la fenêtre : (i_bas, j_haut, hausse %)."""
    n = len(df); s = max(0, n - hours * 60 // bar_min)
    lo, hi = df.low.to_numpy()[s:], df.high.to_numpy()[s:]
    best, bi, bj, m, mi = 0.0, 0, 0, lo[0], 0
    for j in range(1, len(hi)):
        g = hi[j] / m - 1                       # le plus bas doit précéder la bougie du sommet
        if g > best: best, bi, bj = g, mi, j
        if lo[j] < m: m, mi = lo[j], j
    return s + bi, s + bj, best * 100


def _first(mask, a, b):
    """Première bougie de [a, b] où mask est vrai (et ne l'était pas juste avant), ou None."""
    for k in range(max(a, 1), b + 1):
        if mask[k] and not mask[k - 1]: return k
    return None


def _net_roll(df, bars):
    if "buy_usd" not in df or df.buy_usd.isna().all(): return None
    v = df.vol_usd.rolling(bars).sum(); b = df.buy_usd.rolling(bars).sum()
    return ((2 * b - v) / v * 100).to_numpy()


def firings(df, btc, a, b, bar_min=5):
    """Tous les allumages des signaux haussiers entre les bougies a et b : [(nom, bougie)]."""
    n = len(df); a = max(1, a)
    cl, e20, e50, e200, r = (df[c].to_numpy() for c in ("close", "EMA20", "EMA50", "EMA200", "RSI"))
    vol = df.volume.to_numpy(); h1 = 60 // bar_min
    med = pd.Series(vol).rolling(50).median().shift(1).to_numpy()
    out = []
    for d in setups.divergences(df, hours=(n - a) * bar_min / 60 + 1, bar_min=bar_min):
        k = df.index.get_loc(d["entrée"])
        if a <= k <= b: out.append(("divergence RSI haussière", k))
    masks = [("EMA20 passe au-dessus de l'EMA50", e20 > e50), ("clôture au-dessus de l'EMA200", cl > e200),
             ("RSI au-dessus de 60", r > 60), ("volume ≥ 3 × la normale", vol >= 3 * med)]
    net = _net_roll(df, h1)
    if net is not None: masks.append(("spot acheteur (1 h, achats − ventes ≥ +10 %)", net >= 10))
    if btc is not None:
        bc = btc.close.reindex(df.index).ffill().to_numpy()
        rel = (cl / np.roll(cl, h1) - bc / np.roll(bc, h1)) * 100
        rel[:h1] = np.nan
        masks.append(("plus fort que BTC (≥ +1 point en 1 h)", rel >= 1))
    for name, m in masks:
        out += [(name, k) for k in range(a, b + 1) if m[k] and not m[k - 1]]
    for name, S in (("croisement (ton setup)", detect_cross(df)), ("double signal (ton setup)", detect_double(df))):
        out += [(name, x["conf"]) for x in S if a <= x["conf"] <= b]
    return sorted(out, key=lambda x: x[1])


def rules_check(df, btc, a, b, bar_min=5):
    """Tes 2 règles retenues entre les bougies a et b (M5 uniquement) : déclenchées ? sinon, à chaque passage du RSI sous 35,
    quelle condition manquait. Heures = heure d'OUVERTURE de la bougie, comme sur TradingView."""
    import combos
    if bar_min != 5 or btc is None: return []
    p = combos.params(combos.RULES_TF, combos.RULES_STOP); a = max(a, 0)
    C, have = combos.features(df, btc, p)
    tv = lambda k: df.index[k].tz_convert(TZ).strftime("%d/%m %H:%M")
    out = []
    for n_, r in enumerate(combos.RULES, 1):
        m = np.flatnonzero(combos._rule_mask(C, r)[a:b + 1])
        if len(m): out.append(f"🎯 règle {n_} ({' + '.join(r)}) déclenchée : bougie {tv(a + m[0])}" + (f" (+ {len(m) - 1} autres)" if len(m) > 1 else ""))
    if out: return out
    cl, vol = df.close.to_numpy(), df.volume.to_numpy(); D1, H4 = p["D1"], p["H4"]
    bc = btc.close.reindex(df.index).ffill().to_numpy()
    vmed = pd.Series(vol).shift(1).rolling(50).median().to_numpy()
    rs = df.RSI.to_numpy()
    low = np.flatnonzero((rs[a:b + 1] < 35) & ~np.r_[False, rs[a:b] < 35]) + a      # 1re bougie de chaque passage sous 35
    if not len(low): return ["Tes 2 règles : jamais déclenchées, le RSI M5 n'est jamais passé sous 35 sur cette période."]
    out.append("Tes 2 règles : jamais déclenchées. À chaque passage du RSI M5 sous 35, ce qui manquait :")
    for k in low[:6]:
        f24 = ((cl[k] / cl[k - D1] - 1) - (bc[k] / bc[k - D1] - 1)) * 100 if k >= D1 else np.nan
        b4 = (bc[k] / bc[k - H4] - 1) * 100 if k >= H4 else np.nan
        vx = vol[k] / vmed[k] if vmed[k] else np.nan
        miss = []
        if not f24 >= 5: miss.append(f"force vs BTC 24 h {f24:+.1f} pts (il faut ≥ +5)")
        if not vx >= 3 and not b4 < -1: miss.append(f"volume ×{vx:.1f} (il faut ×3) ET BTC 4 h {b4:+.1f} % (il faut < −1 %)")
        out.append(f"   bougie {tv(k)} · RSI {rs[k]:.0f} · " + (" · ".join(miss) if miss else "tout y était (données manquantes ?)"))
    return out


def events(df, btc, i, j, bar_min=5):
    """Premier allumage de chaque signal entre 3 h avant le plus bas et le sommet."""
    seen, out = set(), []
    for name, k in firings(df, btc, i - BEFORE_H * 60 // bar_min, j, bar_min):
        if name not in seen: seen.add(name); out.append((name, k))
    return out


AHEAD_H = 6          # une alerte est « bonne » si une vraie hausse suit dans les 6 h


def target_pct(df, bar_min=5):
    """Hausse qui compte pour cette crypto : 3 × son mouvement habituel en 1 h (au moins 1 %)."""
    h1 = 60 // bar_min
    m = (df.close / df.close.shift(h1) - 1).abs().median() * 100
    return max(1.0, 3 * m) if np.isfinite(m) else 2.0


def reliability(df, btc, bar_min=5):
    """Sur tout l'historique chargé : pour chaque signal, combien de fois il s'est allumé et combien de fois une vraie
    hausse a suivi (+X % dans les 6 h avant de perdre X/2 %). « hasard » = même chose en entrant à n'importe quelle bougie."""
    X = target_pct(df, bar_min); H = AHEAD_H * 60 // bar_min
    hi, lo, cl = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    n = len(df); a = 250; b = n - 1 - H
    if b <= a: return X, {}, (0, 0)
    def good(k):
        up, dn = cl[k] * (1 + X / 100), cl[k] * (1 - X / 200)
        for t in range(k + 1, k + H + 1):
            if lo[t] <= dn: return False
            if hi[t] >= up: return True
        return False
    out = {}
    for name, k in firings(df, btc, a, b, bar_min):
        x = out.setdefault(name, [0, 0]); x[0] += 1; x[1] += good(k)
    base = [good(k) for k in range(a, b + 1)]
    return X, out, (len(base), sum(base))


def warnings(df, j, bar_min=5):
    """Signaux de rechute entre 1 h avant le sommet et maintenant."""
    n = len(df); a = max(1, j - 60 // bar_min)
    cl, e20, e50, r = (df[c].to_numpy() for c in ("close", "EMA20", "EMA50", "RSI"))
    out = []
    k = next((x for x in range(a, j + 1) if r[x] >= 75), None)
    if k is not None: out.append(("RSI ≥ 75 (étiré)", k))
    for name, m in (("clôture sous l'EMA20", cl < e20), ("EMA20 passe sous l'EMA50", e20 < e50)):
        k = _first(m, j, n - 1)
        if k is not None: out.append((name, k))
    net = _net_roll(df, 60 // bar_min)
    if net is not None:
        k = _first(net <= -10, a, n - 1)
        if k is not None: out.append(("spot vendeur (1 h, achats − ventes ≤ −10 %)", k))
    return sorted(out, key=lambda x: x[1])


# ---------------- cause probable de la hausse (11/12) ----------------
NEWS_BEFORE_H = 24      # une actualité publiée dans les 24 h avant le départ (ou 1 h après) peut l'expliquer
KR_SHARE = 30           # Upbit ≥ 30 % du volume spot au départ : la Corée compte


def _asof(s, t):
    if s is None or not len(s): return np.nan
    x = s[s.index <= t]
    return float(x.iat[-1]) if len(x) else np.nan


START_FRAC = 0.10      # départ = 1re clôture qui a fait 10 % du chemin du plus bas au sommet (pas le plus bas lui-même)


def start_bar(df, i, j):
    """Bougie du départ réel : le prix peut traîner des heures au plus bas avant de partir."""
    lo, hi = df.low.iat[i], df.high.iat[j]
    c = df.close.to_numpy()[i:j + 1]
    w = np.flatnonzero(c >= lo + START_FRAC * (hi - lo))
    return i + (w[0] if len(w) else 0)


def _relevant(nw, sym, name):
    """Garde les titres qui parlent vraiment de la crypto : son nom, ou son ticker en majuscules (3 lettres et plus)."""
    if not len(nw): return nw
    pats = [re.escape(name.lower())] if name else []
    # un nom coupé par « ... » en fin de titre (« quant... » = quantum ?) ne prouve rien
    m = nw.titre.str.lower().str.contains("|".join(rf"\b{p}\b(?!\s*(?:\.\.\.|…))" for p in pats)) if pats else pd.Series(False, index=nw.index)
    if len(sym) >= 3: m |= nw.titre.str.contains(rf"\b{re.escape(sym)}\b")
    return nw[m]


# pages de cours ou de pronostic (« Price Today », « Price Prediction »…) : ce ne sont pas des nouvelles
NOISE = r"\bprice (?:today|prediction|predictions|analysis|forecast|chart|update)\b|\blive \w+ price\b|\bprice in (?:usd|eur)\b|\bhow to buy\b|\bshould you buy\b|\bconvert(?:er)?\b|'s insights\b|\bprice (?:risks?|eyes|targets?|outlook|could|may|holds|slips|dips)\b"
NOISE += (r"|\bgainers?\b|\blosers?\b|\bposts? a [+-]?\d|\bprix d[ue'’]|\baujourd|\bprévision|\b(?:monte|grimpe|bondit|chute) de [+-]?\d"
          r"|\b(?:rises?|rising|jumps?|surges?|soars?|climbs?|gains?) (?:by )?[+-]?\d+(?:[.,]\d+)? ?%(?!.*\blist)")   # simples comptes rendus du cours


def cause(sym, t_low, t_high, g, btc_pct, D=None, nw=None):
    """Qui a lancé la hausse, et pourquoi : achats spot ou futures au DÉPART (t_low = bougie du départ réel, voir start_bar :
    son heure et l'heure d'avant),
    levier ajouté, squeeze de shorts, Corée, actualité avant le départ. Données horaires Binance / OKX / Gate / Upbit."""
    import positions
    if D is None: D = positions.fetch(sym)[0]
    if nw is None:
        try:
            import news
            name = news.coin_name(sym)
            nw = _relevant(news.news(sym, name, days=3)[0], sym, name)
        except Exception:
            nw = pd.DataFrame(columns=["date", "titre", "source"])
    h0 = t_low.floor("1h") - pd.Timedelta(hours=1); h1 = h0 + pd.Timedelta(hours=1); hT = t_high.floor("1h")
    M = {"départ": h0}
    N = positions.nets(D)
    for lab, n in N.items():
        M[lab + " départ"] = n[(n.index >= h0) & (n.index <= h1)].sum(min_count=1)
        M[lab + " hausse"] = n[(n.index >= h0) & (n.index <= hT)].sum(min_count=1)
    oi = D.get("bn_oi") if D.get("bn_oi") is not None else D.get("okx_oi")
    a, b = _asof(oi, h0), _asof(oi, hT + pd.Timedelta(hours=1))
    M["OI %"] = (b / a - 1) * 100 if a and np.isfinite(a) and np.isfinite(b) else np.nan
    gt = D.get("gate")
    if gt is not None and {"long_liq_usd", "short_liq_usd"} <= set(gt.columns):
        y = gt[(gt.index >= h0) & (gt.index <= hT + pd.Timedelta(hours=1))]
        M["liq shorts $"], M["liq longs $"] = y.short_liq_usd.sum(), y.long_liq_usd.sum()
    ls = D.get("okx_ls") if D.get("okx_ls") is not None else D.get("bn_ls_acc")
    M["L/S avant"], M["L/S sommet"] = _asof(ls, h0), _asof(ls, hT + pd.Timedelta(hours=1))
    if D.get("up") is not None and D.get("up_usdt") is not None:
        up = D["up"].vol_krw / D["up_usdt"].close.reindex(D["up"].index, method="ffill")
        ref = [x for x in (D.get("bn_spot"), D.get("okx_spot")) if x is not None]
        sp = sum(x.vol_usd.reindex(up.index).fillna(0) for x in ref) + up
        w = (up.index >= h0) & (up.index <= h1)
        # sans spot Binance ni OKX, on ne connaît pas le reste du volume : la part Upbit serait faussement 100 %
        M["part Upbit %"] = up[w].sum() / sp[w].sum() * 100 if ref and sp[w].sum() > 0 else np.nan
    # actualité : avant le départ (peut l'expliquer) / après (commente souvent la hausse)
    nw = nw if nw is not None else pd.DataFrame(columns=["date", "titre", "source"])
    if len(nw): nw = nw[~nw.titre.str.lower().str.contains(NOISE)]
    dt = pd.to_datetime(nw["date"], utc=True) if len(nw) else pd.Series([], dtype="datetime64[ns, UTC]")
    before = nw[(dt >= t_low - pd.Timedelta(hours=NEWS_BEFORE_H)) & (dt <= t_low + pd.Timedelta(hours=1))] if len(nw) else nw
    after = nw[dt > t_low + pd.Timedelta(hours=1)] if len(nw) else nw
    M["news avant"], M["news après"] = before, after

    k = lambda v: f"{v / 1e3:+,.0f} k$".replace(",", " ")
    t = lambda x: x.tz_convert(TZ).strftime("%d/%m %H:%M")
    L, why = [], []
    if btc_pct is not None and np.isfinite(btc_pct) and btc_pct >= g / 2 and (g < 5 or btc_pct >= 2):
        why.append("suit le marché (BTC)")
        L.append(f"📊 BTC a fait {btc_pct:+.1f} % pendant ce temps : " + ("la hausse suit surtout le marché." if g < 5 else
                 f"au moins la moitié de la hausse ({g:+.1f} %) vient du marché ; le reste ({g - btc_pct:+.1f} pts) est propre à la crypto."))
    if len(before):
        r = before.sort_values("date").iloc[-1]
        lst = any(re.search(r"\blist(?:s|ing|ed)\b|\b(?:will|to) list\b|cotation", x.lower()) for x in before.titre)
        why.append("actualité (listing)" if lst else "actualité")
        L.append(f"📰 Actualité AVANT le départ ({len(before)}) : la plus proche « {r.titre} » ({t(pd.Timestamp(r.date))}, {r.source})"
                 + (" · ⚠️ parle d'un listing" if lst else ""))
    else:
        L.append("📰 Aucune actualité publique trouvée avant le départ"
                 + (f" ; {len(after)} article(s) APRÈS, qui commentent sûrement la hausse" if len(after) else "")
                 + " → acheteurs informés avant tout le monde, ou achat organisé (pump), possible.")       # retiré plus bas si une autre cause existe
    ns, nf = M.get("net spot $ départ", np.nan), M.get("net futures $ départ", np.nan)
    if np.isfinite(ns) or np.isfinite(nf):
        ns0, nf0 = (0 if not np.isfinite(ns) else ns), (0 if not np.isfinite(nf) else nf)
        if max(abs(ns0), abs(nf0)) < 20_000:
            m = ("achats et ventes au marché équilibrés sur Binance + OKX (net < 20 k$) : pas de conclusion. "
                 "Le volume peut être gros mais à double sens, ou la poussée venir d'ailleurs (Coinbase, Bybit, Kraken ne sont pas suivis)")
        elif ns0 > 0 and ns0 >= nf0:
            why.append("achats spot au départ"); m = "le départ vient du SPOT : de vrais acheteurs" + (" (pendant que les futures vendaient)" if nf0 < 0 else "")
        elif nf0 > 0:
            why.append("futures au départ"); m = "le départ vient des FUTURES : des traders à levier"
        elif not (np.isfinite(ns) and np.isfinite(nf)):
            m = "pas de conclusion : une partie des achats au marché est inconnue"
        else:
            m = "les vendeurs au marché dominaient au départ : ce sont des ordres d'achat posés (limites) qui ont absorbé, pas des acheteurs pressés"
        u = lambda v: k(v) if np.isfinite(v) else "inconnu (hors Binance / OKX)"
        L.append(f"🚀 Départ réel {t(t_low)} (le prix décolle du plus bas) · achats nets de {t(h0)} à {t(h1 + pd.Timedelta(hours=1))} : "
                 f"spot {u(ns)} · futures {u(nf)} → {m}")
    pu = M.get("part Upbit %", np.nan)
    if np.isfinite(pu) and pu >= KR_SHARE:
        why.append("Corée (Upbit)"); L.append(f"🇰🇷 Upbit = {pu:.0f} % du volume spot au départ : la Corée a lancé ou porté le mouvement.")
    doi = M["OI %"]
    if np.isfinite(doi):
        if doi > 500: why.append("levier"); L.append(f"📈 Open interest ×{doi / 100 + 1:.0f} pendant la hausse : il partait de presque rien (futures récents ou vides), le levier est arrivé avec la hausse.")
        elif doi > 50: why.append("levier"); L.append(f"📈 Open interest {doi:+.0f} % pendant la hausse : beaucoup de levier ajouté (nouveaux longs).")
        elif doi < -10: why.append("rachat de shorts"); L.append(f"🔁 Open interest {doi:+.0f} % : des shorts se ferment (rachat forcé).")
        elif doi >= 10: L.append(f"⚪ Open interest {doi:+.0f} % : un peu de levier ajouté, pas assez pour expliquer la hausse.")
        else: L.append(f"⚪ Open interest {doi:+.0f} % : peu de levier en plus.")
    ss, sl = M.get("liq shorts $", 0), M.get("liq longs $", 0)
    lb, la = M["L/S avant"], M["L/S sommet"]
    sq = ss > 2 * sl and ss >= 10_000
    if sq or (np.isfinite(lb) and np.isfinite(la) and la < 0.7 * lb):
        why.append("squeeze de shorts")
        L.append("🧨 Squeeze : " + " · ".join(x for x in (
            f"shorts liquidés {ss / 1e3:.0f} k$ (longs {sl / 1e3:.0f} k$)" if ss + sl > 0 else "",
            f"comptes long/short {lb:.2f} → {la:.2f}" + (" (de plus en plus de vendeurs à découvert, forcés de racheter)" if la < lb else "")
            if np.isfinite(lb) and np.isfinite(la) else "") if x))
    PUMP = " → acheteurs informés avant tout le monde, ou achat organisé (pump), possible."
    if why: L = [x[:-len(PUMP)] + "." if x.endswith(PUMP) else x for x in L]
    L.insert(0, "CAUSE PROBABLE : " + (" + ".join(dict.fromkeys(why)) if why else "pas assez de données pour conclure"))
    return {"texte": L, "M": M}


def run(syms, tf="5m", with_flows=True, progress=None):
    import data
    say = progress or (lambda *a: None)
    bar_min = data.TF_MIN[tf]
    need = list(dict.fromkeys(list(syms) + ["BTC"]))
    say(0.05, "Bougies…")
    D = data.many_candles(need, tf, max(1000, (LOOK_H + BEFORE_H + 30) * 60 // bar_min))   # ~3,5 jours en M5 pour compter les fausses alertes
    FL = {}
    if with_flows:
        FL = flows.fetch_all([s for s in syms if s in D], pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3),
                             progress=lambda i, k: say(0.3 + 0.6 * i / k, f"Flux futures / Corée {i}/{k}"))
    btc = setups.enrich(D["BTC"][0]) if "BTC" in D else None
    out = []
    for s in syms:
        if s not in D: out.append({"crypto": s, "erreur": "pas de données"}); continue
        df, price = D[s]; df = setups.enrich(df)
        i, j, g = _move(df, bar_min=bar_min)
        lo, hi = df.low.iat[i], df.high.iat[j]
        ev = []
        for name, k in events(df, None if s == "BTC" else btc, i, j, bar_min):
            p = df.close.iat[k]
            ev.append({"signal": name, "heure": df.index[k], "minutes vs bas": (k - i) * bar_min, "prix": p,
                       "hausse restante %": (hi - p) / (hi - lo) * 100 if hi > lo else np.nan})
        wn = [{"signal": name, "heure": df.index[k], "minutes vs sommet": (k - j) * bar_min, "prix": df.close.iat[k],
               "baisse depuis sommet %": (df.close.iat[k] / hi - 1) * 100} for name, k in warnings(df, j, bar_min)]
        close_h = pd.Series(df.close.to_numpy(), index=df.index + pd.Timedelta(minutes=bar_min))
        F = dict(FL.get(s) or {}, _usdt=FL.get("_usdt")) if with_flows else None
        snap = {}
        if with_flows:
            for lab, k in (("3 h avant le bas", max(0, i - 180 // bar_min)), ("au plus bas", i),
                           ("1 h après le bas", min(len(df) - 1, i + 60 // bar_min)), ("au sommet", j)):
                snap[lab] = flows.at_signal(F, df, k, bar_min, close_h)
        bb = None
        if btc is not None and s != "BTC":
            b = btc.close
            bi = b.index.searchsorted(df.index[i]); bj = b.index.searchsorted(df.index[j])
            if 0 < bi < len(b) and bj < len(b): bb = (b.iat[bj] / b.iat[bi] - 1) * 100
        X, rel_, base = reliability(df, None if s == "BTC" else btc, bar_min)
        cz = None
        if with_flows and s != "BTC":
            try:
                cz = cause(s, df.index[start_bar(df, i, j)], df.index[j], g, bb)
            except Exception as e:                       # une source qui ne répond pas ne doit pas tout bloquer
                cz = {"texte": [f"CAUSE PROBABLE : données indisponibles ({type(e).__name__})"], "M": {}}
        try:
            rk = rules_check(df, None if s == "BTC" else btc, i - BEFORE_H * 60 // bar_min, j, bar_min)
        except Exception:
            rk = []
        out.append({"règles": rk, "cause": cz, "fiab": rel_, "base": base, "X %": X, "crypto": s, "prix": price, "bas": lo, "t bas": df.index[i], "haut": hi, "t haut": df.index[j], "hausse %": g,
                    "depuis le sommet %": (price / hi - 1) * 100, "BTC pendant %": bb, "signaux": pd.DataFrame(ev),
                    "alertes": pd.DataFrame(wn), "flux": pd.DataFrame(snap).T if snap else None, "tf": tf})
    say(1.0, "Terminé")
    return out


def summary(R):
    """Pour chaque signal : chez combien de cryptos il est apparu tôt (≥ 75 % de la hausse restante)."""
    rows = {}
    ok = [r for r in R if "erreur" not in r]
    for r in ok:
        for _, e in r["signaux"].iterrows():
            x = rows.setdefault(e.signal, {"signal": e.signal, "présent": 0, "tôt": 0, "restant": []})
            # restant borné à 0–100 % : un signal pris au-dessus du sommet n'a rien laissé, un signal sous le bas a tout laissé
            x["présent"] += 1; x["restant"].append(float(np.clip(e["hausse restante %"], 0, 100)))
            if e["hausse restante %"] >= 75: x["tôt"] += 1
    if not rows: return pd.DataFrame()
    t = pd.DataFrame(rows.values())
    t["hausse restante médiane %"] = t.pop("restant").map(np.nanmedian)
    t["sur"] = len(ok)
    return t.sort_values(["tôt", "hausse restante médiane %"], ascending=False).reset_index(drop=True)


def reliability_table(R):
    """Toutes cryptos ensemble : allumages, suivis d'une vraie hausse, et taux au hasard."""
    ok = [r for r in R if "erreur" not in r and r.get("fiab") is not None]
    if not ok: return pd.DataFrame()
    agg = {}
    for r in ok:
        for name, (k, g) in r["fiab"].items():
            x = agg.setdefault(name, [0, 0]); x[0] += k; x[1] += g
    nb = sum(r["base"][0] for r in ok); gb = sum(r["base"][1] for r in ok)
    hz = gb / nb * 100 if nb else np.nan
    t = pd.DataFrame([{"signal": k, "allumé": v[0], "hausses": v[1], "réussite %": v[1] / v[0] * 100 if v[0] else np.nan}
                      for k, v in agg.items()])
    if not len(t): return t
    t["hasard %"] = hz
    # écart retenu s'il dépasse 10 points ET 2 marges d'erreur (sinon ça peut être le hasard du petit échantillon)
    p = hz / 100 if np.isfinite(hz) else 0.5
    marge = np.maximum(10, 2 * np.sqrt(p * (1 - p) / t["allumé"].clip(lower=1)) * 100)
    t["fiable ?"] = np.where(t["allumé"] < 15, "⚪ trop peu de cas",
                    np.where(t["réussite %"] >= hz + marge, "🟢 mieux que le hasard",
                    np.where(t["réussite %"] <= hz - marge, "🔴 moins bien que le hasard", "🟡 comme le hasard")))
    return t.sort_values("réussite %", ascending=False).reset_index(drop=True)


FL_SHOW = ("spot net 1 h %", "OI 4 h %", "L/S comptes", "acheteurs futures 4 h %", "liq shorts 4 h %", "funding %", "prime KR %")


def text(R):
    L = []
    t = lambda x: x.tz_convert(TZ).strftime("%d/%m %H:%M")
    for r in R:
        if "erreur" in r: L.append(f"\n{r['crypto']} : {r['erreur']}"); continue
        L.append(f"\n{r['crypto']} · hausse {r['hausse %']:+.1f} % du {t(r['t bas'])} ({r['bas']:.6g}) au {t(r['t haut'])} ({r['haut']:.6g})"
                 + (f" · BTC pendant ce temps {r['BTC pendant %']:+.1f} %" if r["BTC pendant %"] is not None else "")
                 + (" · maintenant au sommet" if abs(r['depuis le sommet %']) < 0.05 else
                    f" · maintenant {r['depuis le sommet %']:+.1f} % sous le sommet" if r['depuis le sommet %'] < 0
                    else f" · maintenant {r['depuis le sommet %']:+.1f} % AU-DESSUS du sommet (la hausse continue)")
                 + (" · ⚠️ pas de vraie hausse sur la période (< 3 %) : la crypto a surtout baissé ou stagné" if r['hausse %'] < 3 else ""))
        if r.get("cause"):
            L += ["  " + x for x in r["cause"]["texte"]]
        if len(r["signaux"]):
            L.append("  Signaux avant / pendant la hausse (minutes par rapport au plus bas · % de la hausse qu'il restait) :")
            for _, e in r["signaux"].iterrows():
                hr_ = e['hausse restante %']
                L.append(f"   {t(e.heure)} ({e['minutes vs bas']:+.0f} min) {e.signal} · prix {e.prix:.6g} · "
                         + ("prix encore sous le bas : hausse pas commencée" if hr_ > 100 else
                            "prix déjà au-dessus du sommet de cette hausse (signal suivi d'une baisse)" if hr_ < 0 else f"reste {hr_:.0f} %"))
        else:
            L.append("  Aucun signal avant le sommet.")
        L += ["  " + x for x in r.get("règles", [])]
        if len(r["alertes"]):
            L.append("  Après le sommet (minutes par rapport au sommet · baisse depuis le sommet) :")
            for _, e in r["alertes"].iterrows():
                L.append(f"   {t(e.heure)} ({e['minutes vs sommet']:+.0f} min) {e.signal} · {e['baisse depuis sommet %']:+.1f} %")
        F = r["flux"]
        if F is not None and len(F):
            rows_ = [f"   {c} : " + " | ".join("–" if pd.isna(v) else f"{v:+.3g}" for v in F[c]) for c in FL_SHOW if c in F and F[c].notna().any()]
            L.append("  Flux (3 h avant le bas | au bas | 1 h après | au sommet) :" if rows_ else
                     "  Flux : aucune donnée futures ni Corée trouvée pour cette crypto.")
            L += rows_
    T = reliability_table(R)
    if len(T):
        bm = {"5m": 5, "15m": 15, "1h": 60}.get(next((r["tf"] for r in R if "tf" in r), "5m"), 5)
        days = max((r["base"][0] for r in R if "base" in r), default=0) * bm / 1440
        L.append(f"\nFAUSSES ALERTES (≈ {days:.1f} j par crypto) : après chaque allumage, une vraie hausse a-t-elle suivi ? "
                 "(+X % dans les 6 h avant de perdre X/2 % ; X adapté à chaque crypto : "
                 + ", ".join(f"{r['crypto']} {r['X %']:.1f} %" for r in R if "X %" in r) + ")")
        for _, x in T.iterrows():
            L.append(f"  {x['fiable ?']} {x.signal} : {x['hausses']}/{x['allumé']} = {x['réussite %']:.0f} % (hasard {x['hasard %']:.0f} %)")
    S = summary(R)
    if len(S):
        L.append("\nBILAN : signal apparu tôt (avec ≥ 75 % de la hausse encore à faire) chez combien de cryptos")
        for _, x in S.iterrows():
            L.append(f"  {x.signal} : tôt {x['tôt']}/{x.sur} · présent {x['présent']}/{x.sur} · hausse restante médiane {x['hausse restante médiane %']:.0f} %")
    return "\n".join(L).strip()
