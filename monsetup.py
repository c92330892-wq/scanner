"""Ton setup : EMA rangées 200>100>50>20 · le prix stagne sur un support (ligne rouge) · le RSI fait des creux
montants (ligne verte) · le RSI casse sa droite baissière (ligne orange) → entrée au 2e creux.
Entrée tardive : l'EMA20 repasse au-dessus des EMA 50, 100 et 200 après ce setup, sans que le support ait cassé."""
import numpy as np
import pandas as pd

import setups

P = dict(PIV_L=5, PIV_R=3, RSI_PIV=3, MIN_GAP=6, MAX_GAP=64,
         SAME_LEVEL_ATR=1.0,     # ligne rouge : le 2e creux du prix peut être un peu plus haut que le 1er (1 ATR, au moins 0,3 %)…
         SAME_LEVEL_PCT=0.3,
         LOWER_ATR=2.5,          # …ou plus bas : le prix peut continuer un peu à baisser (2,5 ATR, au moins 1,5 %),
         LOWER_PCT=1.5,          #    c'est la divergence du RSI qui compte
         BREAK_AFTER=6,          # la droite orange peut casser jusqu'à 6 bougies après la confirmation du 2e creux
         RSI_GAP=3,              # « la verte » : 2e creux du RSI au moins 3 points plus haut
         RSI_LOW_MAX=40,         # 1er creux du RSI en zone basse
         STOP_ATR=0.3,           # stop = sous la ligne rouge, 0,3 ATR en dessous
         LATE_LOOK=48,           # entrée tardive possible jusqu'à 48 bougies après le setup
         MAX_CHASE_R=1.0,        # au-delà d'1R de hausse depuis le signal, c'est trop tard
         COOLDOWN=24)


def detect(df):
    """df enrichi (EMA, RSI, ATR), bougies clôturées. Renvoie la liste des setups (indices + prix)."""
    lo, hi, cl, r, A = (df[c].to_numpy() for c in ("low", "high", "close", "RSI", "ATR"))
    E = {p: df[f"EMA{p}"].to_numpy() for p in (20, 50, 100, 200)}
    n = len(df)
    pl = setups._pivots(df.low, P["PIV_L"], P["PIV_R"], "low")
    rph = setups._pivots(df.RSI, P["RSI_PIV"], P["RSI_PIV"], "high")
    out, last = [], -10 ** 9
    for b in pl:
        conf = b + P["PIV_R"]
        if conf >= n or conf - last < P["COOLDOWN"] or b < 260 or np.isnan(r[b]): continue
        prev = pl[(pl <= b - P["MIN_GAP"]) & (pl >= b - P["MAX_GAP"])]
        if not len(prev): continue
        a = prev[np.argmin(lo[prev])]
        # 1. contexte : EMA rangées 200 > 100 > 50 > 20 au 1er creux
        if not (E[200][a] > E[100][a] > E[50][a] > E[20][a]): continue
        # 1 bis. au 2e creux : EMA toujours rangées et prix sous les quatre EMA (sous l'EMA20, la plus basse)
        if not (E[200][b] > E[100][b] > E[50][b] > E[20][b] and cl[b] < E[20][b]): continue
        # 2. ligne rouge : le prix stagne (2e creux au même niveau que le 1er)
        if not level_ok(lo[a], lo[b], A[b]): continue
        # 3. ligne verte : creux du RSI montants, le 1er en zone basse
        if not (r[a] <= P["RSI_LOW_MAX"] and r[b] >= r[a] + P["RSI_GAP"]): continue
        # 4. ligne orange : droite baissière du RSI (deux sommets descendants, jamais dépassée entre les deux
        #    ni jusqu'au 2e creux), cassée au 2e creux ou juste après
        ob = orange_break(r, rph, a, b, conf, n)
        if ob is None: continue
        brk, h1, slope = ob
        conf = max(conf, brk)                  # entrée au 2e creux, ou à la cassure de l'orange si elle arrive juste après
        # entrée au 2e creux, ou à la cassure de l'orange si elle arrive juste après
        # entrée au 2e creux
        support = min(lo[a], lo[b])
        stop = support - P["STOP_ATR"] * A[conf]
        entry = cl[conf]
        if entry <= stop: continue
        broken = np.flatnonzero(lo[conf + 1:] < stop)
        inv = conf + 1 + broken[0] if len(broken) else None
        # entrée tardive : 1re bougie où l'EMA20 passe au-dessus des trois autres, avant toute cassure du support
        late = None
        top = np.maximum(np.maximum(E[50], E[100]), E[200])
        for k in range(conf + 1, min(n, conf + 1 + P["LATE_LOOK"])):
            if inv is not None and k >= inv: break
            if E[20][k] > top[k] and E[20][k - 1] <= top[k - 1]:
                late = k; break
        out.append(dict(a=a, b=b, conf=conf, entry=entry, stop=stop, support=support, inv=inv, late=late,
                        late_entry=cl[late] if late is not None else None,
                        rsi=f"{r[a]:.0f} → {r[b]:.0f}", h1=h1, slope=slope, brk=brk))
        last = conf
    return out


def level_ok(la, lb, atr):
    """2e creux du prix : au même niveau que le 1er, un peu au-dessus, ou un peu plus bas (divergence classique)."""
    up = max(P["SAME_LEVEL_ATR"] * atr, P["SAME_LEVEL_PCT"] / 100 * la)
    down = max(P["LOWER_ATR"] * atr, P["LOWER_PCT"] / 100 * la)
    return la - down <= lb <= la + up


def orange_break(r, rph, a, b, conf, n):
    """Droite orange : depuis un sommet du RSI (entre a-48 et le 2e creux), la droite baissière la plus basse qui reste
    au-dessus du RSI jusqu'au 2e creux (elle s'appuie donc sur un 2e point). Renvoie (1re bougie qui la casse, sommet de départ, pente), sinon None."""
    hs = rph[(rph >= max(0, a - 48)) & (rph < b - 3)]
    end = min(n, conf + P["BREAK_AFTER"] + 1)
    best = None
    for h1 in hs:
        t = np.arange(h1 + 3, b + 1)
        slope = ((r[t] - r[h1]) / (t - h1)).max()            # droite tangente : touche le RSI au moins une fois
        if not slope < 0: continue
        ts = np.arange(b + 1, end)
        k = ts[r[ts] > r[h1] + slope * (ts - h1) + 1]
        if len(k) and (best is None or k[0] < best[0]): best = (int(k[0]), int(h1), float(slope))
    return best


def live(df, price, fresh=6):
    """Signal à prendre maintenant : setup confirmé il y a ≤ `fresh` bougies, ou entrée tardive il y a ≤ `fresh` bougies."""
    n = len(df)
    for s in reversed(detect(df)):
        if s["inv"] is not None or price <= s["stop"]: continue
        risk = s["entry"] - s["stop"]
        if n - 1 - s["conf"] <= fresh and price <= s["entry"] + P["MAX_CHASE_R"] * risk:
            return dict(s, type="2e creux", entrée=s["entry"], age=n - 1 - s["conf"])
        if s["late"] is not None and n - 1 - s["late"] <= fresh and price <= s["late_entry"] + P["MAX_CHASE_R"] * (s["late_entry"] - s["stop"]):
            return dict(s, type="tardive", entrée=s["late_entry"], age=n - 1 - s["late"])
    return None


def watch(df, price, recent=4):
    """🟡 À surveiller : le prix revient en ce moment sur le 1er creux (ligne rouge) avec un RSI plus haut,
    mais le 2e creux n'est pas encore confirmé (ou l'oblique du RSI pas encore cassée)."""
    lo, r, A = df.low.to_numpy(), df.RSI.to_numpy(), df.ATR.to_numpy()
    E = {p: df[f"EMA{p}"].to_numpy() for p in (20, 50, 100, 200)}
    n = len(df)
    if n < 300: return None
    pl = setups._pivots(df.low, P["PIV_L"], P["PIV_R"], "low")
    prev = pl[(pl <= n - 1 - P["MIN_GAP"]) & (pl >= n - 1 - P["MAX_GAP"])]
    if not len(prev): return None
    a = prev[np.argmin(lo[prev])]
    if not (E[200][a] > E[100][a] > E[50][a] > E[20][a]) or r[a] > P["RSI_LOW_MAX"]: return None
    if not (E[200][-1] > E[100][-1] > E[50][-1] > E[20][-1] and df.close.iat[-1] < E[20][-1]): return None   # prix sous les 4 EMA
    k = n - recent + int(np.argmin(lo[-recent:]))              # creux en cours
    down = max(P["LOWER_ATR"] * A[-1], P["LOWER_PCT"] / 100 * lo[a])
    if not level_ok(lo[a], lo[k], A[-1]) or lo[a:k].min() < lo[a] - down: return None
    if r[k] < r[a] + P["RSI_GAP"] or price < lo[a] - down: return None
    support = min(lo[a], lo[k])
    return dict(support=support, stop=support - P["STOP_ATR"] * A[-1], rsi=f"{r[a]:.0f} → {r[k]:.0f}")


UP_TF = {5: "15min", 15: "1h", 60: "4h", 240: "1D"}     # unité au-dessus, pour les FVG (M5 → M15, M15 → H1…)
FVG_MIN_ATR = 0.3                                          # trou d'au moins 0,3 ATR : les micro-trous sont du bruit


def _resample(df, rule):
    d = df[["open", "high", "low", "close"]].resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return d


def open_bear_fvgs(df):
    """FVG baissiers encore ouverts : trou entre le bas de la bougie i-2 et le haut de la bougie i (le prix a chuté
    sans revenir). Renvoie [(bas, haut)] ; un trou partiellement comblé est réduit à la partie encore vide."""
    if len(df) < 20: return []
    h, l, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    atr = pd.Series(np.r_[np.nan, tr]).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    after = np.r_[np.maximum.accumulate(h[::-1])[::-1][1:], -np.inf]     # plus haut atteint APRÈS chaque bougie
    out = []
    for i in range(2, len(df)):
        top, bot = l[i - 2], h[i]
        if top - bot <= FVG_MIN_ATR * (atr[i] if np.isfinite(atr[i]) else 0): continue
        bot = max(bot, after[i])                   # partie déjà comblée
        if bot < top: out.append((bot, top))
    return out


def fvg_targets(df, entry, bar_min):
    """Bas des FVG baissiers ouverts au-dessus de l'entrée, dans l'unité du scan et celle au-dessus, du plus proche
    au plus loin (trous qui se chevauchent fusionnés)."""
    zones = open_bear_fvgs(df)
    rule = UP_TF.get(bar_min)
    if rule: zones += open_bear_fvgs(_resample(df, rule))
    zones = sorted(z for z in zones if z[0] > entry)
    merged = []
    for b, t in zones:
        if merged and b <= merged[-1][1]: merged[-1] = (merged[-1][0], max(merged[-1][1], t))
        else: merged.append((b, t))
    return [b for b, _ in merged]


FEE = 0.002          # frais aller-retour : 0,1 % à l'achat + 0,1 % à la vente
MIN_GAIN_PCT = 1.0   # 1re sortie à au moins +1 % : en dessous, les frais mangent le gain (cas fréquent en M5)


def resistances(df, entry, bar_min):
    """Toutes les résistances au-dessus de l'entrée, du plus proche au plus loin : FVG baissiers ouverts et anciens
    sommets, dans l'unité du scan et celle au-dessus."""
    days = {5: 1, 15: 3, 60: 7, 240: 21}.get(bar_min, 3)
    lv = [(v, "FVG") for v in fvg_targets(df, entry, bar_min)]
    lv += [(v, "sommet") for v in setups.swing_levels(df, entry, 5, days, bar_min, "high", 0)]
    rule = UP_TF.get(bar_min)
    if rule:
        up = _resample(df, rule)
        lv += [(v, "sommet") for v in setups.swing_levels(up, entry, 3, days * 3, bar_min * 3, "high", 0)]
    return sorted(lv)


def target(df, entry, stop, bar_min, how="1re"):
    """1re sortie : la 1re résistance (FVG ou ancien sommet, how="1re"), ou seulement un FVG (how="fvg"), ou seulement
    un sommet (how="sommet"), à au moins 1R ET à au moins +1 % ; sinon 2R (et au moins +1 %)."""
    R = entry - stop
    need = max(entry + R, entry * (1 + MIN_GAIN_PCT / 100))
    for v, kind in resistances(df, entry, bar_min):
        if v >= need and (how == "1re" or (how == "fvg") == (kind == "FVG")):
            return v, kind
    return max(entry + 2 * R, need), "2R"


def r_result(hi, lo, cl, j, entry, stop, tg, H):
    """Sortie tout à l'objectif (ou au stop, ou à la fin du suivi), en R, frais compris."""
    R = entry - stop; end = min(len(cl) - 1, j + H)
    if end <= j or R <= 0: return None
    h, l = hi[j + 1:end + 1], lo[j + 1:end + 1]
    s = np.flatnonzero(l <= stop); t = np.flatnonzero(h >= tg)
    s = s[0] if len(s) else 10 ** 9; t = t[0] if len(t) else 10 ** 9
    px = tg if t < s else stop if s < 10 ** 9 else cl[end]
    return (px - entry - FEE * entry) / R, t < s


def exit_diag(hi, lo, cl, j, entry, stop, r1, H):
    """Diagnostic de sortie : la 1re résistance est-elle atteinte (en 48 h, avant le stop) ? De combien le prix
    descend-il d'abord, monte-t-il au mieux ? Résultat si on sort tout à cette résistance (frais compris)."""
    end = min(len(cl) - 1, j + H); R = entry - stop
    if end <= j or R <= 0 or r1 is None: return None
    h, l = hi[j + 1:end + 1], lo[j + 1:end + 1]
    t = np.flatnonzero(h >= r1); s = np.flatnonzero(l <= stop)
    t = t[0] if len(t) else 10 ** 9; s = s[0] if len(s) else 10 ** 9
    px = r1 if t < s else stop if s < 10 ** 9 else cl[end]
    return {"dist stop %": R / entry * 100, "dist R1 %": (r1 / entry - 1) * 100, "ratio": (r1 - entry) / R,
            "R1 en 48 h": t < 10 ** 9, "R1 avant stop": t < s,
            "baisse d'abord %": (l[:min(t, len(l) - 1) + 1].min() / entry - 1) * 100,
            "hausse max %": (h[:min(s, len(h) - 1) + 1].max() / entry - 1) * 100 if s > 0 else 0.0,
            "R net tout à R1": (px - entry - FEE * entry) / R}


def two_step(hi, lo, cl, e20, j, entry, stop, t1, H):
    """Sortie en deux temps : moitié à la 1re résistance, stop remonté à l'entrée (frais couverts), le reste vendu
    à la 1re clôture sous l'EMA20. En R, frais compris. Un stop et un objectif sur la même bougie : stop d'abord."""
    R = entry - stop; end = min(len(cl) - 1, j + H)
    if end <= j or R <= 0: return None
    half, p1, be = False, None, entry * (1 + FEE)
    for k in range(j + 1, end + 1):
        if not half:
            if lo[k] <= stop: return (stop - entry - FEE * entry) / R, False
            if hi[k] >= t1: half, p1 = True, t1
            continue
        if lo[k] <= be: p2 = be; break
        if cl[k] < e20[k]: p2 = cl[k]; break
    else:
        p2 = cl[end]
        if not half: return (cl[end] - entry - FEE * entry) / R, False
    return (0.5 * (p1 - entry) + 0.5 * (p2 - entry) - FEE * entry) / R, True


# ---------------- scan en direct ----------------
def scan(top_n=150, tf="5m", progress=None, setup="croisement", only=None, trend=None):
    import time
    from concurrent.futures import ThreadPoolExecutor
    import data, news, positions
    from lecture import news_pros_cons, positions_pros_cons
    t0 = time.time(); say = progress or (lambda *a: None)
    bar_min = data.TF_MIN[tf]
    say(0.02, "Liste des cryptos…")
    U, src0 = data.universe_for(top_n, only)
    D = data.many_candles(U.crypto.tolist(), tf, 1000, src0,
                          progress=lambda i, k: say(0.05 + 0.75 * i / k, f"Bougies : {i}/{k}"))
    say(0.82, "Recherche du setup…")
    hits, watch_list, errors, exits = [], [], [], []
    for sym, (df, price) in D.items():
        try:
            df = setups.enrich(df)
            s = {"croisement": live_cross, "nuage": live_cloud, "double": live_double}.get(setup, live)(df, price)
            if s:
                s["signal"] = s["entrée"]; s["entrée"] = max(price, s["entrée"])   # on achète au prix du moment
                tg, src = target(df, s["entrée"], s["stop"], bar_min, "1re")
                hits.append(dict(s, crypto=sym, prix=price, objectif=tg, objectif_type=src, df=df))
            else:
                w = watch_cross(df, price) if setup in ("croisement", "nuage", "double") else watch(df, price)
                if w: watch_list.append(dict(w, crypto=sym, prix=price, df=df))
            if setup in ("nuage", "double"):
                x = (exit_now if setup == "nuage" else exit_now_double)(df)
                if x: exits.append(dict(x, crypto=sym, prix=price))
        except Exception as ex:
            errors.append(f"{sym} : {type(ex).__name__}")
    say(0.88, f"Positions et actualité de {len(hits)} crypto(s)…")
    def flags(h):
        try: pc = positions_pros_cons(positions.analyse(h["crypto"])["R"])[1]
        except Exception: pc = []
        try: nc = news_pros_cons(news.news(h["crypto"], news.coin_name(h["crypto"]))[1])[1]
        except Exception: nc = []
        h["alertes"] = pc + nc
        try: h["tendance"] = trend_now(h["crypto"], src0)
        except Exception: h["tendance"] = {}
        return h
    with ThreadPoolExecutor(4) as pool:
        hits = list(pool.map(flags, hits))
    écartés = 0
    if trend:
        keep = [h for h in hits if h["tendance"].get(trend)]
        écartés, hits = len(hits) - len(keep), keep
    hits.sort(key=lambda h: (h["type"] == "tardive", h["age"]))
    say(1.0, "Terminé")
    watch_list.sort(key=lambda w: w.get("écart", w["prix"] / w["support"]))
    return {"hits": hits, "watch": watch_list, "n": len(D), "tf": tf, "setup": setup, "sorties": exits, "filtre": trend, "écartés": écartés, "erreurs": errors, "durée": time.time() - t0,
            "heure": pd.Timestamp.now(tz="Europe/Paris")}


# ---------------- setup 2 : EMA serrées, puis l'EMA20 croise vers le haut ----------------
X = dict(PRESET="normal",   # EMA « serrées » : écart EMA200−EMA20 ≤ 3 ATR et EMA plates (≤ 1 ATR de pente sur 20 bougies)
         LOOK=24,           # la compression doit avoir eu lieu dans les 24 bougies avant le croisement
         STOP_ATR=0.3,      # stop sous le plus bas de la compression, 0,3 ATR en dessous
         COOLDOWN=24)


def detect_cross(df, preset=None, over=(50, 100, 200)):
    """EMA rangées 200>100>50>20 et serrées, puis l'EMA20 passe au-dessus des EMA 50, 100 et 200."""
    from verify import compression_array
    m, E, A = compression_array(df, setups.EMA_PRESETS[preset or X["PRESET"]])
    top = np.max([E[p] for p in over], axis=0)          # l'EMA20 doit passer au-dessus de ces EMA
    lo, cl, r = df.low.to_numpy(), df.close.to_numpy(), df.RSI.to_numpy()
    up = np.flatnonzero((E[20][1:] > top[1:]) & (E[20][:-1] <= top[:-1])) + 1
    out, last = [], -10 ** 9
    for k in up:
        if k < 250 or k - last < X["COOLDOWN"]: continue
        w = np.flatnonzero(m[k - X["LOOK"]:k])
        if not len(w): continue
        c0 = k - X["LOOK"] + w[0]
        stop = lo[c0:k + 1].min() - X["STOP_ATR"] * A[k]
        if stop >= cl[k]: continue
        out.append(dict(c0=c0, conf=k, entry=cl[k], stop=stop, rsi=round(float(r[k])), late=None, late_entry=None, inv=None))
        last = k
    return out


def live_cross(df, price, fresh=6):
    n = len(df)
    for s in reversed(detect_cross(df)):
        age = n - 1 - s["conf"]
        if age > fresh: break
        if s["stop"] < price <= s["entry"] + P["MAX_CHASE_R"] * (s["entry"] - s["stop"]):
            return dict(s, type="croisement", entrée=s["entry"], age=age)
    return None


def watch_cross(df, price):
    """🟡 EMA rangées et serrées en ce moment, l'EMA20 remonte : le croisement peut venir."""
    from verify import compression_array
    m, E, A = compression_array(df, setups.EMA_PRESETS[X["PRESET"]])
    if len(df) < 300 or not m[-1] or E[20][-1] <= E[20][-4]: return None
    top = max(E[50][-1], E[100][-1], E[200][-1])
    stop = df.low.iloc[-X["LOOK"]:].min() - X["STOP_ATR"] * A[-1]
    return dict(niveau=top, stop=stop, support=stop, écart=(top / price - 1) * 100, rsi=round(float(df.RSI.iat[-1])))


# ---------------- setup 3 : croisement des EMA + le prix sort du nuage Ichimoku ; sortie quand l'EMA20 recroise ----------------
Y = dict(WIN=12)   # la sortie du nuage et le croisement des EMA doivent arriver à 12 bougies d'écart au plus


def cloud(df):
    """Haut et bas du nuage Ichimoku (9, 26, 52) à chaque bougie : les lignes calculées 26 bougies plus tôt."""
    h, l = df.high, df.low
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    a = ((tenkan + kijun) / 2).shift(26)
    b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    return np.fmax(a, b).to_numpy(), np.fmin(a, b).to_numpy()


ENTRY_OVER = (50, 100)   # entrée « nuage » : l'EMA20 passe au-dessus des EMA 50 et 100 (pas besoin d'attendre la 200)
EXIT_EMA = 50            # sortie : l'EMA20 repasse sous l'EMA50


def ema_top(df, over=ENTRY_OVER):
    return np.max([df[f"EMA{p}"].to_numpy() for p in over], axis=0)


def exit_line(df):
    return df[f"EMA{EXIT_EMA}"].to_numpy()


def detect_cloud(df):
    """EMA serrées + l'EMA20 passe au-dessus des EMA 50 et 100, ET le prix clôture au-dessus du nuage Ichimoku
    (il en sort : il était dans le nuage ou dessous dans les 12 bougies avant). Signal quand les deux sont vrais."""
    ctop, _ = cloud(df)
    cl, e20, top = df.close.to_numpy(), df.EMA20.to_numpy(), ema_top(df)
    n, out, last = len(df), [], -10 ** 9
    for s in detect_cross(df, over=ENTRY_OVER):
        k0 = s["conf"]
        for j in range(k0, min(n, k0 + Y["WIN"] + 1)):
            if e20[j] <= top[j]: break                                  # l'EMA20 est déjà retombée
            if np.isnan(ctop[j]) or cl[j] <= ctop[j]: continue
            if not (cl[max(0, j - Y["WIN"]):j] <= ctop[max(0, j - Y["WIN"]):j]).any(): break   # déjà au-dessus depuis longtemps
            if j - last < X["COOLDOWN"] or s["stop"] >= cl[j]: break
            out.append(dict(s, conf=j, croisement=k0, entry=cl[j]))
            last = j
            break
    return out


def ema_exit(lo, cl, e20, top, j, entry, stop, H):
    """Sortie à la 1re clôture où l'EMA20 repasse sous `top` (l'EMA50) ; stop de sécurité. En R, frais compris."""
    R = entry - stop; end = min(len(cl) - 1, j + H)
    if end <= j or R <= 0: return None
    for k in range(j + 1, end + 1):
        if lo[k] <= stop: return (stop - entry - FEE * entry) / R, k - j
        if e20[k] < top[k]: return (cl[k] - entry - FEE * entry) / R, k - j
    return (cl[end] - entry - FEE * entry) / R, end - j


def live_cloud(df, price, fresh=6):
    n = len(df); e20, top = df.EMA20.to_numpy(), ema_top(df)
    for s in reversed(detect_cloud(df)):
        age = n - 1 - s["conf"]
        if age > fresh: break
        if e20[-1] > top[-1] and s["stop"] < price <= s["entry"] + P["MAX_CHASE_R"] * (s["entry"] - s["stop"]):
            return dict(s, type="nuage", entrée=s["entry"], age=age)
    return None


def exit_now(df, recent=3, look=200):
    """🔴 Sortie : un signal « nuage » dans les `look` dernières bougies, et l'EMA20 vient de repasser sous les autres."""
    n = len(df); e20, top = df.EMA20.to_numpy(), exit_line(df)
    S = [s for s in detect_cloud(df) if s["conf"] >= n - look]
    if not S: return None
    s = S[-1]
    for k in range(s["conf"] + 1, n):
        if e20[k] < top[k]:
            if k >= n - recent:
                return dict(entrée=s["entry"], sortie=df.close.iat[k], age=n - 1 - k,
                            résultat=(df.close.iat[k] / s["entry"] - 1) * 100)
            return None
    return None


# ---------------- setup 4 : double signal ----------------
# Entrée : l'EMA20 passe au-dessus des EMA 50 et 100 (après des EMA serrées) ET une bougie clôture au-dessus des EMA 20, 50 et 100.
# Sortie : l'EMA20 est repassée sous l'EMA50 ET une bougie clôture sous les EMA 20 et 50. Stop de sécurité sous la zone serrée.
DOUBLE = dict(OVER=(50, 100), CLOSE_OVER=(20, 50, 100), EXIT_UNDER=(20, 50), WIN=12)


def detect_double(df):
    cl, e20 = df.close.to_numpy(), df.EMA20.to_numpy()
    top = ema_top(df, DOUBLE["OVER"])
    above = np.max([df[f"EMA{p}"].to_numpy() for p in DOUBLE["CLOSE_OVER"]], axis=0)
    n, out, last = len(df), [], -10 ** 9
    for s in detect_cross(df, over=DOUBLE["OVER"]):
        k0 = s["conf"]
        for j in range(k0, min(n, k0 + DOUBLE["WIN"] + 1)):
            if e20[j] <= top[j]: break                    # le croisement a échoué avant la confirmation
            if cl[j] <= above[j]: continue                # la bougie doit clôturer au-dessus des moyennes
            if j - last < X["COOLDOWN"] or s["stop"] >= cl[j]: break
            out.append(dict(s, conf=j, croisement=k0, entry=cl[j])); last = j
            break
    return out


def double_line(df):
    """Seuil de sortie : la clôture doit passer sous la plus basse des EMA 20 et 50, et l'EMA20 sous l'EMA50."""
    E = {p: df[f"EMA{p}"].to_numpy() for p in DOUBLE["EXIT_UNDER"]}
    return E[20], E[50], np.min(list(E.values()), axis=0)


def double_exit_bar(cl, e20, e50, low_ema, k):
    return e20[k] < e50[k] and cl[k] < low_ema[k]


def double_exit(lo, cl, e20, e50, low_ema, j, entry, stop, H):
    """Sortie à la 1re clôture avec EMA20 < EMA50 et prix sous les deux ; stop de sécurité. En R, frais compris."""
    R = entry - stop; end = min(len(cl) - 1, j + H)
    if end <= j or R <= 0: return None
    for k in range(j + 1, end + 1):
        if lo[k] <= stop: return (stop - entry - FEE * entry) / R, k - j
        if double_exit_bar(cl, e20, e50, low_ema, k): return (cl[k] - entry - FEE * entry) / R, k - j
    return (cl[end] - entry - FEE * entry) / R, end - j


def live_double(df, price, fresh=6):
    n = len(df); e20, top = df.EMA20.to_numpy(), ema_top(df, DOUBLE["OVER"])
    for s in reversed(detect_double(df)):
        age = n - 1 - s["conf"]
        if age > fresh: break
        if e20[-1] > top[-1] and s["stop"] < price <= s["entry"] + P["MAX_CHASE_R"] * (s["entry"] - s["stop"]):
            return dict(s, type="double", entrée=s["entry"], age=age)
    return None


def exit_now_double(df, recent=3, look=200):
    """🔴 Sortie du double signal : un signal dans les `look` dernières bougies, et la sortie vient d'arriver."""
    n = len(df); cl = df.close.to_numpy(); e20, e50, low_ema = double_line(df)
    S = [s for s in detect_double(df) if s["conf"] >= n - look]
    if not S: return None
    s = S[-1]
    for k in range(s["conf"] + 1, n):
        if double_exit_bar(cl, e20, e50, low_ema, k):
            if k >= n - recent:
                return dict(entrée=s["entry"], sortie=cl[k], age=n - 1 - k, résultat=(cl[k] / s["entry"] - 1) * 100)
            return None
    return None


# ---------------- filtres de tendance sur le token lui-même ----------------
TRENDS = ("SMA50 4h", "SMA50 1j", "structure 4h", "tout haussier")


def trend_series(h4, d1):
    """Pour chaque filtre : 1 (haussier), 0 ou NaN, indexé par l'heure où l'info est connue (clôture de la bougie).
    SMA50 4h / 1j : clôture au-dessus de la moyenne simple 50. Structure 4h : les 2 derniers sommets ET les 2 derniers
    creux confirmés (3 bougies de chaque côté) sont de plus en plus hauts."""
    out = {}
    def sma_up(d):
        m = d.close.rolling(50).mean()
        return np.where(m.notna(), (d.close > m).astype(float), np.nan)
    if h4 is not None and len(h4) > 60:
        t = h4.index + pd.Timedelta(hours=4)
        out["SMA50 4h"] = pd.Series(sma_up(h4), index=t)
        hi, lo, L = h4.high.to_numpy(), h4.low.to_numpy(), 3
        ph, pl = setups._pivots(h4.high, L, L, "high"), setups._pivots(h4.low, L, L, "low")
        v = np.full(len(h4), np.nan)
        for m in range(len(h4)):
            a, b = ph[ph + L <= m], pl[pl + L <= m]
            if len(a) >= 2 and len(b) >= 2:
                v[m] = float(hi[a[-1]] > hi[a[-2]] and lo[b[-1]] > lo[b[-2]])
        out["structure 4h"] = pd.Series(v, index=t)
    if d1 is not None and len(d1) > 55:
        out["SMA50 1j"] = pd.Series(sma_up(d1), index=d1.index + pd.Timedelta(days=1))
    return out


def trend_at(ts, T):
    """Valeurs des filtres connues à l'instant T (True / False / None)."""
    r = {}
    for k in ("SMA50 4h", "SMA50 1j", "structure 4h"):
        s = ts.get(k); v = np.nan
        if s is not None:
            i = s.index.searchsorted(T, side="right") - 1
            if i >= 0: v = s.iat[i]
        r[k] = None if pd.isna(v) else bool(v)
    vals = [r[k] for k in ("SMA50 4h", "SMA50 1j", "structure 4h")]
    r["tout haussier"] = None if None in vals else all(vals)
    return r


def trend_now(sym, source="binance"):
    import data
    h4, _ = data.candles(sym, "4h", 200, source); d1, _ = data.candles(sym, "1d", 120, source)
    return trend_at(trend_series(h4, d1), pd.Timestamp.now(tz="UTC"))


# ---------------- vérification sur l'historique ----------------
def backtest(top_n=100, tf="5m", days=10, progress=None, seed=7, only=None):
    import data
    from verify import outcome
    say = progress or (lambda *a: None)
    bar_min = data.TF_MIN[tf]; bpd = 1440 // bar_min; H = 2 * bpd               # suivi 48 h
    say(0.02, "Liste des cryptos…")
    U, _src = data.universe_for(top_n, only)
    D = data.many_candles(U.crypto.tolist(), tf, days * bpd + 300 + H, _src,
                          progress=lambda i, k: say(0.05 + 0.8 * i / k, f"Historique {i}/{k}"))
    say(0.86, "Tendance 4h et daily…")
    syms = list(D)
    H4 = data.many_candles(syms, "4h", days * 6 + 150, U.source.iat[0])
    D1 = data.many_candles(syms, "1d", days + 80, U.source.iat[0])
    say(0.9, "Rejeu du setup…")
    rng = np.random.default_rng(seed)
    step = pd.Timedelta(minutes=bar_min)
    KINDS = ("double", "nuage", "croisement", "croisement serré", "2e creux", "tardive")
    rows = {k: [] for k in KINDS} | {"hasard " + k: [] for k in KINDS}
    # filtre BTC : BTC au-dessus de sa moyenne 50 jours (clôture de la veille, pour ne rien voir du futur)
    try:
        bd, _ = data.candles("BTC", "1d", 400, U.source.iat[0])
        btc_up = (bd.close > bd.close.rolling(50).mean()).shift(1)
        btc_up.index = btc_up.index.normalize(); btc_up = btc_up[~btc_up.index.duplicated(keep="last")]
    except Exception:
        btc_up = None
    def btc_at(t):
        if btc_up is None: return None
        v = btc_up.get(t.normalize())
        return None if v is None or pd.isna(v) else bool(v)
    for sym, (df, _) in D.items():
        if len(df) < 400: continue
        df = setups.enrich(df)
        hi, lo, cl, e20 = (df[c].to_numpy() for c in ("high", "low", "close", "EMA20"))
        top = exit_line(df); d20, d50, dlow = double_line(df)
        TS = trend_series(H4.get(sym, (None,))[0], D1.get(sym, (None,))[0])
        def tags(i): return {"T " + k: v for k, v in trend_at(TS, df.index[i] + step).items()}
        vol = df["volume"].to_numpy() if "volume" in df else None
        start = len(df) - days * bpd - H
        def add(kind, j, e, stop):
            if j is None or j < start or j + H > len(df) - 1: return      # seulement les trades au suivi complet (48 h)
            o = outcome(hi, lo, cl, j, e, stop, H)
            if not o: return
            o.update(crypto=sym, date=df.index[j], btc=btc_at(df.index[j]), **tags(j))
            if vol is not None and j > 50:
                med = np.median(vol[j - 50:j])
                o["volume x"] = vol[j] / med if med > 0 else np.nan
            past = df.iloc[:j + 1]                 # seulement ce qui était connu au moment de l'entrée
            for how, lab in (("fvg", "FVG"), ("sommet", "sommet")):
                tg, src = target(past, e, stop, bar_min, how)
                rr = r_result(hi, lo, cl, j, e, stop, tg, H)
                if rr: o[f"R {lab}"], o[f"obj {lab} atteint"], o[f"src {lab}"] = rr[0], rr[1], src
            rs = [v for v, _ in resistances(past, e, bar_min) if v > e * 1.003]   # 1re résistance, sans minimum
            d = exit_diag(hi, lo, cl, j, e, stop, rs[0] if rs else None, H)
            if d: o.update({"diag " + k: v for k, v in d.items()})
            t1, _ = target(past, e, stop, bar_min, "1re")
            rr = two_step(hi, lo, cl, e20, j, e, stop, t1, H)
            if rr: o["R 2 temps"], o["obj 2 temps atteint"] = rr
            rr = ema_exit(lo, cl, e20, top, j, e, stop, 5 * bpd)
            if rr: o["R EMA20"], o["obj EMA20 atteint"], o["durée EMA20 h"] = rr[0], rr[0] > 0, rr[1] * bar_min / 60
            rr = double_exit(lo, cl, d20, d50, dlow, j, e, stop, 5 * bpd)
            if rr: o["R double"], o["obj double atteint"], o["durée double h"] = rr[0], rr[0] > 0, rr[1] * bar_min / 60
            rows[kind].append(o)
            for k in rng.integers(max(start, 300), len(df) - 2, 10):
                ob = outcome(hi, lo, cl, k, cl[k], cl[k] * (1 - o["risque %"] / 100), H)
                if ob:
                    ob.update(btc=btc_at(df.index[k]), **tags(k)); rows["hasard " + kind].append(ob)
        for s in detect_cross(df):
            add("croisement", s["conf"], s["entry"], s["stop"])
        for s in detect_cloud(df):
            add("nuage", s["conf"], s["entry"], s["stop"])
        for s in detect_double(df):
            add("double", s["conf"], s["entry"], s["stop"])
        for s in detect_cross(df, "strict"):
            add("croisement serré", s["conf"], s["entry"], s["stop"])
        for s in detect(df):
            add("2e creux", s["conf"], s["entry"], s["stop"])
            add("tardive", s["late"], s["late_entry"], s["stop"])
    say(1.0, "Terminé")
    def summ(x):
        x = pd.DataFrame(x)
        if not len(x): return {}
        extra = {}
        if "durée EMA20 h" in x: extra["durée EMA20 h"] = x["durée EMA20 h"].median()
        if "durée double h" in x: extra["durée double h"] = x["durée double h"].median()
        for lab in ("FVG", "sommet", "2 temps", "EMA20", "double"):
            if f"R {lab}" in x:
                extra[f"R moyen {lab}"] = x[f"R {lab}"].mean()
                extra[f"objectif {lab} atteint %"] = x[f"obj {lab} atteint"].astype(float).mean() * 100
        if "diag ratio" in x:
            y = x.dropna(subset=["diag ratio"])
            extra["diag"] = {"n": len(y), "dist stop %": y["diag dist stop %"].median(), "dist R1 %": y["diag dist R1 %"].median(),
                             "R1 en 48 h %": y["diag R1 en 48 h"].astype(float).mean() * 100,
                             "R1 avant stop %": y["diag R1 avant stop"].astype(float).mean() * 100,
                             "baisse d'abord %": y["diag baisse d'abord %"].median(), "hausse max %": y["diag hausse max %"].median()}
            b = pd.cut(y["diag ratio"], [-np.inf, 1, 2, np.inf], labels=["< 1", "1 à 2", "≥ 2"])
            extra["diag par ratio"] = y.groupby(b, observed=False).agg(
                cas=("diag ratio", "size"), r1_avant_stop=("diag R1 avant stop", lambda v: v.astype(float).mean() * 100),
                R_net=("diag R net tout à R1", "mean")).round(2)
        if "src FVG" in x: extra["objectif pris sur un FVG %"] = (x["src FVG"] == "FVG").mean() * 100
        return {**extra, "cas": len(x), "1R avant stop %": x["1R avant stop"].mean() * 100, "2R avant stop %": x["2R avant stop"].mean() * 100,
                "stop touché %": x["stop touché"].mean() * 100, "moyenne à 24 h %": x["à 24 h %"].mean()}
    res = {k: summ(v) for k, v in rows.items()}
    for k in KINDS:                                    # mêmes chiffres, BTC haussier seulement / volume fort seulement
        sg, hz = pd.DataFrame(rows[k]), pd.DataFrame(rows["hasard " + k])
        if not len(sg) or "btc" not in sg: continue
        res[k + " · BTC haussier"] = summ(sg[sg.btc == True])
        res["hasard " + k + " · BTC haussier"] = summ(hz[hz.btc == True]) if "btc" in hz else {}
        if "volume x" in sg:
            res[k + " · volume fort"] = summ(sg[sg["volume x"] >= 2])
        for t in TRENDS:
            c = "T " + t
            if c in sg:
                res[k + " · " + t] = summ(sg[sg[c] == True])
                res["hasard " + k + " · " + t] = summ(hz[hz[c] == True]) if c in hz else {}
    res["cas"] = pd.DataFrame([dict(o, setup=k) for k in KINDS for o in rows[k]])
    res.update(tf=tf, days=days, n=len(D))
    return res


# ---------------- cryptos qui respectent le schéma ----------------
SEL_DAYS = {"5m": 30, "15m": 90, "1h": 180, "4h": 540}
SEL = dict(MIN_SIG=5,        # au moins 5 signaux sur la période de choix
           TRAIN=2 / 3)      # 2/3 de l'historique pour choisir, le dernier tiers pour contrôler
SAVE = __import__("pathlib").Path(__file__).with_name("retenues.json")


def _btc_up(source):
    """BTC au-dessus de sa moyenne 50 jours (clôture de la veille), par jour."""
    import data
    try:
        bd, _ = data.candles("BTC", "1d", 400, source)
        b = (bd.close > bd.close.rolling(50).mean()).shift(1)
        b.index = b.index.normalize()
        return b[~b.index.duplicated(keep="last")]
    except Exception:
        return None


SEL_FILTERS = ("aucun", "BTC haussier", "SMA50 4h", "SMA50 1j", "structure 4h", "tout haussier")


def _select(x):
    """Choix sur la 1re période, contrôle sur la suivante, liste pour le direct sur tout l'historique."""
    out = dict(cas=len(x))
    if not len(x): return out
    tr, te = x[x.période == "choix"], x[x.période == "contrôle"]
    g = tr.groupby("crypto").R.agg(["size", "mean"])
    keep = set(g[(g["size"] >= SEL["MIN_SIG"]) & (g["mean"] > 0)].index)
    def st(y): return dict(cryptos=y.crypto.nunique(), cas=len(y), R=y.R.mean() if len(y) else np.nan,
                           gagnants=y.gagné.mean() * 100 if len(y) else np.nan, total=y.R.sum())
    a, b = te[te.crypto.isin(keep)], te[~te.crypto.isin(keep)]
    out.update(retenues_choix=sorted(keep), contrôle_retenues=st(a), contrôle_autres=st(b),
               début_contrôle=te.date.min() if len(te) else None)
    ga = x.groupby("crypto").R.agg(["size", "mean"])
    live = ga[(ga["size"] >= SEL["MIN_SIG"]) & (ga["mean"] > 0)].sort_values("mean", ascending=False)
    out["liste"] = [dict(crypto=c, signaux=int(r["size"]), R=round(r["mean"], 2)) for c, r in live.iterrows()]
    if len(a) < 20: v = "⚪ Trop peu de trades sur la période de contrôle pour conclure (moins de 20)."
    else:
        ra, rb = a.R.mean(), (b.R.mean() if len(b) else 0)
        if ra - rb < 0.15:
            v = "🔴 Ça ne tient pas : les cryptos choisies ne font pas mieux que les autres ensuite. C'était de la chance."
        elif ra > 0:
            v = "🟢 Ça tient : les cryptos choisies ont continué à mieux marcher sur une période qu'on n'avait pas regardée."
        else:
            v = "🟡 Le tri aide (les choisies perdent moins que les autres), mais le setup reste perdant même sur elles."
    out["verdict"] = v
    return out


def select_coins(top_n=100, tf="1h", setup="croisement", progress=None, only=None):
    """Choisit les cryptos où le schéma a marché sur la 1re période, puis regarde si elles font encore mieux
    que les autres sur la période suivante (jamais vue au moment du choix). Refait le tout pour chaque filtre de
    tendance (on ne garde alors que les signaux pris quand le filtre était haussier)."""
    import data
    say = progress or (lambda *a: None)
    bar_min = data.TF_MIN[tf]; bpd = 1440 // bar_min; H = 2 * bpd; days = SEL_DAYS[tf]
    say(0.02, "Liste des cryptos…")
    U, src0 = data.universe_for(top_n, only)
    D = data.many_candles(U.crypto.tolist(), tf, days * bpd + 300 + H, src0,
                          progress=lambda i, k: say(0.05 + 0.75 * i / k, f"Historique {i}/{k}"))
    say(0.82, "Tendance 4h et daily…")
    syms = list(D)
    H4 = data.many_candles(syms, "4h", days * 6 + 150, src0)
    D1 = data.many_candles(syms, "1d", days + 80, src0)
    btc = _btc_up(src0); step = pd.Timedelta(minutes=bar_min)
    say(0.9, "Rejeu du schéma crypto par crypto…")
    rows = []
    for sym, (df, _) in D.items():
        if len(df) < 600: continue
        df = setups.enrich(df)
        hi, lo, cl, e20 = (df[c].to_numpy() for c in ("high", "low", "close", "EMA20"))
        start = max(300, len(df) - days * bpd - H)
        cut = start + int((len(df) - H - start) * SEL["TRAIN"])
        TS = trend_series(H4.get(sym, (None,))[0], D1.get(sym, (None,))[0])
        sigs = {"croisement": detect_cross, "nuage": detect_cloud, "double": detect_double}.get(setup, detect)(df); top = exit_line(df)
        d20, d50, dlow = double_line(df)
        for s in sigs:
            j, e, stop = s["conf"], s["entry"], s["stop"]
            if j < start: continue
            if cut - H <= j < cut: continue                    # pas de trade à cheval sur les deux périodes
            if j + H > len(df) - 1: continue                   # seulement les trades au suivi complet (48 h)
            if setup == "nuage": rr = ema_exit(lo, cl, e20, top, j, e, stop, 5 * bpd)
            elif setup == "double": rr = double_exit(lo, cl, d20, d50, dlow, j, e, stop, 5 * bpd)
            else:
                t1, _ = target(df.iloc[:j + 1], e, stop, bar_min, "1re")
                rr = two_step(hi, lo, cl, e20, j, e, stop, t1, H)
            if not rr: continue
            T = df.index[j] + step
            bv = None
            if btc is not None:
                v = btc.get(df.index[j].normalize())
                bv = None if v is None or pd.isna(v) else bool(v)
            rows.append(dict(crypto=sym, date=df.index[j], R=rr[0], gagné=rr[0] > 0, période="choix" if j < cut else "contrôle",
                             **{"BTC haussier": bv}, **trend_at(TS, T)))
    say(1.0, "Terminé")
    x = pd.DataFrame(rows)
    out = dict(tf=tf, setup=setup, days=days, n=len(D), cas=len(x))
    if not len(x): return out
    out.update(_select(x))
    out["filtres"] = {}
    for f in SEL_FILTERS[1:]:
        if f in x: out["filtres"][f] = _select(x[x[f] == True])
    return out


def sel_text(R):
    """Le résultat de la sélection, en texte à copier (tous les filtres)."""
    def line(name, r):
        if "contrôle_retenues" not in r: return f"{name} : aucun signal"
        a, b = r["contrôle_retenues"], r["contrôle_autres"]
        return (f"{name} : {r['verdict'][:1]} choisies {a['R']:+.2f} R ({a['cryptos']} cryptos, {a['cas']} trades, {a['gagnants']:.0f} %) · "
                f"autres {b['R']:+.2f} R ({b['cryptos']} cryptos, {b['cas']} trades, {b['gagnants']:.0f} %) · liste {len(r.get('liste', []))}")
    out = [f"Sélection {R['setup']} {R['tf']} · {R['days']} j · {R['n']} cryptos", line("aucun filtre", R)]
    for f, r in R.get("filtres", {}).items(): out.append(line(f, r))
    out.append("Liste (aucun filtre) : " + ", ".join(f"{r['crypto']} {r['R']:+.1f}R/{r['signaux']}" for r in R.get("liste", [])))
    return "\n".join(out)


# ---------------- suivi d'une liste figée ----------------
FROZEN = __import__("pathlib").Path(__file__).with_name("figée.txt")


def freeze_code(setup, tf, syms, when=None):
    when = (when or pd.Timestamp.now(tz="UTC")).strftime("%Y-%m-%dT%H:%MZ")
    code = f"FIGÉE|{setup}|{tf}|{when}|" + ",".join(syms)
    try: FROZEN.write_text(code)
    except Exception: pass
    return code


def read_code(code):
    """'FIGÉE|setup|tf|date|A,B,C' -> dict, ou None si le texte n'est pas reconnu."""
    try:
        tag, setup, tf, when, syms = code.strip().split("|")
        assert tag == "FIGÉE"
        return dict(setup=setup, tf=tf, depuis=pd.Timestamp(when.replace("Z", "")).tz_localize("UTC"),
                    cryptos=[x.strip() for x in syms.split(",") if x.strip()])
    except Exception:
        return None


def last_frozen():
    try: return FROZEN.read_text()
    except Exception: return ""


def follow_list(code, top_n=100, progress=None):
    """Ce qu'a donné la liste figée, uniquement sur les signaux apparus APRÈS la date où elle a été figée,
    comparé aux autres cryptos du top sur la même période. Seuls les trades terminés (48 h de suivi) comptent."""
    import data
    F = read_code(code)
    if not F: return {"erreur": "Texte non reconnu : colle le texte complet qui commence par FIGÉE|"}
    say = progress or (lambda *a: None)
    tf, setup, since = F["tf"], F["setup"], F["depuis"]
    bar_min = data.TF_MIN[tf]; bpd = 1440 // bar_min; H = 2 * bpd
    elapsed = int((pd.Timestamp.now(tz="UTC") - since) / pd.Timedelta(minutes=bar_min))
    say(0.02, "Liste des cryptos…")
    U = data.universe(max(top_n, 250)); src0 = U.source.iat[0]
    syms = list(dict.fromkeys(U.crypto.head(top_n).tolist() + [c for c in F["cryptos"] if c in set(U.crypto)]))
    D = data.many_candles(syms, tf, elapsed + 400, src0, progress=lambda i, k: say(0.05 + 0.85 * i / k, f"Historique {i}/{k}"))
    rows, en_cours = [], {"liste": 0, "autres": 0}
    for sym, (df, _) in D.items():
        if len(df) < 350: continue
        df = setups.enrich(df)
        hi, lo, cl, e20 = (df[c].to_numpy() for c in ("high", "low", "close", "EMA20"))
        grp = "liste" if sym in F["cryptos"] else "autres"
        top = exit_line(df); d20, d50, dlow = double_line(df)
        for s in {"croisement": detect_cross, "nuage": detect_cloud, "double": detect_double}.get(setup, detect)(df):
            j, e, stop = s["conf"], s["entry"], s["stop"]
            if df.index[j] < since: continue
            if j + H > len(df) - 1: en_cours[grp] += 1; continue
            if setup == "nuage": rr = ema_exit(lo, cl, e20, top, j, e, stop, 5 * bpd)
            elif setup == "double": rr = double_exit(lo, cl, d20, d50, dlow, j, e, stop, 5 * bpd)
            else:
                t1, _ = target(df.iloc[:j + 1], e, stop, bar_min, "1re")
                rr = two_step(hi, lo, cl, e20, j, e, stop, t1, H)
            if rr: rows.append(dict(crypto=sym, groupe=grp, date=df.index[j], R=rr[0]))
    say(1.0, "Terminé")
    x = pd.DataFrame(rows, columns=["crypto", "groupe", "date", "R"])
    def st(y): return dict(cryptos=y.crypto.nunique(), cas=len(y), R=y.R.mean() if len(y) else np.nan,
                           gagnants=(y.R > 0).mean() * 100 if len(y) else np.nan, total=y.R.sum())
    a, b = st(x[x.groupe == "liste"]), st(x[x.groupe == "autres"])
    jours = (pd.Timestamp.now(tz="UTC") - since) / pd.Timedelta(days=1)
    if a["cas"] < 20: v = f"⚪ Pas encore assez de trades terminés sur la liste ({a['cas']}, il en faut 20). Reviens plus tard."
    elif a["R"] > 0 and a["R"] - b["R"] >= 0.15: v = "🟢 La liste figée gagne et fait mieux que les autres sur des jours neufs."
    elif a["R"] - b["R"] >= 0.15: v = "🟡 La liste fait mieux que les autres, mais perd encore."
    else: v = "🔴 La liste figée ne fait pas mieux que les autres sur des jours neufs."
    par = (x[x.groupe == "liste"].groupby("crypto").R.agg(["size", "mean"]).sort_values("mean", ascending=False)
           .round(2).rename(columns={"size": "trades", "mean": "R moyen"}))
    return dict(F, jours=jours, liste=a, autres=b, en_cours=en_cours, verdict=v, par_crypto=par)


def follow_text(Rf):
    a, b = Rf["liste"], Rf["autres"]
    f = lambda v, fmt: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)
    return (f"Suivi liste figée {Rf['setup']} {Rf['tf']} · depuis {Rf['depuis']:%d/%m %H:%M} UTC ({Rf['jours']:.1f} j)\n{Rf['verdict']}\n"
            f"liste : {f(a['R'], '+.2f')} R ({a['cas']} trades, {f(a['gagnants'], '.0f')} % gagnants, total {f(a['total'], '+.1f')} R) · "
            f"autres : {f(b['R'], '+.2f')} R ({b['cas']} trades, {f(b['gagnants'], '.0f')} %)\n"
            f"en cours : liste {Rf['en_cours']['liste']}, autres {Rf['en_cours']['autres']}\n"
            + " · ".join(f"{c} {r['R moyen']:+.2f}R/{int(r['trades'])}" for c, r in Rf["par_crypto"].iterrows()))


def save_list(res, key=None):
    import json
    try: d = json.loads(SAVE.read_text())
    except Exception: d = {}
    d[key or f"{res['setup']}|{res['tf']}"] = [r["crypto"] for r in res.get("liste", [])]
    try: SAVE.write_text(json.dumps(d))
    except Exception: pass


def load_list(setup, tf):
    import json
    try: return json.loads(SAVE.read_text()).get(f"{setup}|{tf}")
    except Exception: return None


def per_coin(cas, setup="croisement"):
    """Résultat par crypto pour un setup : nombre de trades, % qui atteignent 1R avant le stop, R moyen en 2 temps."""
    x = cas[cas.setup == setup] if "setup" in cas else cas
    if not len(x) or "R 2 temps" not in x: return pd.DataFrame()
    g = x.groupby("crypto").agg(trades=("R 2 temps", "size"), gagnés_1R=("1R avant stop", lambda v: round(v.mean() * 100)),
                                R_moyen=("R 2 temps", "mean"), R_total=("R 2 temps", "sum"))
    return g.round(2).sort_values("R_total", ascending=False).rename(columns={"gagnés_1R": "1R avant stop %", "R_moyen": "R moyen", "R_total": "R total"})


RK = {"nuage": "R moyen EMA20", "double": "R moyen double"}   # sortie propre à chaque setup


def summary_text(V):
    """Tous les résultats de la vérification en quelques lignes de texte, à copier-coller."""
    f = lambda v, fmt: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)
    out = [f"Vérif {V['tf']} · {V['days']} j · {V['n']} cryptos"]
    subs = ("BTC haussier", "SMA50 4h", "SMA50 1j", "structure 4h", "tout haussier", "volume fort")
    for k in ("double", "nuage", "croisement", "croisement serré", "2e creux", "tardive"):
        s, b = V.get(k) or {}, V.get("hasard " + k) or {}
        if not s: out.append(f"\n[{k}] aucun cas"); continue
        out.append(f"\n[{k}] {s['cas']} cas · 1R {f(s['1R avant stop %'], '.0f')}% (hasard {f(b.get('1R avant stop %'), '.0f')}%) · "
                   f"stop {f(s['stop touché %'], '.0f')}% · 24h {f(s['moyenne à 24 h %'], '+.1f')}% (hasard {f(b.get('moyenne à 24 h %'), '+.1f')}%)")
        out.append("R : " + " · ".join(f"{lab} {f(s.get('R moyen ' + key), '+.2f')}" for lab, key in
                                       (("2temps", "2 temps"), ("FVG", "FVG"), ("sommet", "sommet"), ("EMA20<50", "EMA20"), ("double", "double")))
                   + f" · durée EMA {f(s.get('durée EMA20 h'), '.0f')}h · durée double {f(s.get('durée double h'), '.0f')}h")
        d = s.get("diag"); BA = "baisse d'abord %"
        if d: out.append(f"diag : R1 +{f(d['dist R1 %'], '.1f')}% / stop -{f(d['dist stop %'], '.1f')}% · R1 avant stop {f(d['R1 avant stop %'], '.0f')}% · "
                         f"baisse {f(d[BA], '.1f')}% · hausse max +{f(d['hausse max %'], '.1f')}%")
        rk = RK.get(k, "R moyen 2 temps")
        for t in subs:
            s2, h2 = V.get(f"{k} · {t}") or {}, V.get(f"hasard {k} · {t}") or b
            if s2: out.append(f"  {t} : {s2['cas']} cas · 1R {f(s2['1R avant stop %'], '.0f')}% (hasard {f(h2.get('1R avant stop %'), '.0f')}%) · "
                              f"R 2temps {f(s2.get('R moyen 2 temps'), '+.2f')} · double {f(s2.get('R moyen double'), '+.2f')}")
    if len(V.get("cas", [])) and "setup" in V["cas"]:
        pc = per_coin(V["cas"])
        if len(pc):
            out.append("\nPar crypto (croisement, 2 temps) : " + " · ".join(f"{c} {r['R moyen']:+.2f}R/{int(r['trades'])}" for c, r in pc.iterrows()))
    return "\n".join(out)


def verdict(sig, base):
    """Une phrase : le setup fait-il mieux que le hasard ?"""
    if not sig or sig["cas"] < 15: return "⚪ Pas assez de cas pour conclure (moins de 15)."
    p = sig["1R avant stop %"] / 100
    seuil = max(10, 2 * 1.96 * np.sqrt(p * (1 - p) / sig["cas"]) * 100)
    d1, d2 = sig["1R avant stop %"] - base["1R avant stop %"], sig["moyenne à 24 h %"] - base["moyenne à 24 h %"]
    txt = f"{sig['1R avant stop %']:.0f} % atteignent 1R avant le stop, contre {base['1R avant stop %']:.0f} % au hasard"
    if d1 >= seuil and d2 > 0: return f"🟢 Mieux que le hasard : {txt}."
    if d1 <= -seuil and d2 < 0: return f"🔴 Moins bien que le hasard : {txt}."
    return f"🟡 Pas de vraie différence avec le hasard : {txt}."
