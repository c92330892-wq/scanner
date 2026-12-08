"""Indicateurs et détection des setups : compression EMA, divergence RSI, croisement EMA20/50."""
import numpy as np
import pandas as pd

# ---------- indicateurs ----------
def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(100).where(up.notna())


def atr(df, n=14):
    pc = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def enrich(df):
    df = df.copy()
    for p in (20, 50, 100, 200):
        df[f"EMA{p}"] = ema(df.close, p)
    df["RSI"], df["ATR"] = rsi(df.close), atr(df)
    return df


# ---------- 1. compression EMA (200 > 100 > 50 > 20, à plat, resserrées) ----------
EMA_PRESETS = {"souple": dict(flat=1.5, spread=4.0), "normal": dict(flat=1.0, spread=3.0), "strict": dict(flat=0.6, spread=2.0)}
FLAT_N, BREAK_LOOK = 20, 12


def ema_state(df, price, preset="normal"):
    """df enrichi (bougies clôturées). Renvoie None ou un dict (statut comp / break / near)."""
    th = EMA_PRESETS[preset]
    if len(df) < 260: return None
    E = {p: df[f"EMA{p}"].to_numpy() for p in (20, 50, 100, 200)}
    A = df.ATR.to_numpy()
    i = len(df) - 1

    def order(j): return E[200][j] > E[100][j] > E[50][j] > E[20][j]
    def flat(j): return max(abs(E[p][j] - E[p][j - FLAT_N]) for p in E) / A[j]
    def spread(j): return (E[200][j] - E[20][j]) / A[j]
    def comp(j): return order(j) and flat(j) <= th["flat"] and spread(j) <= th["spread"]

    bars = 0
    while bars < 500 and i - bars >= 0 and order(i - bars): bars += 1
    fl, sp = flat(i), spread(i)
    status, ago = None, 0
    if comp(i):
        status = "comp"
    else:
        for j in range(i - 1, i - BREAK_LOOK - 1, -1):
            if comp(j): ago = i - j; break
        if ago and price > E[200][i]:
            status = "break"
        elif order(i) and fl <= th["flat"] * 1.5 and sp <= th["spread"] * 1.5:
            status = "near"
    if not status: return None
    box = df.low.iloc[-FLAT_N:].min()      # bas de la compression (pour le stop)
    return {"statut": status, "rangées depuis": bars, "cassure il y a": ago, "pente ATR": fl, "écart ATR": sp,
            "écart %": (E[200][i] - E[20][i]) / price * 100, "EMA200": E[200][i], "EMA20": E[20][i],
            "bas compression": box, "ATR": A[i], "score": sp / th["spread"] + fl / th["flat"]}


# ---------- 2. croisement EMA20 au-dessus de l'EMA50 ----------
def ema_cross_up(df, look=8):
    e20, e50 = df.EMA20.to_numpy(), df.EMA50.to_numpy()
    n = len(df)
    for k in range(n - 1, max(n - 1 - look, 1), -1):
        if e20[k] > e50[k] and e20[k - 1] <= e50[k - 1]:
            return n - 1 - k if df.close.iat[-1] > e20[-1] else None
    return None


# ---------- 3. divergence RSI haussière (méthode du scanner M15) ----------
DIV = dict(PIV_L=5, PIV_R=3, RSI_PIV=3, MIN_GAP=6, MAX_GAP=64, EQUAL_TOL=0.5, MIN_RSI_GAP=3, RSI_LOW_MAX=40,
           DOWN_LOOKBACK=96, INVAL_BUF=0.5, FILTER_DROP=15.0, COOLDOWN=24)


def _pivots(s, L, R, kind):
    roll = s.rolling(L + R + 1)
    ext = (roll.min() if kind == "low" else roll.max()).shift(-R)
    return np.flatnonzero((s == ext).to_numpy())


def divergences(df, hours=6, bar_min=15):
    """Divergences haussières confirmées dont l'entrée date de moins de `hours` heures. df enrichi (RSI)."""
    P = DIV
    lo, hi, cl, r = (df[c].to_numpy() for c in ("low", "high", "close", "RSI"))
    n = len(df)
    pl = _pivots(df.low, P["PIV_L"], P["PIV_R"], "low")
    rph = _pivots(df.RSI, P["RSI_PIV"], P["RSI_PIV"], "high")
    start = n - int(hours * 60 / bar_min) - 1
    out, last_b, last_entry = [], -1, -10 ** 9
    start = max(0, start - P["COOLDOWN"] - P["MAX_GAP"])   # on part plus tôt pour appliquer le délai entre signaux comme le notebook
    cutoff = n - int(hours * 60 / bar_min) - 1
    for b in pl:
        conf = b + P["PIV_R"]
        if conf >= n or conf < start or conf - last_entry < P["COOLDOWN"] or np.isnan(r[b]): continue
        prev = pl[(pl <= b - P["MIN_GAP"]) & (pl >= b - P["MAX_GAP"])]
        if not len(prev): continue
        a = prev[np.argmin(lo[prev])]
        if a <= last_b or np.isnan(r[a]): continue
        if not (lo[b] <= lo[a] * (1 + P["EQUAL_TOL"] / 100) and r[b] >= r[a] + P["MIN_RSI_GAP"] and r[a] <= P["RSI_LOW_MAX"]): continue
        s0 = max(0, a - P["DOWN_LOOKBACK"])
        top = hi[s0:a + 1].max(); drop = (top - lo[a]) / top * 100
        hs = rph[(rph >= s0) & (rph < b) & (rph + P["RSI_PIV"] <= conf)]
        if len(hs) < 2: continue
        h1 = hs[np.argmax(r[hs])]
        lower = hs[(hs > h1) & (r[hs] < r[h1] - 3)]
        if not len(lower): continue
        h2 = lower[-1]; slope = (r[h2] - r[h1]) / (h2 - h1)
        if slope >= 0 or not hi[h1] > lo[a]: continue
        ts = np.arange(h2 + P["RSI_PIV"], conf + 1)
        if not (r[ts] > r[h1] + slope * (ts - h1) + 1).any(): continue
        base = min(lo[a], lo[b]); inval = base * (1 - P["INVAL_BUF"] / 100)
        broken = bool((lo[conf + 1:] < inval).any())
        out.append({"entrée": df.index[conf], "prix entrée": cl[conf], "invalidation": inval, "invalidé": broken,
                    "baisse préalable %": -drop, "retenu": drop >= P["FILTER_DROP"],
                    "RSI creux": f"{r[a]:.0f} → {r[b]:.0f}", "_conf": conf})
        last_b, last_entry = b, conf
    return [d for d in out if d.pop("_conf") >= cutoff]


def last_bear_div(df, within=12, L=5, R=3):
    """Divergence baissière récente (prix plus haut, RSI plus bas) : signal d'alerte pour une sortie."""
    h, r, n = df.high.to_numpy(), df.RSI.to_numpy(), len(df)
    piv = _pivots(df.high, L, R, "high")
    for a, b in zip(piv[:-1][::-1], piv[1:][::-1]):
        if n - 1 - (b + R) > within: break
        if 5 <= b - a <= 60 and h[b] > h[a] and r[b] < r[a] - 2:
            return n - 1 - (b + R)
    return None


# ---------- niveaux ----------
def swing_levels(df, price, L=5, days=7, bar_min=60, kind="high", min_dist=1.0):
    d = df.tail(int(days * 1440 / bar_min))
    s = d.high if kind == "high" else d.low
    piv = s.iloc[_pivots(s, L, L, kind)].to_numpy() if len(s) > 2 * L else np.array([])
    if kind == "high":
        lv = sorted(v for v in piv if v > price * (1 + min_dist / 100))
    else:
        lv = sorted((v for v in piv if v < price * (1 - min_dist / 100)), reverse=True)
    out = []
    for v in lv:                                   # fusion des niveaux à moins de 0.7 %
        if not out or abs(v / out[-1] - 1) > 0.007: out.append(v)
    return out


def p_target_first(df, price, tgt, stop, hours=24, n_sim=3000, block=8, days=5, seed=1, bar_min=15):
    """Probabilité (%) de toucher l'objectif avant le stop dans `hours` heures (bootstrap par blocs, tendance retirée)."""
    d = df.tail(int(days * 1440 / bar_min) + 1); c0 = d.close.shift(1)
    rc = np.log(d.close / c0).to_numpy()[1:]; uh = np.log(d.high / c0).to_numpy()[1:]; ul = np.log(d.low / c0).to_numpy()[1:]
    if len(rc) < block * 3: return np.nan
    mu = np.nanmean(rc); rc, uh, ul = rc - mu, uh - mu, ul - mu
    K = int(hours * 60 / bar_min); n = len(rc); rng = np.random.default_rng(seed)
    st = rng.integers(0, n - block, size=(n_sim, -(-K // block)))
    idx = (st[:, :, None] + np.arange(block)).reshape(n_sim, -1)[:, :K]
    prev = np.concatenate([np.zeros((n_sim, 1)), np.cumsum(rc[idx], 1)[:, :-1]], 1)
    up = (prev + uh[idx]) >= np.log(tgt / price); dn = (prev + ul[idx]) <= np.log(stop / price)
    fu = np.where(up.any(1), up.argmax(1), K + 1); fd = np.where(dn.any(1), dn.argmax(1), K + 1)
    return float(((fu < fd) & (fu <= K)).mean() * 100)


def trend_label(df):
    r = df.iloc[-1]
    if r.EMA20 > r.EMA50 > r.EMA100 > r.EMA200: return "📈 haussière (EMA 20>50>100>200)"
    if r.EMA200 > r.EMA100 > r.EMA50 > r.EMA20: return "📉 baissière (EMA 200>100>50>20)"
    return "↔️ mixte"
