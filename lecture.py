"""Lecture commune : transforme positions + actualité + contexte en « pour / contre »."""
import numpy as np


def positions_pros_cons(R, rising=True):
    """R = mesures du module positions. rising : le prix monte-t-il (sert à lire l'open interest)."""
    pros, cons = [], []
    f = R.get("funding")
    crowd = max([R.get(f"L/S {lab}") or 0 for lab in ("comptes Binance", "comptes OKX", "comptes Gate")] or [0])
    if f is not None:
        if f < -0.01 and crowd >= 1.5:
            cons.append(f"bras de fer : petits comptes acheteurs (L/S {crowd:.2f}) contre gros vendeurs (funding {f:+.3f} %) : "
                        "c'est souvent la foule qui se fait liquider")
        elif f < -0.01: pros.append(f"funding négatif ({f:+.3f} %) : shorts à racheter")
        elif f > 0.05: cons.append(f"funding très élevé ({f:+.3f} %) : trop de longs, risque de purge")
        elif f > 0.03: cons.append(f"funding élevé ({f:+.3f} %)")
    dp, doi = R.get("prix 4h"), R.get("OI 4h")
    if dp is not None and doi is not None and abs(doi) >= 1:
        if dp > 0 and doi > 0 and crowd >= 1.5:     # la foule est déjà longue : encore plus de longs = plus de monde à liquider
            bf = [i for i, x in enumerate(cons) if x.startswith("bras de fer")]
            if bf: cons[bf[0]] += f" ; et elle en rajoute (open interest {doi:+.1f} % en 4 h)"      # même fait : compté une seule fois
            else: cons.append(f"hausse portée par encore plus de longs à levier alors que la foule est déjà longue (L/S {crowd:.2f})")
        elif dp > 0 and doi > 0: pros.append("hausse avec nouveaux acheteurs à levier (open interest en hausse)")
        elif dp > 0 and doi < 0: cons.append("hausse = rachat de shorts (fragile)")
        elif dp < 0 and doi > 0: pros.append("nouveaux shorts sous le prix : carburant de squeeze") if rising else cons.append("nouveaux shorts")
    p1, o1 = R.get("prix 1h"), R.get("OI 1h")
    if p1 is not None and o1 is not None and o1 >= 5 and p1 <= -1:
        cons.append(f"dernière heure : levier {o1:+.0f} % et prix {p1:+.1f} % → acheteurs à levier piégés")
    r = R.get("futures/spot 24h")
    if r is not None:
        if r > 10: cons.append(f"futures = {r:.0f} × spot : mouvement de levier")
        elif r < 3: pros.append(f"spot important (futures = {r:.1f} × spot)")
    pk, pk4, up = R.get("prime coréenne"), R.get("prime coréenne 4h avant"), R.get("part Upbit %", 0)
    if pk is not None:
        if pk > 2: pros.append(f"prime coréenne {pk:+.1f} % : demande coréenne forte")
        elif pk < -1: cons.append(f"prime coréenne {pk:+.1f} % : Corée vendeuse")
        if pk4 is not None and up > 15:
            if pk - pk4 > 0.7: pros.append(f"la Corée accélère (prime {pk4:+.1f} → {pk:+.1f} %)")
            elif pk4 - pk > 0.7: cons.append(f"la demande coréenne retombe (prime {pk4:+.1f} → {pk:+.1f} %)")
    for lab in ("comptes Binance", "comptes OKX"):
        v, v0 = R.get(f"L/S {lab}"), R.get(f"L/S {lab} 24h avant")
        if v is not None and v0 and v > 1.5 and v > v0 * 1.2 and not any(("L/S" in x) for x in cons):     # foule déjà comptée
            cons.append(f"petits traders très acheteurs (L/S {lab} {v0:.2f} → {v:.2f})"); break
    return pros, cons


def news_pros_cons(S):
    pros, cons = [], []
    if not S or not S.get("n"): return pros, cons
    def t(x): return f" : « {x[:90]}{'…' if len(x) > 90 else ''} »" if isinstance(x, str) else ""
    if S.get("hack"): cons.append("piratage / exploit dans l'actualité (3 j)" + t(S["hack"]))
    if S.get("unlock"): cons.append("unlock dans l'actualité (7 j)" + t(S["unlock"]))
    if S.get("listing"): pros.append("listing récent dans l'actualité" + t(S["listing"]))
    elif S.get("listing_old"): cons.append("listing déjà passé ou hausse déjà racontée : sûrement déjà dans le prix" + t(S["listing_old"]))
    sc = S.get("score", 0)
    if sc > 0.3 and not S.get("listing"): pros.append(f"actualité récente positive ({sc:+.2f})")
    elif sc < -0.3: cons.append(f"actualité récente négative ({sc:+.2f})")
    return pros, cons


def fmt_price(x):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "–"
    if x >= 1000: return f"{x:,.1f}".replace(",", " ")
    if x >= 1: return f"{x:.4f}"
    return np.format_float_positional(x, precision=4, unique=False, fractional=False, trim="-")
