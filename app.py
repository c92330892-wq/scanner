"""Appli Streamlit : scanner combiné, analyse d'une crypto, plan de sortie. Données publiques, aucune clé."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib

import data, setups, lecture, positions, news, scanner, verify, monsetup, zones, flows, features, perf, precurseurs, combos
import analyse as an

# Streamlit garde les modules en mémoire entre deux mises à jour : on les recharge à chaque exécution
# pour que la page et le moteur soient toujours de la même version (évite un mélange ancien / nouveau code).
for _m in (data, setups, lecture, positions, news, scanner, verify, monsetup, zones, flows, features, perf, precurseurs, combos, an):
    importlib.reload(_m)
fp = lecture.fmt_price

st.set_page_config(page_title="Scanner crypto", page_icon="📈", layout="centered")
st.markdown("""<style>
.block-container{padding-top:1.2rem;padding-bottom:3rem}
.stButton button{width:100%;min-height:3.2rem;font-size:1.1rem;font-weight:600}
header[data-testid="stHeader"]{display:none}
.kv{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px;margin:.3rem 0 .6rem}
.kv div{background:rgba(128,128,128,.10);border-radius:8px;padding:6px 8px;line-height:1.25}
.kv b{display:block;font-size:1.05rem}.kv span{font-size:.75rem;color:#888}
.small{color:#888;font-size:.85rem}
</style>""", unsafe_allow_html=True)

TZ = "Europe/Paris"
TFN = {"5m": "M5", "15m": "M15", "1h": "H1", "4h": "H4"}
COL = {20: "#ff4f00", 50: "#2b6cff", 100: "#9b5cf6", 200: "#888888"}


def tv(sym):
    return f"[{sym}](https://www.tradingview.com/chart/?symbol=BINANCE:{sym}USDT)"


def chart(df, lines=(), n=160, title="", key=None):
    d = df.tail(n)
    fig = go.Figure(go.Candlestick(x=d.index.tz_convert(TZ), open=d.open, high=d.high, low=d.low, close=d.close, name="prix",
                                   increasing_line_color="#16a34a", decreasing_line_color="#dc2626"))
    for p, c in COL.items():
        if f"EMA{p}" in d:
            fig.add_trace(go.Scatter(x=d.index.tz_convert(TZ), y=d[f"EMA{p}"], name=f"EMA{p}", line=dict(color=c, width=1.4)))
    for y, lab, c in lines:
        if y and np.isfinite(y):
            fig.add_hline(y=y, line=dict(color=c, dash="dash", width=1), annotation_text=lab, annotation_position="top left")
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=30, b=0), title=title, xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=-0.12), hovermode="x unified")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def setup_chart(h, title, key):
    """Ton setup tel que le code le voit : ligne rouge (creux du prix), verte (creux du RSI), orange (oblique du RSI cassée)."""
    from plotly.subplots import make_subplots
    if h["type"] in ("croisement", "nuage", "double"): return cross_chart(h, title, key)
    df = h["df"]; a, b, h1, k = h["a"], h["b"], h["h1"], h["brk"]
    i0 = max(0, min(a, h1) - 25); d = df.iloc[i0:]; x = d.index.tz_convert(TZ); X = lambda i: df.index[i].tz_convert(TZ)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=x, open=d.open, high=d.high, low=d.low, close=d.close, name="prix",
                                 increasing_line_color="#16a34a", decreasing_line_color="#dc2626"), 1, 1)
    for p, c in COL.items():
        fig.add_trace(go.Scatter(x=x, y=d[f"EMA{p}"], name=f"EMA{p}", line=dict(color=c, width=1.3)), 1, 1)
    lo = df.low.to_numpy(); r = df.RSI.to_numpy()
    fig.add_trace(go.Scatter(x=[X(a), X(b)], y=[lo[a], lo[b]], mode="lines+markers", name="ligne rouge",
                             line=dict(color="#dc2626", width=3)), 1, 1)
    for y, lab, c in ((h["entrée"], "entrée", "#2b6cff"), (h["stop"], "stop", "#991b1b"), (h["objectif"], "1re sortie", "#16a34a")):
        fig.add_hline(y=y, line=dict(color=c, dash="dash", width=1), annotation_text=lab, annotation_position="top left", row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=d.RSI, name="RSI", line=dict(color="#7c3aed", width=1.2)), 2, 1)
    fig.add_trace(go.Scatter(x=[X(a), X(b)], y=[r[a], r[b]], mode="lines+markers", name="ligne verte",
                             line=dict(color="#16a34a", width=3)), 2, 1)
    fig.add_trace(go.Scatter(x=[X(h1), X(k)], y=[r[h1], r[h1] + h["slope"] * (k - h1)], mode="lines", name="ligne orange",
                             line=dict(color="#f59e0b", width=3)), 2, 1)
    fig.add_trace(go.Scatter(x=[X(h["conf"])], y=[df.close.iat[h["conf"]]], mode="markers", name="signal",
                             marker=dict(symbol="triangle-up", size=13, color="#2b6cff")), 1, 1)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=30, b=0), title=title, xaxis_rangeslider_visible=False,
                      showlegend=False, hovermode="x unified")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def cross_chart(h, title, key):
    """EMA serrées (zone grise) puis croisement de l'EMA20 (▲)."""
    df = h["df"]; c0, k = h["c0"], h["conf"]
    d = df.iloc[max(0, c0 - 60):]; x = d.index.tz_convert(TZ); X = lambda i: df.index[i].tz_convert(TZ)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=x, open=d.open, high=d.high, low=d.low, close=d.close, name="prix",
                                 increasing_line_color="#16a34a", decreasing_line_color="#dc2626"))
    for p, c in COL.items():
        fig.add_trace(go.Scatter(x=x, y=d[f"EMA{p}"], name=f"EMA{p}", line=dict(color=c, width=1.5)))
    fig.add_vrect(x0=X(c0), x1=X(k), fillcolor="#94a3b8", opacity=0.18, line_width=0)
    if h["type"] == "nuage":
        ct, cb = monsetup.cloud(df); i0 = len(df) - len(d)
        fig.add_trace(go.Scatter(x=x, y=cb[i0:], line=dict(width=0), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=ct[i0:], line=dict(width=0), fill="tonexty", fillcolor="rgba(22,163,74,0.15)", name="nuage"))
    for y, lab, c in ((h["entrée"], "entrée", "#2b6cff"), (h["stop"], "stop", "#991b1b"), (h["objectif"], "1re sortie", "#16a34a")):
        fig.add_hline(y=y, line=dict(color=c, dash="dash", width=1), annotation_text=lab, annotation_position="top left")
    fig.add_trace(go.Scatter(x=[X(k)], y=[df.close.iat[k]], mode="markers", name="signal",
                             marker=dict(symbol="triangle-up", size=13, color="#2b6cff")))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=30, b=0), title=title, xaxis_rangeslider_visible=False,
                      showlegend=False, hovermode="x unified")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def ex_chart(r, tf, key):
    """Un signal passé : bougies, EMA, entrée, stop et ▲ au signal."""
    d = r["_win"]; x = d.index.tz_convert(TZ)
    fig = go.Figure(go.Candlestick(x=x, open=d.open, high=d.high, low=d.low, close=d.close, name="prix",
                                   increasing_line_color="#16a34a", decreasing_line_color="#dc2626"))
    for p, c in COL.items():
        fig.add_trace(go.Scatter(x=x, y=d[f"EMA{p}"], name=f"EMA{p}", line=dict(color=c, width=1.3)))
    for y, lab, c in ((r["entrée"], "entrée", "#2b6cff"), (r["stop"], "stop", "#991b1b")):
        fig.add_hline(y=y, line=dict(color=c, dash="dash", width=1), annotation_text=lab, annotation_position="top left")
    t = r["date"].tz_convert(TZ)
    fig.add_trace(go.Scatter(x=[t], y=[r["entrée"]], mode="markers", marker=dict(symbol="triangle-up", size=13, color="#2b6cff")))
    i = d.index.searchsorted(r["date"])                   # vue de départ : ~150 bougies autour du signal
    x0, x1 = x[max(0, i - 120)], x[min(len(x) - 1, i + 60)]
    sub = d.iloc[max(0, i - 120):i + 61]
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), xaxis_rangeslider_visible=False, showlegend=False,
                      hovermode="x unified", xaxis_range=[x0, x1],
                      yaxis_range=[sub.low.min() * 0.995, sub.high.max() * 1.005], dragmode="pan")
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displayModeBar": True, "displaylogo": False, "scrollZoom": True,
                            "modeBarButtonsToRemove": ["select2d", "lasso2d", "toImage"]})
    st.caption("Glisse pour te déplacer · boutons + / − pour zoomer · « maison » ou double-tap = tout l'historique chargé (≈ 500 bougies avant).")


def pos_flat(pos):
    st.markdown("**🧲 Positions (futures, spot, Corée)**")
    for v in pos.get("verdict", []): st.markdown("• " + v)
    for f in pos.get("facts", []): st.markdown(f)
    if pos.get("status"):
        ok = sum(s == "✅" for s in pos["status"].values())
        st.caption(f"Sources : {ok}/{len(pos['status'])} ont répondu")


def news_flat(nw, n=6):
    if nw is None or not len(nw):
        st.caption("📰 Aucune actualité trouvée sur 7 jours."); return
    st.markdown(f"**📰 Actualité** ({len(nw)} articles sur 7 j)")
    for _, r in nw.head(n).iterrows():
        d = r.date.tz_convert(TZ).strftime("%d/%m %H:%M") if pd.notna(r.date) else ""
        ic = "🟢" if r.ton > 0 else "🔴" if r.ton < 0 else "⚪"
        st.markdown(f"{ic} {d} · [{r.titre}]({r.lien}) · *{r.source}*")


def why(pros, cons, k=2):
    """Une ligne : les 2 meilleurs arguments pour et contre."""
    parts = [f"✅ {x}" for x in pros[:k]] + [f"⚠️ {x}" for x in cons[:k]]
    if parts: st.markdown("<br>".join(parts), unsafe_allow_html=True)


def kv(items):
    """Petits blocs chiffrés côte à côte (lisibles sur téléphone)."""
    cells = "".join(f"<div><span>{k}</span><b>{v}</b><span>{sub}</span></div>" for k, v, sub in items)
    st.markdown(f"<div class='kv'>{cells}</div>", unsafe_allow_html=True)


def pros_cons(pros, cons):
    if pros: st.markdown("**Pour** : " + " · ".join(pros))
    if cons: st.markdown("**Contre** : " + " · ".join(cons))


def action_line(c):
    p, v = c["plan"], c["verdict"]
    if v.startswith("🔴"): return "👉 **Passer.**"
    if p.get("conseil"): return f"👉 Pas au prix actuel : **ordre limite à {fp(p['entrée max'])}**, stop {fp(p['stop'])}."
    if c["prio"] == 2:
        return f"👉 **Ordre stop d'achat à {fp(p['entrée'])}** (ne se déclenche que si le prix casse l'EMA200), stop {fp(p['stop'])}."
    verb = "Acheter" if v.startswith("🟢") else "Si ça se confirme : acheter"
    return f"👉 **{verb} au marché**, stop {fp(p['stop'])}, vendre la moitié à {fp(p['objectifs'][0])}."


def _analyse_from(sym):
    """Lance l'analyse d'une crypto depuis une autre page (le champ de l'onglet Analyse suit)."""
    st.session_state.an_sym = sym; st.session_state.last_sym = sym; st.session_state.an_from_mc = sym
    try:
        st.session_state.res_an = an.analyse(sym)
    except Exception as e:
        st.session_state.res_an = None; st.session_state.an_err = f"{sym} : {e}"


MY_DEFAULT = "NEAR, UNI, BCH, QNT, SOL, TAO, PLUME, ARB, AERO, ZEC"
with st.expander(f"📋 Ma liste de cryptos ({len(data.parse_list(st.session_state.get('my_list', MY_DEFAULT)))})"):
    st.text_input("Sépare par des virgules", value=MY_DEFAULT, key="my_list",
                  help="Utilisée quand tu choisis « ma liste » dans Cryptos (scanner et vérifications).")
    MY = data.parse_list(st.session_state.get("my_list", MY_DEFAULT))
    st.caption(" · ".join(MY))
MY = data.parse_list(st.session_state.get("my_list", MY_DEFAULT))
ML = "ma liste"

tab1, tab5, tab6, tab2, tab3, tab4 = st.tabs(["🔎 Scanner", "🏆 Perf", "💰 Market cap", "📊 Analyse", "🚪 Sortie", "🧪 Vérifier"])

# ======================= SCANNER =======================
with tab1:
    st.markdown("### 🔎 Ton setup")
    m_setup = st.radio("Setup", ["double", "zones", "croisement", "nuage", "2e creux"], horizontal=True, key="m_setup",
                       format_func={"double": "Double signal", "zones": "Zones H1/H4", "nuage": "EMA + nuage", "croisement": "EMA serrées + croisement", "2e creux": "2e creux RSI"}.get)
    if m_setup == "zones":
        st.caption("Après un pump (+8 % en H1, +15 % en H4), le prix revient sur le **0,5 – 0,618** de Fibonacci de la jambe "
                   "(souvent avec un FVG haussier) → quand l'**EMA20 repasse au-dessus de l'EMA50** dans ta petite unité, entrée. "
                   "Stop sous le plus bas atteint dans la zone, signal pris seulement si le 0,382 vaut au moins 1,5 fois le risque · moitié au 0,382 · reste au 0,236. Pas un conseil financier.")
    elif m_setup == "double":
        st.caption("**Entrée** : EMA serrées, puis l'EMA20 passe au-dessus des EMA 50 et 100 **et** une bougie **clôture au-dessus** des EMA 20, 50 et 100. "
                   "**Sortie** : l'EMA20 repasse sous l'EMA50 **et** une bougie **clôture sous** les EMA 20 et 50. "
                   "Stop de sécurité sous la zone serrée. Pas un conseil financier.")
    elif m_setup == "nuage":
        st.caption("EMA rangées 200 > 100 > 50 > 20 et **serrées** · l'EMA20 passe au-dessus des EMA 50 et 100 (pas besoin d'attendre la 200) **et** le prix "
                   "sort par le haut du nuage Ichimoku → entrée. **Sortie** quand l'EMA20 repasse sous l'EMA50. "
                   "Stop de sécurité sous la zone serrée. Pas un conseil financier.")
    elif m_setup == "croisement":
        st.caption("EMA rangées 200 > 100 > 50 > 20, **serrées** (écart ≤ 3 ATR) et plates · puis l'EMA20 passe au-dessus des "
                   "EMA 50, 100 et 200 → entrée. Stop sous le plus bas de la zone serrée. Pas un conseil financier.")
    else: st.caption("EMA rangées 200 > 100 > 50 > 20 et prix sous les quatre · le prix stagne sur un support (rouge) · creux du RSI "
               "montants (vert) · cassure de l'oblique baissière du RSI (orange) → entrée au 2e creux. Pas un conseil financier.")
    with st.expander("⚙️ Réglages"):
        c1, c2 = st.columns(2)
        tf = c1.selectbox("Unité", ["5m", "15m", "1h", "4h"], index=0, format_func=TFN.get, key="m_tf")
        top_n = c2.selectbox("Cryptos", [50, 100, 150, 250, ML], index=2, key="m_n")
        ret = st.session_state.get("retenues", {}).get(f"{m_setup}|{tf}") or monsetup.load_list(m_setup, tf)
        only = None
        if top_n == ML:
            only, top_n = MY, 100
            st.caption(f"Scan de ta liste : {', '.join(MY)}")
        elif ret:
            if st.checkbox(f"Seulement les cryptos retenues ({len(ret)})", value=True, key="m_only"): only = ret
        else:
            st.caption("Pas encore de liste de cryptos retenues pour ce setup et cette unité (onglet 🧪 Vérifier).")
    m_trend = st.selectbox("Filtre tendance du token", ["aucun", "SMA50 4h", "SMA50 1j", "structure 4h", "tout haussier"], key="m_trend",
                           help="SMA50 : le prix au-dessus de sa moyenne simple 50. Structure 4h : sommets et creux de plus en plus hauts. "
                                "Tout haussier : les trois à la fois.")
    if st.button("🔄 Analyser maintenant", type="primary", key="scan", width="stretch"):
        bar = st.progress(0.0, "Démarrage…")
        try:
            st.session_state.res_scan = zones.scan(top_n, tf, lambda f, t: bar.progress(min(f, 1.0), t), only) if m_setup == "zones" else monsetup.scan(top_n, tf, lambda f, t: bar.progress(min(f, 1.0), t), m_setup, only, None if m_trend == "aucun" else m_trend)
        except Exception as e:
            st.error(f"Échec du scan : {type(e).__name__} : {e}")
            st.exception(e)
        bar.empty()
    S = st.session_state.get("res_scan")
    if S and S.get("zones"):
        lab = TFN[S["tf"]]
        st.markdown(f"<p class='small'>Scan du {S['heure']:%d/%m à %H:%M} · {S['n']} cryptos · déclencheur en {lab} · {S['durée']:.0f} s</p>",
                    unsafe_allow_html=True)
        if not S["hits"]: st.info("Aucune entrée en ce moment. **Pas de trade.**")
        zlab = lambda w: f"zone {w['zone'].upper()}" + (" + FVG" if w["fvg"] else "")
        for h in S["hits"]:
            L_ = h["lev"]; e, stop = h["entrée"], h["stop"]
            with st.container(border=True):
                st.markdown(f"#### {tv(h['crypto'])} · 🟢 Entrer · {zlab(h)}")
                quand = "à l'instant" if h["age"] == 0 else f"il y a {h['age']} bougie{'s' if h['age'] > 1 else ''} {lab}"
                st.caption(f"Pump de +{h['hausse']:.0f} % · retour sur le 0,5 – 0,618 · EMA20 repassée au-dessus de l'EMA50 {quand} à {fp(h['signal'])}")
                kv([("Entrée", fp(e), ""), ("Stop", fp(stop), f"{(stop / e - 1) * 100:.1f} %"),
                    ("0,382", fp(L_[0.382]), f"{(L_[0.382] / e - 1) * 100:+.1f} %"), ("0,236", fp(L_[0.236]), f"{(L_[0.236] / e - 1) * 100:+.1f} %")])
                st.markdown(f"👉 **Acheter au marché (≈ {fp(e)})**, stop {fp(stop)}. Au **0,382 ({fp(L_[0.382])})** : vendre la moitié et "
                            f"remonter le stop à l'entrée. Le reste au **0,236 ({fp(L_[0.236])})**.")
                with st.expander("📈 Graphique"):
                    chart(h["df"], [(L_[0.236], "0,236", "#16a34a"), (L_[0.382], "0,382", "#16a34a"), (L_[0.5], "0,5", "#f59e0b"),
                                    (L_[0.618], "0,618", "#f59e0b"), (L_[0.786], "0,786", "#991b1b"), (stop, "stop", "#991b1b")],
                          n=300, title=lab, key=f"ch_z_{h['crypto']}")
        if S["inzone"]:
            st.markdown(f"**🟡 Dans la zone** ({len(S['inzone'])}) : le prix est revenu sur le 0,5 – 0,618, pas encore de signal {lab}.")
            for w in S["inzone"][:12]:
                L_ = w["lev"]
                with st.container(border=True):
                    st.markdown(f"**{tv(w['crypto'])}** · prix {fp(w['prix'])} · {zlab(w)} · pump +{w['hausse']:.0f} %")
                    st.markdown(f"Zone **{fp(L_[0.618])} – {fp(L_[0.5])}** · invalidée sous {fp(L_[0.786])} · cibles {fp(L_[0.382])} puis {fp(L_[0.236])}. "
                                f"👉 Attendre que l'EMA20 repasse au-dessus de l'EMA50 en {lab}.")
                    with st.expander("📈 Graphique"):
                        chart(w["df"], [(L_[0.382], "0,382", "#16a34a"), (L_[0.5], "0,5", "#f59e0b"), (L_[0.618], "0,618", "#f59e0b"),
                                        (L_[0.786], "0,786", "#991b1b")], n=300, title=lab, key=f"ch_zi_{w['crypto']}")
        if S["near"]:
            st.markdown(f"**👀 Approche de la zone** ({len(S['near'])}) : " + " · ".join(
                f"{w['crypto']} ({zlab(w)}, à {w['écart']:.1f} % du 0,5 = {fp(w['lev'][0.5])})" for w in S["near"][:15]))
        if S.get("erreurs"):
            st.caption(f"{len(S['erreurs'])} crypto(s) ignorée(s) (données incomplètes).")
    elif S and "hits" in S:
        lab = TFN[S['tf']]
        st.markdown(f"<p class='small'>Scan du {S['heure']:%d/%m à %H:%M} · {S['n']} cryptos{' (liste choisie)' if only else ''} en {lab} · {S['durée']:.0f} s</p>",
                    unsafe_allow_html=True)
        if S.get("écartés"):
            st.caption(f"{S['écartés']} signal(aux) écarté(s) par le filtre « {S['filtre']} ».")
        if not S["hits"]:
            st.info("Aucune entrée en ce moment. **Pas de trade.**")
        for h in S["hits"]:
            e, stop, tg = h["entrée"], h["stop"], h["objectif"]
            with st.container(border=True):
                titre = {"2e creux": "🟢 Entrer", "croisement": "🟢 Entrer · croisement", "nuage": "🟢 Entrer · EMA + nuage", "double": "🟢 Entrer · double signal", "tardive": "🟢 Entrer · entrée tardive"}[h["type"]]
                st.markdown(f"#### {tv(h['crypto'])} · {titre}")
                quand = "à l'instant" if h["age"] == 0 else f"il y a {h['age']} bougie{'s' if h['age'] > 1 else ''} {lab}"
                st.caption(("2e creux confirmé " if h["type"] == "2e creux" else "EMA20 passée au-dessus des EMA 50 et 100 et clôture au-dessus des moyennes "
                            if h["type"] == "double" else "EMA20 passée au-dessus des EMA 50 et 100 " if h["type"] == "nuage"
                            else "EMA20 passée au-dessus des EMA 50, 100 et 200 "
                            + ("après des EMA serrées " if h["type"] == "croisement" else "")
                            + ("et prix sorti du nuage " if h["type"] == "nuage" else ""))
                           + f"{quand} à {fp(h['signal'])} · RSI {h['rsi']}")
                if h["type"] == "double":
                    kv([("Entrée", fp(e), ""), ("Stop sécurité", fp(stop), f"{(stop / e - 1) * 100:.1f} %"),
                        ("Sortie", "EMA20 < EMA50", "+ clôture sous les deux")])
                    st.markdown(f"👉 **Acheter au marché (≈ {fp(e)})**, stop de sécurité {fp(stop)}. **Vendre tout** à la 1re clôture "
                                "sous les EMA 20 et 50 une fois l'EMA20 repassée sous l'EMA50 (le scan te le signale dans 🔴 Sortir).")
                elif h["type"] == "nuage":
                    kv([("Entrée", fp(e), ""), ("Stop sécurité", fp(stop), f"{(stop / e - 1) * 100:.1f} %"),
                        ("Sortie", "EMA20 < EMA50", "quand elle repasse dessous")])
                    st.markdown(f"👉 **Acheter au marché (≈ {fp(e)})**, stop de sécurité {fp(stop)}. **Vendre tout** à la 1re clôture "
                                "où l'EMA20 repasse sous l'EMA50 (le scan te le signale dans 🔴 Sortir).")
                else:
                  kv([("Entrée", fp(e), ""), ("Stop", fp(stop), f"{(stop / e - 1) * 100:.1f} %"),
                    ("1re sortie", fp(tg), f"{(tg / e - 1) * 100:+.1f} % · " + {"FVG": "FVG ouvert", "sommet": "ancien sommet", "2R": "2× le risque"}[h["objectif_type"]])])
                  st.markdown(f"👉 **Acheter au marché (≈ {fp(e)})**, stop {fp(stop)} ({'sous la zone serrée' if h['type'] == 'croisement' else 'sous la ligne rouge'}). À {fp(tg)} : vendre la moitié "
                            "et remonter le stop à l'entrée. Le reste : vendre à la 1re clôture sous l'EMA20.")
                T_ = h.get("tendance") or {}
                if T_:
                    ic = lambda v: "✅" if v else ("❌" if v is False else "?")
                    st.markdown("Tendance du token : " + " · ".join(f"{k} {ic(T_.get(k))}" for k in ("SMA50 4h", "SMA50 1j", "structure 4h")))
                for a in h["alertes"][:3]: st.markdown(f"⚠️ {a}")
                with st.expander("📈 Graphique"):
                    setup_chart(h, lab, key=f"ch_scan_{h['crypto']}")
                    if h["type"] == "nuage": st.caption("Gris : EMA serrées · vert : nuage Ichimoku · ▲ : signal.")
                    elif h["type"] == "croisement": st.caption("Gris : EMA serrées · ▲ : l'EMA20 passe au-dessus des autres.")
                    elif h["type"] == "double": st.caption("Gris : EMA serrées puis croisement · ▲ : 1re clôture au-dessus des EMA 20, 50 et 100.")
                    else: st.caption("Rouge : les deux creux du prix · verte : les creux du RSI · orange : l'oblique du RSI, jusqu'à sa cassure · ▲ : signal.")
        W = S.get("watch", [])
        if W and S.get("setup") in ("croisement", "nuage", "double"):
            st.markdown(f"**🟡 À surveiller** ({len(W)}) : EMA rangées et serrées, l'EMA20 remonte. Le croisement n'a pas encore eu lieu.")
            for w in W[:12]:
                with st.container(border=True):
                    st.markdown(f"**{tv(w['crypto'])}** · prix {fp(w['prix'])} · EMA du haut {fp(w['niveau'])} ({w['écart']:+.1f} %) · RSI {w['rsi']}")
                    st.markdown(("👉 Entrer seulement quand l'EMA20 passe au-dessus des EMA 50 et 100 et que le prix sort du nuage. " if S.get("setup") == "nuage"
                                 else "👉 Entrer seulement quand l'EMA20 passe au-dessus des EMA 50 et 100 et qu'une bougie clôture au-dessus des EMA 20, 50 et 100. "
                                 if S.get("setup") == "double"
                                 else "👉 Entrer seulement quand l'EMA20 passe au-dessus des EMA 50, 100 et 200. ") + f"Stop vers {fp(w['stop'])}.")
                    with st.expander("📈 Graphique"):
                        chart(w["df"], [(w["niveau"], "EMA du haut", "#f59e0b"), (w["stop"], "stop", "#991b1b")], n=150,
                              title=TFN[S['tf']], key=f"ch_w_{w['crypto']}")
        elif W:
            st.markdown(f"**🟡 À surveiller** ({len(W)}) : le prix revient sur la ligne rouge avec un RSI plus haut, "
                        "mais le 2e creux n'est pas encore confirmé.")
            for w in W[:12]:
                with st.container(border=True):
                    st.markdown(f"**{tv(w['crypto'])}** · prix {fp(w['prix'])} · ligne rouge {fp(w['support'])} · RSI {w['rsi']}")
                    st.markdown(f"👉 Entrer seulement si le creux tient et que l'oblique du RSI casse. Stop {fp(w['stop'])}. "
                                "Relance le scan dans quelques bougies.")
                    with st.expander("📈 Graphique"):
                        chart(w["df"], [(w["support"], "ligne rouge", "#dc2626"), (w["stop"], "stop", "#991b1b")], n=150,
                              title=TFN[S['tf']], key=f"ch_w_{w['crypto']}")
        X_ = S.get("sorties", [])
        if X_:
            st.markdown(f"**🔴 Sortir** ({len(X_)}) : " + ("l'EMA20 est sous l'EMA50 et une bougie vient de clôturer sous les deux, après un double signal."
                        if S.get("setup") == "double" else "l'EMA20 vient de repasser sous l'EMA50 après un signal EMA + nuage."))
            for x in X_:
                quand = "à l'instant" if x["age"] == 0 else f"il y a {x['age']} bougie(s)"
                st.markdown(f"• **{tv(x['crypto'])}** · sortie à {fp(x['sortie'])} ({quand}) · "
                            f"signal d'entrée à {fp(x['entrée'])} → **{x['résultat']:+.1f} %**")
        elif S.get("setup") in ("nuage", "double"):
            st.caption("🔴 Sortir : aucune crypto à vendre en ce moment (l'EMA20 n'a recroisé à la baisse sur aucun signal récent).")
        if S.get("erreurs"):
            st.caption(f"{len(S['erreurs'])} crypto(s) ignorée(s) (données incomplètes).")

    with st.container(border=True):
        st.markdown("**🧩 Candidats maintenant** (règles testées le 10/12)")
        st.caption("Les 10 combinaisons qui ont battu le hasard sur les deux périodes du test M5 (en résumé : crypto plus forte que BTC "
                   "+ funding négatif, ou positions futures qui se ferment). Liste les cryptos où une règle s'est allumée dans les 2 dernières "
                   "heures. Entrée au marché, vente limite à l'objectif, alarme au stop (tu n'as pas d'ordre stop), 24 h max. "
                   "Pas encore prouvé sur des données neuves : petite taille. Pas un conseil financier.")
        if st.button("🧩 Chercher les candidats", key="cl_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                st.session_state.res_cl = combos.live(100, lambda f, t: bar.progress(min(f, 1.0), t),      # testé sur le top 100
                                                      only=MY if st.session_state.get("m_n") == ML else None)
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.exception(e)
            bar.empty()
        CL_ = st.session_state.get("res_cl")
        if CL_ is not None:
            if len(CL_):
                st.dataframe(pd.DataFrame({"état": CL_["état"], "crypto": CL_.crypto,
                                           "allumée": CL_["allumée"].dt.tz_convert(TZ).dt.strftime("%H:%M"),
                                           "entrée": CL_["entrée"].map(fp), "objectif": CL_.objectif.map(fp), "stop": CL_.stop.map(fp),
                                           "prix": CL_.prix.map(fp), "vs BTC 24 h": CL_["vs BTC 24 h"].map("{:+.1f}".format),
                                           "règle": CL_["règle"]}), hide_index=True, width="stretch")
                if CL_.attrs.get("market_drop"):
                    st.caption(f"⚠️ Signal de marché : {CL_.attrs['market_drop']} cryptos écartées (allumées toutes à la même bougie parce "
                               "que BTC a bougé). Seules celles plus fortes que BTC restent. Elles forment un seul pari sur BTC : "
                               "n'en prends qu'une ou deux.")
            st.code(combos.live_text(CL_, fp), language=None)

# ======================= ANALYSE =======================
with tab2:
    st.markdown("### 📊 Analyse d'une crypto")
    sym = st.text_input("Crypto", value=st.session_state.get("last_sym", "STRK"), key="an_sym").strip().upper()
    if st.button("🔄 Analyser", type="primary", key="an_go", width="stretch") and sym:
        st.session_state.last_sym = sym
        with st.spinner(f"Analyse de {sym}…"):
            try:
                st.session_state.res_an = an.analyse(sym)
            except Exception as e:
                st.error(str(e)); st.session_state.res_an = None
    A = st.session_state.get("res_an")
    if A:
        st.markdown(f"#### {tv(A['crypto'])} · {fp(A['prix'])}")
        st.markdown(f"**{A['verdict']}**")
        why(A["pros"], A["cons"])
        for p in A["plans"]:
            st.markdown(f"{p['scénario']} : {p['ordre']} à **{fp(p['entrée'])}** · stop {fp(p['stop'])} "
                        f"({(p['stop'] / p['entrée'] - 1) * 100:.1f} %) · objectif {fp(p['objectif'])} "
                        f"({(p['objectif'] / p['entrée'] - 1) * 100:+.1f} %)")
        if A["proba"]:
            k24 = A["proba"][-1]; lab = [x for x in k24 if x != "horizon"][0]
            st.markdown(f"🎲 Sur 24 h : **{k24[lab]:.0f} %** de chances de toucher {lab.replace(' avant ', ' avant ')}")
        with st.expander("Détails"):
            pros_cons(A["pros"], A["cons"])
            st.dataframe(A["tableau"], hide_index=True, width="stretch")
            st.markdown("**Supports** : " + (" · ".join(fp(v) for v in A["supports"]) or "–"))
            st.markdown("**Résistances** : " + (" · ".join(fp(v) for v in A["résistances"]) or "–"))
            for p in A["plans"]: st.caption(f"{p['scénario']} : gain/risque {p['gain/risque']:.1f}")
            if A["proba"]:
                st.dataframe(pd.DataFrame(A["proba"]).set_index("horizon").round(0).astype(int).astype(str) + " %", width="stretch")
            pos_flat(A["pos"])
            mv = A["pos"].get("move")
            if mv:
                st.markdown("**🔍 Qui fait bouger le prix**")
                for x in mv["texte"]: st.markdown("• " + x)
            TL = A["pos"].get("timeline")
            if TL is not None and len(TL):
                st.markdown("**🕐 Heure par heure** (Binance + OKX · net = achats − ventes au marché)")
                fmt = {c: st.column_config.NumberColumn(c, format="%+.1f %%") for c in ("prix %", "OI %")}
                fmt.update({c: st.column_config.NumberColumn(c, format="%+.0f $") for c in ("net spot $", "net futures $")})
                fmt["prime KR %"] = st.column_config.NumberColumn("prime KR %", format="%+.2f %%")
                st.dataframe(TL.drop(columns="prix").iloc[::-1], width="stretch", column_config=fmt)
            if A.get("rel"):
                st.markdown("**💪 Force vs BTC** : " + " · ".join(f"{h} : {A['crypto']} {a:+.1f} % / BTC {b:+.1f} %" for h, (a, b) in A["rel"].items()))
            news_flat(A["news"], 10)
        with st.expander("📋 Texte à copier (tout le détail)"):
            st.code(an.text(A), language=None)
        with st.expander("📈 Graphique"):
            k = st.radio("Unité", list(A["T"]), index=list(A["T"]).index("H1") if "H1" in A["T"] else 0, horizontal=True)
            chart(A["T"][k], [(v, "support", "#16a34a") for v in A["supports"][:2]] + [(v, "résistance", "#dc2626") for v in A["résistances"][:2]], key="ch_an")

# ======================= SORTIE =======================
with tab3:
    st.markdown("### 🚪 Plan de sortie")
    c1, c2 = st.columns(2)
    s_sym = c1.text_input("Crypto", value=st.session_state.get("last_sym", "ALGO"), key="so_sym").strip().upper()
    s_entry = c2.number_input("Prix d'entrée", min_value=0.0, value=0.0, format="%.8f")
    c3, c4 = st.columns(2)
    s_stop = c3.number_input("Stop (0 = calculé)", min_value=0.0, value=0.0, format="%.8f")
    s_h = c4.number_input("Heures en position (0 = inconnu)", min_value=0, value=0)
    if st.button("🔄 Vérifier ma position", type="primary", key="so_go", width="stretch"):
        if not s_entry:
            st.warning("Indique ton prix d'entrée.")
        else:
            with st.spinner(f"Lecture de {s_sym}…"):
                try:
                    st.session_state.res_so = an.sortie(s_sym, s_entry, s_stop or None, s_h or None)
                except Exception as e:
                    st.error(str(e)); st.session_state.res_so = None
    O = st.session_state.get("res_so")
    if O:
        st.markdown(f"#### {tv(O['crypto'])} · {O['statut']}")
        kv([("Prix", fp(O["prix"]), f"{O['pnl %']:+.1f} %"), ("Stop", fp(O["stop"]), f"{(O['stop'] / O['entrée'] - 1) * 100:+.1f} %"),
            ("Objectif 1", fp(O["objectifs"][0]), f"{(O['objectifs'][0] / O['entrée'] - 1) * 100:+.1f} %")])
        for a in O["actions"]: st.markdown("👉 " + a)
        why(O["points positifs"], O["alertes"])
        with st.expander("Détails"):
            if np.isfinite(O["proba"]): st.markdown(f"🎲 Prochain objectif avant le stop dans les 24 h : **{O['proba']:.0f} %**")
            if O["alertes"]: st.markdown("**⚠️ Alertes** : " + " · ".join(O["alertes"]))
            if O["points positifs"]: st.markdown("**✅ Points positifs** : " + " · ".join(O["points positifs"]))
            pos_flat(O["pos"])
            news_flat(O["news"])
        with st.expander("📈 Graphique"):
            chart(O["T"]["H1"], [(O["entrée"], "entrée", "#2b6cff"), (O["stop"], "stop", "#dc2626")] +
                  [(v, f"objectif {i + 1}", "#16a34a") for i, v in enumerate(O["objectifs"][:2])], title="H1", key="ch_so")

# ======================= VÉRIFIER =======================
with tab4:
    st.markdown("### 🧪 Ton setup marche-t-il ?")
    st.caption("Rejoue ton setup sur l'historique (20 jours en M5, 30 en M15, 60 en H1, 180 en H4) et le compare à des entrées au hasard "
               "sur les mêmes cryptos, avec le même stop.")
    c1, c2 = st.columns(2)
    v_tf = c1.selectbox("Unité", ["5m", "15m", "1h", "4h"], index=0, format_func=TFN.get, key="v_tf")
    v_sel = c2.selectbox("Cryptos", [50, 100, 150, ML], index=1, key="v_n")
    v_n, v_only = (100, MY) if v_sel == ML else (v_sel, None)
    if v_only: st.caption(f"Tests sur ta liste seulement ({len(MY)} cryptos) : moins de signaux, donc des chiffres moins sûrs.")
    with st.container(border=True):
        st.markdown("**🎯 Les cryptos qui respectent le schéma**")
        st.caption("Choisit les cryptos où le setup choisi a gagné (au moins 5 signaux, résultat moyen positif, "
                   "frais compris) sur les 2/3 de l'historique, puis vérifie sur le dernier tiers, jamais regardé, si elles font "
                   "encore mieux que les autres. Historique : 30 j en M5, 90 j en M15, 180 j en H1, 540 j en H4.")
        sel_setup = st.radio("Setup à tester", ["double", "nuage", "croisement"], horizontal=True, key="sel_setup",
                             format_func={"double": "Double signal (sortie double)", "nuage": "EMA + nuage (sortie sous EMA50)", "croisement": "EMA serrées + croisement (sortie 2 temps)"}.get)
        if st.button("🎯 Trouver les cryptos qui marchent", key="sel_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                st.session_state.res_sel = monsetup.select_coins(v_n, v_tf, sel_setup, lambda f, t: bar.progress(min(f, 1.0), t), only=v_only)
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.exception(e)
            bar.empty()
        R = st.session_state.get("res_sel")
        if R and "verdict" in R:
            allr = {"aucun": R, **R.get("filtres", {})}
            rows_ = []
            for f, r in allr.items():
                if "contrôle_retenues" not in r: continue
                a, b = r["contrôle_retenues"], r["contrôle_autres"]
                rows_.append({"filtre": f, "v": r["verdict"][:1], "choisies R": round(a["R"], 2), "autres R": round(b["R"], 2),
                              "trades": a["cas"], "liste": len(r.get("liste", []))})
            dc = R["début_contrôle"].tz_convert(TZ).strftime("%d/%m") if R.get("début_contrôle") is not None else "?"
            st.markdown(f"Setup **{ {'double': 'Double signal', 'nuage': 'EMA + nuage', 'croisement': 'EMA serrées + croisement'}[R['setup']] }** · {TFN[R['tf']]} · "
                        f"contrôle depuis le {dc}, frais compris. Une ligne par filtre de tendance (seuls les signaux pris quand le filtre "
                        "était haussier comptent) :")
            st.dataframe(pd.DataFrame(rows_).set_index("filtre"), width="stretch")
            ok = [x for x in rows_ if x["v"] == "🟢"]
            best = max(ok, key=lambda x: x["choisies R"])["filtre"] if ok else "aucun"
            opts = [x["filtre"] for x in rows_]
            fsel = st.selectbox("Voir / utiliser la liste du filtre", opts, index=opts.index(best) if best in opts else 0, key="sel_f")
            r = allr[fsel]; a, b = r["contrôle_retenues"], r["contrôle_autres"]
            st.markdown(r["verdict"])
            kv([("Choisies", f"{a['R']:+.2f} R", f"{a['cryptos']} cryptos · {a['cas']} trades · {a['gagnants']:.0f} % gagnants"),
                ("Les autres", f"{b['R']:+.2f} R", f"{b['cryptos']} cryptos · {b['cas']} trades · {b['gagnants']:.0f} % gagnants")])
            L = r.get("liste", [])
            if L:
                st.markdown(f"**Liste pour le scan** ({len(L)}, choisie sur tout l'historique) : "
                            + ", ".join(f"{x['crypto']} ({x['R']:+.1f} R · {x['signaux']})" for x in L))
                if r["verdict"].startswith("🟢") or st.checkbox("Utiliser quand même cette liste", key="sel_force"):
                    if st.button("✅ Utiliser cette liste dans le scanner", key="sel_use", width="stretch"):
                        st.session_state.setdefault("retenues", {})[f"{R['setup']}|{R['tf']}"] = [x["crypto"] for x in L]
                        monsetup.save_list(r, f"{R['setup']}|{R['tf']}")
                        st.success(f"Le scanner {TFN[R['tf']]} (setup {R['setup']}) ne regardera que ces {len(L)} cryptos."
                                   + (f" Dans le scanner, mets aussi « Filtre tendance du token » sur **{fsel}**." if fsel not in ("aucun", "BTC haussier") else "")
                                   + (" N'entre que si BTC est au-dessus de sa moyenne 50 jours." if fsel == "BTC haussier" else ""))
            else:
                st.markdown("Aucune crypto ne remplit les conditions.")
            st.markdown("**📋 En texte** (icône de copie en haut à droite) :")
            st.code(monsetup.sel_text(R), language=None)
        elif R:
            st.markdown("Aucun signal trouvé sur l'historique.")
    with st.container(border=True):
        st.markdown("**🔬 Gagnants contre perdants**")
        st.caption("Prend tous les signaux du setup choisi et cherche ce qui distingue ceux qui partent de ceux qui échouent : "
                   "volume, volatilité, écart des EMA, heure, BTC, distance à la résistance… et, si tu coches « flux », ce que faisaient "
                   "les acheteurs spot, les futures (positions ouvertes, long/short, liquidations, funding) et la Corée au moment du signal. "
                   "Chaque critère est coupé en 3 groupes (bas / moyen / haut) sur la 1re moitié de l'historique, puis vérifié sur la 2e moitié. "
                   "🟢 = même groupe gagnant sur les deux moitiés et positif. Résultat en R, frais compris "
                   "(croisement : sortie en 2 temps ; double signal : sortie double).")
        f_tf = v_tf if v_tf in ("5m", "15m") else "15m"
        fc1, fc2 = st.columns(2)
        f_setup = fc1.radio("Setup", ["double", "croisement"], horizontal=True, key="f_setup",
                            format_func=lambda k: {"double": "Double signal", "croisement": "Croisement"}[k])
        f_flows = fc2.checkbox("Avec les flux (spot, futures, Corée) — plus lent", value=True, key="f_flows",
                               help="Télécharge l'historique horaire Gate (futures) et Upbit (Corée). Données arrêtées avant chaque signal : "
                                    "pas de triche. Si l'historique futures est court, seuls les signaux récents auront ces mesures.")
        if st.button(f"🔬 Chercher ce qui fait gagner ({TFN[f_tf]})", key="f_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                st.session_state.res_f = features.collect(v_n, f_tf, {"5m": 20, "15m": 60}[f_tf], lambda f, t: bar.progress(min(f, 1.0), t),
                                                          only=v_only, setup=f_setup, with_flows=f_flows)
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.exception(e)
            bar.empty()
        F_ = st.session_state.get("res_f")
        if F_ and len(F_["cas"]):
            T_ = features.analyse(F_["cas"])
            if len(T_):
                show = pd.DataFrame({"critère": T_["critère"], "v": T_["verdict"], "cas": T_["cas"],
                                     **{g: [f"{a_:+.2f} | {b_:+.2f}" for a_, b_ in zip(T_[f"{g} 1re"], T_[f"{g} 2e"])] for g in ("bas", "moyen", "haut")}})
                st.dataframe(show, hide_index=True, width="stretch")
            C_ = features.combos(F_["cas"])
            st.markdown("**Filtres combinés** (seuils fixés sur la 1re moitié, R moyen 1re | 2e moitié) :")
            st.dataframe(pd.DataFrame({"filtre": C_["filtre"], "R": [f"{a_:+.2f} | {b_:+.2f}" for a_, b_ in zip(C_["R 1re"], C_["R 2e"])],
                                       "cas": [f"{a_} | {b_}" for a_, b_ in zip(C_["n 1re"], C_["n 2e"])]}), hide_index=True, width="stretch")
            st.code(features.text(F_), language=None)
            ex_kind = st.radio("Exemples à regarder", ["ratés", "réussis"], horizontal=True, key="f_ex")
            for _, r in features.examples(F_["cas"], ex_kind).iterrows():
                with st.container(border=True):
                    st.markdown(f"**{tv(r['crypto'])}** · {r['date'].tz_convert(TZ):%d/%m à %H:%M} ({TFN[F_['tf']]}) · "
                                f"résultat **{r['R']:+.2f} R** · hausse max 4 h +{r['hausse max 4 h %']:.1f} % · baisse max 4 h {r['baisse max 4 h %']:.1f} %")
                    st.caption(f"Entrée {fp(r['entrée'])} · stop {fp(r['stop'])} ({-r['risque %']:.1f} %) · volume ×{r['volume x']:.1f} · "
                               f"BTC 4 h {r['BTC 4 h %']:+.1f} % · RSI {r['RSI']:.0f} · 1re résistance +{r['1re résistance %']:.1f} % · "
                               f"déjà monté +{r['déjà monté 4 h %']:.1f} % depuis le bas 4 h"
                               + "".join(f" · {lab_} {r[f_]:{fm_}} %" for f_, lab_, fm_ in (("spot net 1 h %", "spot net 1 h", "+.0f"),
                                         ("OI 4 h %", "OI 4 h", "+.1f"), ("prime KR %", "prime KR", "+.1f"), ("funding %", "funding", "+.3f"))
                                         if f_ in r and pd.notna(r[f_])))
                    ex_chart(r, F_["tf"], key=f"ex_{r['crypto']}_{r['date']:%m%d%H%M}")
        elif F_:
            st.markdown("Aucun signal sur l'historique.")
    with st.container(border=True):
        st.markdown("**🧩 Combinaisons de conditions**")
        st.caption("Teste toutes les combinaisons cohérentes (1, 2 ou 3 conditions) : force contre BTC, tendance, cassure, RSI, volume, "
                   "achats spot, funding, foule long/short, positions ouvertes, compression, double signal. Pour chaque entrée : "
                   "objectif +X % ou stop −X/2 % en 12 h (X adapté à chaque crypto), frais compris, en € pour 10 € risqués. "
                   "Les meilleures sont choisies sur les 60 % les plus anciens de l'historique puis vérifiées sur les 40 % récents, "
                   "jamais vus pendant le choix. Comparé à « entrer au hasard ». Stop large = stop d'au moins 2 % gardé 24 h : "
                   "les frais pèsent 4 fois moins qu'avec un stop serré. M5 : 30 jours, plusieurs minutes.")
        cb1, cb2, cb3, cb4 = st.columns(4)
        cb_tf = cb1.radio("Entrée", ["5m", "15m"], horizontal=True, key="cb_tf", format_func=lambda k: TFN[k])
        cb_stop = cb2.radio("Stop", ["large", "serré"], horizontal=True, key="cb_stop")
        cb_days = cb3.radio("Historique", {"5m": [20, 30], "15m": [30, 60]}[cb_tf], index=1, horizontal=True, key=f"cb_days_{cb_tf}",
                            format_func=lambda d: f"{d} j")
        cb_k = cb4.radio("Conditions max", [2, 3], index=1, horizontal=True, key="cb_k")
        if st.button("🧩 Tester toutes les combinaisons", key="cb_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                V_ = combos.collect(v_n, cb_days, lambda f, t: bar.progress(min(f, 1.0), t), only=v_only, tf=cb_tf, stop=cb_stop)
                bar.progress(1.0, "Test des combinaisons…")
                st.session_state.res_cb = (V_, combos.evaluate(V_, max_k=cb_k))
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.exception(e)
            bar.empty()
        CB_ = st.session_state.get("res_cb")
        if CB_:
            V_, E_ = CB_
            T_ = E_.get("both")
            if T_ is not None and len(T_):
                st.markdown("**✅ Battent le hasard sur les deux périodes**")
                st.dataframe(pd.DataFrame({"verdict": T_["verdict"], "combinaison": T_["combinaison"],
                                           "€ récent": [f"{a_:+.2f} ± {b_:.2f}" for a_, b_ in zip(T_["€ vérif"], T_["marge ±€"])],
                                           "hasard": T_["hasard vérif €"].map("{:+.2f}".format), "épisodes": T_["n vérif"],
                                           "objectif %": T_["objectif atteint %"].round(0)}), hide_index=True, width="stretch")
            elif len(E_["table"]):
                st.markdown("**✅ Aucune combinaison ne bat le hasard sur les deux périodes.**")
            st.code(combos.text(*CB_) + "\n\n" + combos.forward_text(combos.forward(V_)), language=None)
    with st.container(border=True):
        st.markdown("**📅 Test long des règles retenues**")
        st.caption("Rejoue SANS les re-choisir les 10 règles du 10/12 matin (v1) et les 4 candidates « plus fort que BTC 24 h » (v2) "
                   "sur jusqu'à un an de M5. Les règles ont été choisies sur 10/11 → 10/12 : tout ce qui est avant n'a jamais servi, "
                   "c'est le vrai test. Les règles avec OI ou long/short Gate ne sont pas testables (≈ 1 mois d'historique). "
                   "Long : garde l'écran allumé pendant le calcul (≈ 5 à 15 min).")
        lt1, lt2 = st.columns(2)
        lt_days = lt1.radio("Historique", [90, 180, 365], index=2, horizontal=True, key="lt_days", format_func=lambda d: f"{d} j")
        lt_n = lt2.radio("Cryptos", [30, 50, 100], index=1, horizontal=True, key="lt_n")
        if st.button("📅 Lancer le test long", key="lt_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                L_ = combos.longtest(lt_days, lt_n, lambda f, t: bar.progress(min(f, 1.0), t))
                st.session_state.res_lt = (L_, combos.longtest_table(L_) if L_ else pd.DataFrame())
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.exception(e)
            bar.empty()
        LT_ = st.session_state.get("res_lt")
        if LT_:
            L_, T_ = LT_
            if len(T_) and "€ avant" in T_:
                st.dataframe(pd.DataFrame({"verdict": T_["verdict"], "série": T_["série"], "règle": T_["règle"],
                                           "€ avant (jamais vu)": [f"{a_:+.2f} ± {b_:.2f}" if pd.notna(a_) else "–"
                                                                   for a_, b_ in zip(T_["€ avant"], T_["marge ±€"])],
                                           "hasard": T_["hasard avant €"].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "–"),
                                           "épisodes": T_["épisodes avant"]}), hide_index=True, width="stretch")
            st.code(combos.longtest_text(L_, T_), language=None)
    with st.container(border=True):
        st.markdown("**🧭 Zones H1/H4 + déclencheur**")
        st.caption("Rejoue les pumps suivis d'un retour sur le 0,5 – 0,618 (zones H1 et H4), avec deux entrées : ordre limite au 0,618 "
                   "(stop sous le 0,786) ou déclencheur EMA20 > EMA50 dans l'unité choisie (M5 : 20 j, M15 : 60 j). « hasard % » = la chance "
                   "de toucher le 0,382 avant le stop si le prix bougeait au hasard. Frais compris.")
        z_tf = v_tf if v_tf in ("5m", "15m") else "15m"
        if st.button(f"🧭 Tester les zones (déclencheur {TFN[z_tf]})", key="z_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                st.session_state.res_z = zones.backtest(v_n, z_tf, {"5m": 20, "15m": 60}[z_tf], lambda f, t: bar.progress(min(f, 1.0), t), only=v_only)
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.exception(e)
            bar.empty()
        Z_ = st.session_state.get("res_z")
        if Z_:
            T_ = zones.summary(Z_["cas"])
            if not len(T_): st.markdown("Aucune zone jouée sur l'historique.")
            else:
                st.markdown(f"{TFN[Z_['tf']]} · {Z_['days']} j · {Z_['n']} cryptos · trades au suivi complet seulement :")
                st.dataframe(T_[["zone", "entrée", "groupe", "cas", "0,382 avant stop %", "hasard %", "R 2 temps", "R 0,382", "R 0,236"]]
                             .rename(columns={"0,382 avant stop %": "0,382 %"}), hide_index=True, width="stretch")
                st.code(zones.text(Z_), language=None)
    if st.button("🧪 Lancer la vérification", type="primary", key="v_go", width="stretch"):
        bar = st.progress(0.0, "Démarrage…")
        try:
            st.session_state.res_v = monsetup.backtest(v_n, v_tf, {"5m": 20, "15m": 30, "1h": 60, "4h": 180}[v_tf], lambda f, t: bar.progress(min(f, 1.0), t), only=v_only)
        except Exception as e:
            st.error(f"Échec : {type(e).__name__} : {e}")
            st.exception(e)
        bar.empty()
    V = st.session_state.get("res_v")
    if V and "croisement" in V:
        lab = TFN[V["tf"]]
        for kind, name in (("double", "Double signal : croisement + clôture au-dessus des EMA (sortie : EMA20 < EMA50 + clôture dessous)"),
                           ("nuage", "EMA 50/100 + sortie du nuage (sortie sous EMA50)"), ("croisement", "EMA serrées + croisement (≤ 3 ATR)"), ("croisement serré", "Très serrées + croisement (≤ 2 ATR)"),
                           ("2e creux", "Entrée au 2e creux"), ("tardive", "Entrée tardive (EMA20)")):
            if kind not in V: continue
            sg, b = V[kind], V["hasard " + kind]
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.markdown(monsetup.verdict(sg, b))
                if sg and "R moyen 2 temps" in sg:
                    ex = {"en 2 temps": sg["R moyen 2 temps"], "tout au FVG": sg["R moyen FVG"], "tout à l'ancien sommet": sg["R moyen sommet"]}
                    if "R moyen EMA20" in sg and kind != "2e creux": ex["EMA20 sous EMA50"] = sg["R moyen EMA20"]
                    if "R moyen double" in sg and kind != "2e creux": ex["double sortie"] = sg["R moyen double"]
                    best = max(ex, key=ex.get); gap = ex[best] - sorted(ex.values())[-2]
                    st.markdown("🎯 Sorties, **frais compris** : " + " · ".join(f"{k} **{v:+.2f} R**" for k, v in ex.items())
                                + (f" → meilleure : **{best}**" if gap >= 0.15 else " → pas de vraie différence"))
                    if "durée EMA20 h" in sg: st.caption(f"Sortie quand l'EMA20 passe sous l'EMA50 : position gardée {sg['durée EMA20 h']:.0f} h en médiane."
                                                         + (f" Double sortie : {sg['durée double h']:.0f} h." if "durée double h" in sg else ""))
                if sg and "diag" in sg:
                    dg = sg["diag"]; BAISSE = "baisse d'abord %"
                    st.markdown(f"📏 **1re résistance** à **+{dg['dist R1 %']:.1f} %** pour un **stop à −{dg['dist stop %']:.1f} %** (médianes). "
                                f"Atteinte en 48 h : **{dg['R1 en 48 h %']:.0f} %** · avant le stop : **{dg['R1 avant stop %']:.0f} %**. "
                                f"Le prix descend d'abord de {abs(dg[BAISSE]):.1f} % et monte au mieux de +{dg['hausse max %']:.1f} %.")
                    t = sg["diag par ratio"].rename(columns={"cas": "cas", "r1_avant_stop": "atteinte %", "R_net": "R net"})
                    t.index.name = "gain/risque"; t["atteinte %"] = t["atteinte %"].round(0)
                    st.dataframe(t, width="stretch")
                F = []
                for sub, txt in (("", "aucun"), (" · BTC haussier", "BTC haussier"), (" · SMA50 4h", "SMA50 4h"), (" · SMA50 1j", "SMA50 1j"),
                                 (" · structure 4h", "structure 4h"), (" · tout haussier", "tout haussier"), (" · volume fort", "volume ≥ 2×")):
                    s2 = V.get(kind + sub)
                    if not s2: continue
                    hz = V.get("hasard " + kind + sub) or b
                    ok = s2.get("cas", 0) >= 15
                    F.append({"filtre": txt, "cas": s2["cas"], "1R %": round(s2["1R avant stop %"]) if ok else None,
                              "hasard %": round(hz["1R avant stop %"]) if ok and hz else None,
                              "R 2 temps": round(s2.get("R moyen 2 temps", np.nan), 2) if ok else None,
                              "R double": round(s2.get("R moyen double", np.nan), 2) if ok else None})
                if len(F) > 1:
                    st.markdown("🔎 **Filtres** (R par trade, frais compris : sortie en 2 temps / sortie double) :")
                    st.dataframe(pd.DataFrame(F).set_index("filtre"), width="stretch")
                if sg:
                    kv([("Cas", f"{sg['cas']}", f"{lab} · {V['days']} j"),
                        ("Stop touché", f"{sg['stop touché %']:.0f} %", f"hasard {b['stop touché %']:.0f} %"),
                        ("Moyenne à 24 h", f"{sg['moyenne à 24 h %']:+.1f} %", f"hasard {b['moyenne à 24 h %']:+.1f} %")])
        if len(V["cas"]) and "setup" in V["cas"]:
            pc = monsetup.per_coin(V["cas"])
            if len(pc):
                st.markdown("**Par crypto** (setup EMA serrées + croisement, sortie en 2 temps, frais compris) :")
                st.dataframe(pc, width="stretch")
        st.markdown("**📋 Tout le résultat en texte** : appuie sur l'icône de copie en haut à droite du cadre, puis colle-le-moi.")
        st.code(monsetup.summary_text(V), language=None)
        with st.expander("Détails"):
            st.caption("1R = gagner autant que le risque pris (distance entre l'entrée et le stop). Suivi 48 h. "
                       "Frais comptés : 0,2 % aller-retour. 1re sortie = 1re résistance (FVG ouvert ou ancien sommet, unité du scan ou celle "
                       "au-dessus) à au moins 1R et +1 %. En 2 temps : moitié à cette sortie, stop remonté à l'entrée, reste vendu "
                       "sous l'EMA20. "
                       "Les positions et l'actualité ne sont pas rejouées.")
            if len(V["cas"]):
                cas = V["cas"].sort_values("date", ascending=False).head(40).copy()
                cas["date"] = cas.date.dt.tz_convert(TZ).dt.strftime("%d/%m %H:%M")
                st.dataframe(cas[["setup", "crypto", "date", "risque %", "à 24 h %", "1R avant stop"]].round(1), hide_index=True, width="stretch")


# ======================= PERFORMANCES =======================
with tab5:
    st.markdown("### 🏆 Les plus fortes hausses")
    st.caption("Variation entre le prix actuel et le prix d'il y a 1 h, 4 h et 24 h (glissant, pas depuis minuit). "
               "Cryptos classées par volume 24 h sur Binance, sans stablecoins ni actions tokenisées.")
    c1, c2 = st.columns(2)
    p_n = c1.selectbox("Cryptos", [100, 200, ML], index=1, key="p_n", format_func=lambda v: v if v == ML else f"top {v}")
    p_k = c2.selectbox("Combien en afficher", [10, 20, 30, 50], index=1, key="p_k")
    if st.button("🔄 Classer", type="primary", key="p_go", width="stretch"):
        bar = st.progress(0.0, text="Lecture des prix…")
        try:
            st.session_state.res_p = perf.ranking(100 if p_n == ML else p_n, MY if p_n == ML else None,
                                                  progress=lambda i, n: bar.progress(i / n, text=f"Lecture des prix… {i}/{n}"))
        except Exception as e:
            st.error(str(e)); st.session_state.res_p = None
        bar.empty()
    P = st.session_state.get("res_p")
    if P:
        R, miss, src, t0 = P
        if not len(R):
            st.warning("Aucune donnée reçue.")
        else:
            age = (pd.Timestamp.now(tz="UTC") - t0).total_seconds() / 60
            st.markdown(f"<span class='small'>{len(R)} cryptos · {t0.tz_convert(TZ):%H:%M} · source {src}"
                        + (f" · il y a {age:.0f} min, relance pour mettre à jour" if age >= 5 else "") + "</span>", unsafe_allow_html=True)
            if miss: st.caption("Sans données : " + ", ".join(miss[:20]) + (" …" if len(miss) > 20 else ""))
            up = {k: (R[k] > 0).mean() * 100 for k in perf.WINDOWS}
            kv([(f"En hausse {k}", f"{v:.0f} %", f"{int((R[k] > 0).sum())}/{int(R[k].notna().sum())}") for k, v in up.items()])
            p_col = st.radio("Classer sur", list(perf.WINDOWS), index=1, horizontal=True, key="p_col")
            p_side = st.radio("Sens", ["🚀 Meilleures", "🔻 Pires"], horizontal=True, key="p_side")
            T = perf.top(R, p_col, p_k, worst=p_side.startswith("🔻"))
            show = T[["crypto", *perf.WINDOWS, "rang"]].copy()
            show["prix"] = T.prix.map(fp)
            pc = {k: st.column_config.NumberColumn(k, format="%+.1f %%") for k in perf.WINDOWS}
            show["crypto"] = "https://www.tradingview.com/chart/?symbol=BINANCE:" + show.crypto + "USDT"
            st.dataframe(show, width="stretch", column_config={
                "crypto": st.column_config.LinkColumn("crypto", display_text=r"BINANCE:(.*)USDT"),
                "rang": st.column_config.NumberColumn("rang volume", format="%d"), **pc})
            st.caption("Touche un nom pour ouvrir le graphique TradingView. Une crypto qui a déjà fait +20 % en 4 h a souvent "
                       "un stop lointain : regarde le graphique avant d'acheter. Pas un conseil financier.")
            with st.expander("📋 Texte à copier"):
                st.code(perf.text(R, p_col, p_k, t0), language=None)

    with st.container(border=True):
        st.markdown("**🔍 Qu'est-ce qui annonçait la hausse ?**")
        st.caption("Pour chaque crypto : la plus forte hausse des dernières 24 h (du plus bas au plus haut), les indicateurs qui se sont "
                   "allumés avant ou au début (et quelle part de la hausse il restait à faire à ce moment-là), ce qui a prévenu de la rechute, "
                   "et les flux (spot, futures, Corée) avant, au plus bas, après et au sommet. Le bilan dit quels signaux arrivent tôt "
                   "chez le plus de cryptos.")
        pc1, pc2 = st.columns([3, 1])
        pr_l = pc1.text_input("Cryptos", value=precurseurs.DEFAULT, key="pr_l")
        pr_tf = pc2.selectbox("Unité", ["5m", "15m"], index=0, format_func=TFN.get, key="pr_tf")
        pr_fl = st.checkbox("Avec les flux futures / Corée (plus lent)", value=True, key="pr_fl")
        if st.button("🔍 Chercher les signaux", key="pr_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                st.session_state.res_pr = precurseurs.run(data.parse_list(pr_l), pr_tf, pr_fl, lambda f, t: bar.progress(min(f, 1.0), t))
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.session_state.res_pr = None
            bar.empty()
        PR = st.session_state.get("res_pr")
        if PR:
            S_ = precurseurs.summary(PR)
            if len(S_):
                st.markdown("**Bilan** : signaux apparus tôt (avant le plus bas, ou avec au moins 75 % de la hausse encore à faire)")
                st.dataframe(S_.rename(columns={"tôt": "tôt (cryptos)", "présent": "présent (cryptos)"}), hide_index=True, width="stretch",
                             column_config={"hausse restante médiane %": st.column_config.NumberColumn(format="%.0f %%")})
            T_ = precurseurs.reliability_table(PR)
            if len(T_):
                st.markdown("**Fausses alertes** : après chaque allumage (sur ~3 jours), une vraie hausse a-t-elle suivi ? "
                            "« hasard » = même chose en entrant à n'importe quel moment.")
                st.dataframe(T_[["fiable ?", "signal", "allumé", "hausses", "réussite %", "hasard %"]], hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(format="%.0f %%") for c in ("réussite %", "hasard %")})
            for r in PR:
                if "erreur" in r: st.warning(f"{r['crypto']} : {r['erreur']}"); continue
                with st.expander(f"{r['crypto']} · {r['hausse %']:+.1f} % du {r['t bas'].tz_convert(TZ):%H:%M} au {r['t haut'].tz_convert(TZ):%H:%M}"
                                 f" · maintenant {r['depuis le sommet %']:+.1f} % sous le sommet"):
                    for lab, T_ in (("Signaux haussiers", r["signaux"]), ("Après le sommet", r["alertes"])):
                        if len(T_):
                            st.markdown(f"**{lab}**")
                            x_ = T_.copy(); x_["heure"] = x_.heure.dt.tz_convert(TZ).dt.strftime("%d/%m %H:%M"); x_["prix"] = x_.prix.map(fp)
                            st.dataframe(x_.round(1), hide_index=True, width="stretch")
                    if r["flux"] is not None and len(r["flux"]):
                        st.markdown("**Flux**")
                        st.dataframe(r["flux"][[c for c in precurseurs.FL_SHOW if c in r["flux"]]].round(3), width="stretch")
            st.code(precurseurs.text(PR), language=None)


# ======================= MARKET CAP =======================
with tab6:
    st.markdown("### 💰 Classement par market cap")
    st.caption("Les cryptos rangées par capitalisation (sans stablecoins ni tokens « emballés » comme WBTC ou stETH), "
               "avec la variation du prix sur 1 h, 4 h et 24 h glissantes.")
    c1, c2 = st.columns(2)
    mc_n = c1.selectbox("Cryptos", [100, 200], index=0, key="mc_n", format_func=lambda v: f"top {v}")
    mc_sort = c2.selectbox("Trier par", ["market cap", "1 h", "4 h", "24 h"], index=0, key="mc_sort")
    if st.button("🔄 Classer", type="primary", key="mc_go", width="stretch"):
        bar = st.progress(0.0, text="Market caps…")
        try:
            st.session_state.res_mc = perf.by_cap(mc_n, progress=lambda i, n: bar.progress(i / n, text=f"Variations… {i}/{n}"))
        except Exception as e:
            st.error(str(e)); st.session_state.res_mc = None
        bar.empty()
    if st.session_state.get("an_err"):
        st.error("Analyse impossible : " + st.session_state.pop("an_err"))
    MC = st.session_state.get("res_mc")
    if MC:
        M, src, t0 = MC
        age = (pd.Timestamp.now(tz="UTC") - t0).total_seconds() / 60
        st.markdown(f"<span class='small'>{len(M)} cryptos · {t0.tz_convert(TZ):%H:%M} · market cap {src}"
                    + (f" · il y a {age:.0f} min, relance pour mettre à jour" if age >= 5 else "") + "</span>", unsafe_allow_html=True)
        up = {k: (M[k] > 0).mean() * 100 for k in perf.WINDOWS}
        kv([(f"En hausse {k}", f"{v:.0f} %", f"{int((M[k] > 0).sum())}/{int(M[k].notna().sum())}") for k, v in up.items()])
        SO = perf.standouts(M)
        if len(SO):
            st.markdown(f"**🚀 Sortent du lot** ({len(SO)}) : hausse très au-dessus des autres cryptos sur la même durée")
            for _, r in SO.head(8).iterrows():
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"**{tv(r.crypto)}** · {r.durée} **{r.hausse:+.1f} %** (les autres : {r.médiane:+.1f} %)"
                            + (f" · aussi sur {r.aussi}" if r.aussi else "") + f" · #{r.rang}")
                c2.button("📊 Analyser", key=f"mc_an_{r.crypto}", on_click=_analyse_from, args=(r.crypto,), width="stretch")
        else:
            st.caption("🚀 Aucune crypto ne sort vraiment du lot en ce moment : elles bougent toutes à peu près pareil.")
        A2 = st.session_state.get("res_an")
        if A2 and st.session_state.get("an_from_mc") == A2.get("crypto"):
            with st.container(border=True):
                st.markdown(f"#### 📊 {tv(A2['crypto'])} · {fp(A2['prix'])} · {A2['verdict']}")
                why(A2["pros"], A2["cons"])
                for pl in A2["plans"]:
                    st.markdown(f"{pl['scénario']} : {pl['ordre']} à **{fp(pl['entrée'])}** · stop {fp(pl['stop'])} · objectif {fp(pl['objectif'])}")
                mv = A2["pos"].get("move")
                if mv: st.markdown("🔍 " + mv["texte"][-1] if len(mv["texte"]) > 1 else "🔍 " + mv["texte"][0])
                st.caption("Tout le détail est dans l'onglet 📊 Analyse.")
                with st.expander("📋 Texte à copier (tout le détail)"):
                    st.code(an.text(A2), language=None)
        V = M if mc_sort == "market cap" else M.sort_values(mc_sort, ascending=False, na_position="last")
        show = pd.DataFrame({"rang": V.rang, "crypto": "https://www.tradingview.com/chart/?symbol=" + V.crypto + "USDT",
                             "market cap": V["market cap $"] / 1e9, "1 h": V["1 h"], "4 h": V["4 h"], "24 h": V["24 h"]})
        pc = {k: st.column_config.NumberColumn(k, format="%+.1f %%") for k in perf.WINDOWS}
        st.dataframe(show, hide_index=True, width="stretch", height=min(35 * len(show) + 40, 900), column_config={
            "crypto": st.column_config.LinkColumn("crypto", display_text=r"symbol=(.*)USDT"),
            "rang": st.column_config.NumberColumn("#", format="%d"),
            "market cap": st.column_config.NumberColumn("market cap", format="%.2f Md$"), **pc})
        st.caption("Touche un nom pour ouvrir TradingView. « – » : crypto pas cotée sur Binance/OKX (pas de variation 4 h). Pas un conseil financier.")
        with st.expander("📋 Texte à copier"):
            st.code(perf.cap_text(V, t0), language=None)
