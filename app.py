"""Appli Streamlit : scanner combiné, analyse d'une crypto, plan de sortie. Données publiques, aucune clé."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib

import data, setups, lecture, positions, news, verify, monsetup, flows, perf, precurseurs, combos, macro, allumage, narratifs, pumps, etude, strategies, quotidien, rsidiv, crash
import analyse as an

# Streamlit garde les modules en mémoire entre deux mises à jour : on les recharge à chaque exécution
# pour que la page et le moteur soient toujours de la même version (évite un mélange ancien / nouveau code).
for _m in (data, setups, lecture, positions, news, verify, monsetup, flows, perf, precurseurs, macro, combos, allumage, narratifs, pumps, etude, strategies, quotidien, rsidiv, crash, an):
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

def _rd_chart(r, d, i, tf=15):
    """Schéma d'un trade du test RSI + divergence : bougies et RSI de la divergence (15 ou 30 min), avec signal, creux, achat, stop, objectif."""
    from plotly.subplots import make_subplots
    tz = rsidiv.TZ
    ts = rsidiv.exit_time(r)
    d = d.copy(); d.index = d.index.tz_convert(tz)
    pas = f"{tf} min"
    if len(d) > 480:                                       # trade long : bougies 1 h pour rester lisible
        ag = {"open": "first", "high": "max", "low": "min", "close": "last", "rsi": "last"}
        if "rsi1h" in d: ag["rsi1h"] = "last"
        d = d.resample("1h").agg(ag).dropna(subset=["close"]); pas = "1 h"
    T0, T1 = r.t.tz_convert(tz), ts.tz_convert(tz)
    c1, c2, sg = r.creux1.tz_convert(tz), r.creux2.tz_convert(tz), r.signal.tz_convert(tz)
    hi = d[(d.index >= T0) & (d.index <= T1)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d.open, high=d.high, low=d.low, close=d.close, name="prix",
                                 increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), row=1, col=1)
    fig.add_vrect(x0=sg - pd.Timedelta(hours=1), x1=sg, fillcolor="#ef5350", opacity=0.12, line_width=0, row="all", col=1)
    for y, col, dash, nm, at_ in ((r.E * 1.02, "#26a69a", "dash", "objectif +2 %", 0), (r.E, "#888", "dot", "achat", 1),
                                  (r.S, "#ef5350", "dash", "stop −5 %", 0)):
        fig.add_trace(go.Scatter(x=[T0, T1], y=[y, y], mode="lines+text", line=dict(color=col, dash=dash, width=1.5),
                                 text=[nm, ""] if at_ == 0 else ["", nm], textposition="top right" if at_ == 0 else "top left",
                                 textfont=dict(color=col, size=10), hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[c1, c2], y=[r.prix1, r.prix2], mode="lines+markers+text", text=["1", "2"],
                             textposition=["bottom left", "bottom right"], textfont=dict(size=12), line=dict(color="#ff9800", width=2),
                             marker=dict(size=10, color=["#2196f3", "#ff9800"])), row=1, col=1)
    fig.add_trace(go.Scatter(x=[T0], y=[r.E], mode="markers", marker=dict(symbol="triangle-up", size=14, color="#2e7d32")), row=1, col=1)
    fig.add_trace(go.Scatter(x=[T1], y=[r.S], mode="markers", marker=dict(symbol="x", size=13, color="#c62828")), row=1, col=1)
    if len(hi):
        fig.add_trace(go.Scatter(x=[hi.high.idxmax()], y=[hi.high.max()], mode="markers+text", text=[f"+{r.x2:.2f} %"],
                                 textposition="top center", marker=dict(symbol="diamond", size=9, color="#7e57c2")), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d.rsi, mode="lines", name=f"RSI {tf} min", line=dict(color="#7e57c2", width=1.3)), row=2, col=1)
    if "rsi1h" in d:                                       # RSI 1 h : marches d'escalier, valeur connue à la clôture de chaque heure
        fig.add_trace(go.Scatter(x=d.index, y=d.rsi1h, mode="lines", name="RSI 1 h", line=dict(color="#1565c0", width=2.2, shape="hv")),
                      row=2, col=1)
    fig.add_hline(y=30, line=dict(color="#999", dash="dot", width=1), row=2, col=1)
    fig.add_trace(go.Scatter(x=[c1, c2], y=[r.rsi1, r.rsi2], mode="lines+markers", line=dict(color="#ff9800", width=2),
                             marker=dict(size=9, color=["#2196f3", "#ff9800"])), row=2, col=1)
    fig.update_layout(height=470, showlegend=False, margin=dict(l=45, r=10, t=45, b=30), xaxis_rangeslider_visible=False,
                      title=dict(text=f"{i}. {r.crypto} · achat {T0:%d/%m/%y %H:%M}<br>stop touché {T1:%d/%m %H:%M} · bougies {pas}", font=dict(size=12)))
    fig.add_annotation(text=f"<span style='color:#7e57c2'>RSI {tf} min</span> · <span style='color:#1565c0'><b>RSI 1 h</b></span>",
                       xref="paper", yref="paper", x=0, y=0.29, showarrow=False, xanchor="left", font=dict(size=10))
    fig.update_yaxes(title_text="RSI", title_font=dict(size=10), range=[0, 100], row=2, col=1)
    fig.update_xaxes(tickformat="%d/%m %Hh", tickfont=dict(size=9))
    return fig


tab1, tab7, tab5, tab6, tab2, tab4 = st.tabs(["🔎 Scanner", "📡 Scan RSI", "📈 Marché", "💼 Stratégies", "📊 Analyse", "🧪 Vérifier"])

with tab7:
    st.markdown("**📡 Ma méthode : RSI 1 h sous 30 puis divergence haussière RSI 15 min**")
    st.caption("1) Une bougie 1 h clôture avec un RSI < 30. 2) Pendant que le RSI 1 h est encore sous 30 : creux 1 = clôture 15 min avec "
               "un RSI 15 min < 30 (plus basse que les 3 d'avant, la suivante pas plus basse). 3) Creux 2 de 30 min à 4 h après : clôture "
               "la plus basse depuis le creux 1, au plus +0,5 % au-dessus, RSI 15 min au moins 3 points plus haut, sans RSI 15 min > 50 "
               "entre les deux. 4) Achat à la clôture du creux 2, dans les 48 h après le signal 1 h. Heure de Paris.")
    st.info(f"🔥 **Règle grosse chute** (la seule qui a tenu sur 5 tests jamais vus : top 500, 2 périodes de 12 mois) : le signal "
            f"ci-dessus, ET à la clôture du creux 2 le prix est au moins {rsidiv.CHUTE} % sous son plus haut des 24 h. Achat au marché, "
            "stop −5 % (alarme TradingView puis vente au marché), **moitié vendue à +5 %, moitié à +10 %** (ordres limites). "
            "Environ +2 € pour 10 € risqués en moyenne dans les tests, mais fragile : **papier d'abord** (2 à 4 semaines), "
            "1 ou 2 positions à la fois au plus (un crash allume souvent 10 cryptos d'un coup : c'est un seul pari), et seulement "
            "des cryptos disponibles sur ta plateforme.")
    st.caption("⚠️ Sans grosse chute, le même signal perd après frais (testé sur 500 cryptos et 2 ans) : les autres lignes sont là "
               "pour information.")
    rs_mode = st.radio("Cryptos", [f"Top {rsidiv.TOP_N} (capitalisation, sans BTC ni ETH)", "Ma liste"], horizontal=True, key="rs_mode")
    rs_list = st.text_input("Ma liste", value=rsidiv.SCAN_DEFAULT, key="rs_list") if rs_mode == "Ma liste" else None
    if st.button("📡 Scanner maintenant", key="rs_go", width="stretch"):
        bar = st.progress(0.0, "Liste des cryptos…" + (f" (top {rsidiv.TOP_N} : 4 à 8 minutes)" if rs_list is None else ""))
        try:
            if rs_list is None:
                syms_, src_ = rsidiv.top()
            else:
                syms_, src_ = data.parse_list(rs_list), "ma liste"
            S_, M_ = rsidiv.scan(syms_, progress=lambda f, t: bar.progress(min(f, 1.0), t))
            st.session_state.res_rs = dict(S=S_, miss=M_, v=rsidiv.VERSION, src=src_, n=len(syms_),
                                           rang={s: i + 1 for i, s in enumerate(syms_)} if rs_list is None else {})
        except Exception as e:
            st.error(str(e)); st.session_state.res_rs = None
        bar.empty()
    RS = st.session_state.get("res_rs")
    if RS and RS.get("v") != rsidiv.VERSION:
        st.warning("⚠️ Scan fait avec une ancienne version : relance-le.")
    elif RS and len(RS["S"]):
        S_ = RS["S"]
        st.caption(f"{len(S_)} cryptos scannées sur {RS.get('n', len(S_))} ({RS.get('src', '')}) · dernière bougie 15 min clôturée à "
                   f"{S_.maj.max().tz_convert(rsidiv.TZ):%d/%m %H:%M} · relance le scan pour mettre à jour.")
        c20_ = S_.get("code20", pd.Series(9, index=S_.index))
        F_ = S_[(c20_ == 1) | ((c20_ <= 3) & (S_.get("chute", pd.Series(np.nan, index=S_.index)) <= -rsidiv.CHUTE))]
        F_ = F_.assign(code=F_.code20, état=F_["état20"], lim=F_.lim20, rsi_min=F_.rsi_min20).sort_values("code") if len(F_) else F_
        with st.container(border=True):
            st.markdown(f"**🔥 Règle grosse chute ({len(F_)})**")
            if not len(F_):
                st.caption(f"Aucune crypto en signal avec une chute d'au moins {rsidiv.CHUTE} % en 24 h pour l'instant.")
            for x in F_.itertuples():
                rg_ = RS.get("rang", {}).get(x.crypto, 0)
                if rg_ > rsidiv.TOP_OK:
                    st.caption(f"⚠️ {x.crypto} : rang {rg_} (petite crypto) : règle positive aussi au-delà du top {rsidiv.TOP_OK}, mais avec moins de "
                               "recul ; écart achat / vente souvent plus large et souvent absente des plateformes MiCA : vérifie avant d'acheter.")
                seuil = getattr(x, "haut24", np.nan) * (1 - rsidiv.CHUTE / 100)
                if x.code == 1:
                    st.markdown(f"🟢 **{x.crypto}** : acheter maintenant ≈ **{x.prix:.6g}** (chute 24 h {x.chute:+.0f} %) · stop −5 % = "
                                f"**{x.prix * 0.95:.6g}** · vendre la moitié à +5 % = **{x.prix * 1.05:.6g}** et l'autre moitié à "
                                f"+10 % = **{x.prix * 1.10:.6g}**  \n{x.état}")
                elif x.code == 2:
                    st.markdown(f"🟡 **{x.crypto}** (chute 24 h {x.chute:+.0f} %) : creux 1 formé. Alarme TradingView 15 min : clôture sous "
                                f"**{np.nanmin([x.lim, seuil]):.6g}** (sous {x.lim:.6g} pour la divergence et sous ≈ {seuil:.6g} pour garder "
                                f"−{rsidiv.CHUTE} % depuis le plus haut des 24 h), puis vérifier le RSI 15 min (≥ {x.rsi_min:.0f} au minimum)  \n{x.état}")
                else:
                    st.markdown(f"🟠 **{x.crypto}** (chute 24 h {x.chute:+.0f} %) : RSI 1 h sous 30, attendre la divergence 15 min  \n{x.état}")
        titres = {1: "🟢 À acheter maintenant", 2: "🟡 Creux 1 formé : attendre le creux 2", 3: "🟠 RSI 1 h sous 30 : attendre le creux 1",
                  4: "⚪ Proches du signal", 5: "Rien à signaler"}
        for code_, G in S_.groupby("code", sort=True):
            box = st.expander(f"{titres[code_]} ({len(G)})", expanded=code_ < 5)
            if code_ == 5:      # le reste : une ligne compacte, du plus proche au plus loin du signal
                box.markdown(" · ".join(f"{x.crypto} {x.rsi1h:.0f}" for x in G.itertuples()) + "  \n(crypto puis RSI 1 h)")
                continue
            for x in G.itertuples():
                tnd = ("moins de 200 j d'historique" if x.tend is None or x.tend != x.tend else
                       "au-dessus de sa moyenne 200 j" if x.tend else "sous sa moyenne 200 j")
                ch_ = getattr(x, "chute", np.nan)
                fire = ch_ == ch_ and ch_ <= -rsidiv.CHUTE
                box.markdown(f"**{x.crypto}** · prix {x.prix:.6g} · RSI 1 h {x.rsi1h:.1f} (en cours {x.rsi1h_live:.1f}) · "
                             f"RSI 15 min {x.rsi15:.0f} · {tnd} · chute 24 h {ch_:+.0f} %{' 🔥' if fire else ''}  \n{x.état}")
                if code_ == 1:
                    box.markdown(f"➜ Achat ≈ **{x.prix:.6g}** · stop −5 % = **{x.prix * 0.95:.6g}** (alarme TradingView puis vente au marché) · "
                                 f"objectif +1 % = {x.prix * 1.01:.6g} · +2 % = **{x.prix * 1.02:.6g}** (ordre limite)")
                elif code_ == 2:
                    box.markdown(f"➜ Alarme TradingView 15 min : clôture sous **{x.lim:.6g}**, puis vérifier le RSI 15 min "
                                 f"(≥ {x.rsi_min:.0f} au minimum, voir la condition du creux 1 concerné)")
    if RS and RS.get("v") == rsidiv.VERSION and RS["miss"]:
        with st.expander(f"Sans données ({len(RS['miss'])}) : pas cotées en USDT sur Binance, Gate ou OKX, ou moins de 10 jours"):
            st.caption(" · ".join(RS["miss"]))


# ======================= SCANNER =======================
with tab1:
    st.markdown("### 🔎 Candidats")
    MU_, MS_ = macro.upcoming_text(48)
    for m_ in MU_:
        st.warning(f"🏛️ Annonce US : {m_}. Gros mouvements possibles juste après : évite d'entrer dans l'heure qui précède.")
    if MS_:
        st.caption(f"🏛️ Calendrier des annonces US à mettre à jour ({', '.join(MS_)} : plus de date connue).")
    t1_, t2_ = st.columns(2)
    ML_ON = t1_.toggle("Seulement ma liste", value=False, key="m_my")
    NO_MEME = t2_.toggle("Écarter les meme coins", value=True, key="m_nomeme",
                         help="DOGE, PEPE, BANANAS31… (catégorie « meme » de CoinGecko + liste de secours).")
    with st.container(border=True):
        st.markdown("**🧩 Candidats maintenant**")
        st.caption("Les 2 règles validées sur un an de M5 jamais vu (test long du 10/12, top 50 par volume) : une crypto **plus forte que BTC sur 24 h** "
                   "(+5 points) qui fait une chute brutale en M5, **RSI < 35 avec volume ×3**, ou **RSI < 35 pendant que BTC baisse** "
                   "(−1 % sur 4 h). En haut, « à prendre » : signal de moins de 2 h encore valable ; en dessous, le suivi de tous les signaux des 24 dernières heures (un trade ouvert ne disparaît pas). Entrée au marché, vente limite "
                   "à l'objectif (+4 % mini), alarme au stop (−2 % mini), 24 h max. Objectif atteint ~ 1 fois sur 3 : beaucoup de petites "
                   "pertes, des gains 2 fois plus gros, même mise à chaque fois. Pas un conseil financier.")
        if st.button("🧩 Chercher les candidats", key="cl_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                st.session_state.res_cl = combos.live(combos.LIVE_TOP, lambda f, t: bar.progress(min(f, 1.0), t),   # validé sur le top 50
                                                      only=MY if ML_ON else None, no_memes=NO_MEME)
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.exception(e)
            bar.empty()
        CL_ = st.session_state.get("res_cl")
        if CL_ is not None:
            if len(CL_):
                st.dataframe(pd.DataFrame({"": np.where(CL_["à prendre"], "🟢 à prendre", "suivi"), "état": CL_["état"], "crypto": CL_.crypto,
                                           "allumée": CL_["allumée"].dt.tz_convert(TZ).dt.strftime("%d/%m %H:%M"),
                                           "entrée": CL_["entrée"].map(fp), "objectif": CL_.objectif.map(fp), "stop": CL_.stop.map(fp),
                                           "prix": CL_.prix.map(fp), "vs BTC 24 h": CL_["vs BTC 24 h"].map("{:+.1f}".format),
                                           "FVG": [f"⚠️ {f_} · passe ton tour" if f_ else "–" for f_ in CL_["FVG"]],
                                           "règle": CL_["règle"]}), hide_index=True, width="stretch")
                if CL_["FVG"].astype(bool).any():
                    st.caption("⚠️ FVG : l'objectif tombe dans un gros trou baissier pas encore comblé (5 min et/ou 15 min). Sur un an, "
                               "l'objectif y est atteint bien moins souvent (~28 % contre 34 %), et vendre sous le trou ne sauve pas le trade : passe ton tour.")
                if CL_.attrs.get("market_drop"):
                    st.caption(f"⚠️ Signal de marché : {CL_.attrs['market_drop']} cryptos écartées (allumées toutes à la même bougie parce "
                               "que BTC a bougé). Seules celles plus fortes que BTC restent. Elles forment un seul pari sur BTC : "
                               "n'en prends qu'une ou deux.")
            st.code(combos.live_text(CL_, fp), language=None)
            W_ = CL_.attrs.get("watch")
            if W_ is not None and len(W_):
                st.markdown("**👀 À surveiller : mets une alarme TradingView au prix indiqué**")
                st.caption("Déjà plus fortes que BTC sur 24 h (la base des 2 règles). Il manque le déclencheur : une chute qui pousse le RSI M5 "
                           "sous 35, avec volume ×3 ou BTC en baisse. Le prix d'alarme = chute d'un coup qui ferait passer le RSI sous 35 "
                           "(estimation : une chute en plusieurs bougies peut suffire plus tôt). Quand l'alarme sonne : relance 🧩 Chercher "
                           "les candidats et n'entre que si la crypto passe en 🟢 à prendre.")
                st.dataframe(pd.DataFrame({"": np.where(W_.note.str.startswith("prête"), "👀", "·"), "crypto": W_.crypto,
                                           "vs BTC 24 h": W_["vs BTC 24 h"].map(lambda v: f"{np.floor(v * 10) / 10:+.1f}"), "RSI M5": W_["RSI M5"].round(0),
                                           "prix": W_.prix.map(fp),
                                           "alarme sous": [fp(v) if np.isfinite(v) and c_ > 0 else "RSI déjà < 35"
                                                           for v, c_ in zip(W_["alerte RSI < 35"], W_["chute %"])],
                                           "chute": W_["chute %"].map(lambda v: f"−{v:.1f} %" if v > 0 else "–"),
                                           "note": W_.note}), hide_index=True, width="stretch")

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

# ======================= VÉRIFIER =======================
with tab4:
    st.markdown("### 🧪 Vérifier les règles")
    with st.container(border=True):
        st.markdown("**📅 Test long des règles retenues**")
        st.caption("Rejoue SANS les re-choisir les 2 règles retenues (🔎 Candidats), "
                   "sur jusqu'à un an de M5. Les règles ont été choisies sur 10/11 → 10/12 : tout ce qui est avant n'a jamais servi, "
                   "c'est le vrai test. "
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
            st.markdown("**🔎 Détail : effet d'annonce, méthode EMA, sorties, objectif dans un FVG, heure par heure, signaux simultanés**")
            st.code(combos.longtest_extra(L_), language=None)
    with st.container(border=True):
        st.markdown("**🚀 Test à part : allumage spot**")
        st.caption("INDÉPENDANT de tes 2 règles. Un gros achat spot arrive d'un coup, sans hausse avant : faut-il entrer tout de suite "
                   "pour profiter du levier et du rachat de shorts qui peuvent suivre ? Cherche tous les cas sur l'historique (bougies 1 h), "
                   "mesure la suite (montée max, meilleurs objectif / stop choisis sur l'ancien et vérifiés sur le récent) et compare selon "
                   "le contexte des futures au moment du signal (open interest, levier, funding, liquidations, comptes à découvert ; Gate). "
                   "Long : garde l'écran allumé (≈ 5 à 15 min).")
        ig1, ig2 = st.columns(2)
        ig_days = ig1.radio("Historique", [180, 365], index=1, horizontal=True, key="ig_days", format_func=lambda d: f"{d} j")
        ig_n = ig2.radio("Cryptos", [100, 200], index=1, horizontal=True, key="ig_n", format_func=lambda v: f"top {v}")
        if st.button("🚀 Lancer le test allumage spot", key="ig_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                st.session_state.res_ig = allumage.run(ig_days, ig_n, lambda f, t: bar.progress(min(f, 1.0), t))
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.exception(e)
            bar.empty()
        if st.session_state.get("res_ig"):
            st.code(allumage.text(st.session_state.res_ig), language=None)

# ======================= MARCHÉ (plus fortes hausses + market cap) =======================
with tab5:
    st.markdown("### 📈 Marché")
    mk_t1, mk_t2, mk_t3 = st.tabs(["🚀 Hausses", "🧭 Narratifs", "💥 Pumps"])
    with mk_t1:
        st.caption("Variation du prix sur 1 h, 4 h et 24 h glissantes. « Volume » : les cryptos les plus échangées sur Binance "
                   "(y compris des petites capitalisations qui bougent beaucoup). « Market cap » : les plus grosses capitalisations "
                   "(sans stablecoins ni tokens emballés comme WBTC).")
        c1, c2 = st.columns(2)
        mk_mode = c1.radio("Cryptos classées par", ["volume", "market cap"], horizontal=True, key="mk_mode")
        mk_n = c2.selectbox("Combien", [100, 200] + ([ML] if mk_mode == "volume" else []), index=0, key=f"mk_n_{mk_mode}",
                            format_func=lambda v: v if v == ML else f"top {v}")
        if st.button("🔄 Classer", type="primary", key="mk_go", width="stretch"):
            bar = st.progress(0.0, text="Lecture des prix…")
            prog = lambda i, n: bar.progress(i / n, text=f"Lecture des prix… {i}/{n}")
            try:
                if mk_mode == "volume":
                    R_, miss_, src_, t0_ = perf.ranking(100 if mk_n == ML else mk_n, MY if mk_n == ML else None, progress=prog)
                else:
                    (R_, src_, t0_), miss_ = perf.by_cap(mk_n, progress=prog), []
                st.session_state.res_mk = dict(mode=mk_mode, R=R_, miss=miss_, src=src_, t0=t0_)
                # 🔍 « Qu'est-ce qui annonçait la hausse ? » : prérempli avec les cryptos qui sortent du lot (les mêmes que la liste affichée)
                SO_ = perf.standouts(R_) if len(R_) else pd.DataFrame()
                if len(SO_):
                    st.session_state.pr_l = " ".join(dict.fromkeys(SO_.crypto.head(8)))
                    st.session_state.pr_auto = len(SO_.head(8))
                else:
                    st.session_state.pr_auto = 0       # rien ne sort du lot : la liste reste telle quelle
            except Exception as e:
                st.error(str(e)); st.session_state.res_mk = None
            bar.empty()
        if st.session_state.get("an_err"):
            st.error("Analyse impossible : " + st.session_state.pop("an_err"))
        MK = st.session_state.get("res_mk")
        if MK and not len(MK["R"]):
            st.warning("Aucune donnée reçue.")
        elif MK:
            M, t0 = MK["R"], MK["t0"]
            age = (pd.Timestamp.now(tz="UTC") - t0).total_seconds() / 60
            st.markdown(f"<span class='small'>{len(M)} cryptos · classées par {MK['mode']} · {t0.tz_convert(TZ):%H:%M} · source {MK['src']}"
                        + (f" · il y a {age:.0f} min, relance pour mettre à jour" if age >= 5 else "") + "</span>", unsafe_allow_html=True)
            if MK["miss"]: st.caption("Sans données : " + ", ".join(MK["miss"][:20]) + (" …" if len(MK["miss"]) > 20 else ""))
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
            c1, c2 = st.columns(2)
            mk_sort = c1.radio("Trier sur", ["rang", *perf.WINDOWS], index=2, horizontal=True, key="mk_sort")
            mk_side = c2.radio("Sens", ["🚀 Meilleures", "🔻 Pires"], horizontal=True, key="mk_side")
            V = M.sort_values("rang") if mk_sort == "rang" else M.sort_values(mk_sort, ascending=mk_side.startswith("🔻"), na_position="last")
            show = pd.DataFrame({"rang": V.rang, "crypto": "https://www.tradingview.com/chart/?symbol=" + V.crypto + "USDT",
                                 **{k: V[k] for k in perf.WINDOWS}})
            if "market cap $" in V: show["market cap"] = V["market cap $"] / 1e9
            if "prix" in V: show["prix"] = V.prix.map(lambda v: fp(v) if pd.notna(v) else "–")
            pc = {k: st.column_config.NumberColumn(k, format="%+.1f %%") for k in perf.WINDOWS}
            st.dataframe(show, hide_index=True, width="stretch", height=min(35 * len(show) + 40, 900), column_config={
                "crypto": st.column_config.LinkColumn("crypto", display_text=r"symbol=(.*)USDT"),
                "rang": st.column_config.NumberColumn("# " + ("volume" if MK["mode"] == "volume" else "cap"), format="%d"),
                "market cap": st.column_config.NumberColumn("market cap", format="%.2f Md$"), **pc})
            st.caption("Touche un nom pour ouvrir TradingView. « – » : pas de variation disponible. Une crypto qui a déjà fait +20 % en 4 h "
                       "a souvent un stop lointain : regarde le graphique avant d'acheter. Pas un conseil financier.")
            with st.expander("📋 Texte à copier"):
                st.code(perf.cap_text(V, t0) if MK["mode"] == "market cap" else perf.text(M, "4 h" if mk_sort == "rang" else mk_sort, 30, t0),
                        language=None)

        with st.container(border=True):
            st.markdown("**🔍 Qu'est-ce qui annonçait la hausse ?**")
            st.caption("Pour chaque crypto : la plus forte hausse des dernières 24 h (du plus bas au plus haut), sa CAUSE PROBABLE (qui a acheté au "
                       "départ, spot ou futures, levier, squeeze de shorts, Corée, actualité avant ou après), les indicateurs qui se sont "
                       "allumés avant ou au début (et quelle part de la hausse il restait à faire à ce moment-là), ce qui a prévenu de la rechute, "
                       "et les flux (spot, futures, Corée) avant, au plus bas, après et au sommet. Le bilan dit quels signaux arrivent tôt "
                       "chez le plus de cryptos.")
            pc1, pc2 = st.columns([3, 1])
            st.session_state.setdefault("pr_l", precurseurs.DEFAULT)
            pr_l = pc1.text_input("Cryptos", key="pr_l")
            pr_tf = pc2.selectbox("Unité", ["5m", "15m"], index=0, format_func=TFN.get, key="pr_tf")
            if st.session_state.get("pr_auto"):
                st.caption(f"🚀 Rempli automatiquement avec les {st.session_state.pr_auto} cryptos qui sortent du lot (au dernier 🔄 Classer). "
                           "Tu peux en ajouter ou en retirer.")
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
                        if r.get("cause"):
                            st.markdown("**🔎 " + r["cause"]["texte"][0] + "**")
                            for x_ in r["cause"]["texte"][1:]: st.markdown("- " + x_)
                        for lab, T_ in (("Signaux haussiers", r["signaux"]), ("Après le sommet", r["alertes"])):
                            if len(T_):
                                st.markdown(f"**{lab}**")
                                x_ = T_.copy(); x_["heure"] = x_.heure.dt.tz_convert(TZ).dt.strftime("%d/%m %H:%M"); x_["prix"] = x_.prix.map(fp)
                                st.dataframe(x_.round(1), hide_index=True, width="stretch")
                        if r["flux"] is not None and len(r["flux"]):
                            st.markdown("**Flux**")
                            st.dataframe(r["flux"][[c for c in precurseurs.FL_SHOW if c in r["flux"]]].round(3), width="stretch")
                st.code(precurseurs.text(PR), language=None)

    # ---------- 🧭 Narratifs : où va l'argent ? ----------
    with mk_t2:
        st.caption("Narratifs = catégories CoinGecko (IA, RWA, DeFi, Layer 2, memes…) d'au moins 300 M$. « 24 h » : évolution de la "
                   "capitalisation totale du narratif (les plus grosses cryptos pèsent le plus, regarde « en tête »). "
                   "Touche une ligne pour voir les cryptos qui attirent l'argent et celles qui ne sont pas encore parties.")
        if st.button("🔄 Charger les narratifs", type="primary", key="nr_go", width="stretch"):
            try:
                st.session_state.res_nr = narratifs.categories()
                st.session_state.nr_mem = {}
            except Exception as e:
                st.error(str(e)); st.session_state.res_nr = None
        NR = st.session_state.get("res_nr")
        if NR:
            N, t0n = NR
            c1, c2 = st.columns(2)
            nr_side = c1.radio("Sens", ["🚀 Montent", "🔻 Baissent"], horizontal=True, key="nr_side")
            nr_eco = c2.toggle("Masquer les écosystèmes (Solana, Base…)", value=True, key="nr_eco",
                               help="Un écosystème regroupe tout ce qui tourne sur une blockchain : ce n'est pas un thème.")
            V = N[~N["écosystème"]] if nr_eco else N
            V = V.sort_values("24 h", ascending=nr_side.startswith("🔻")).reset_index(drop=True)
            age = (pd.Timestamp.now(tz="UTC") - t0n).total_seconds() / 60
            up_n = int((V["24 h"] > 0).sum())
            st.markdown(f"<span class='small'>{len(V)} narratifs · {up_n} en hausse · {t0n.tz_convert(TZ):%H:%M} · source CoinGecko"
                        + (f" · il y a {age:.0f} min, recharge pour mettre à jour" if age >= 10 else "") + "</span>",
                        unsafe_allow_html=True)
            ev = st.dataframe(V[["narratif", "24 h", "market cap $", "volume $", "en tête"]].assign(
                                  **{"market cap $": V["market cap $"] / 1e9, "volume $": V["volume $"] / 1e9}),
                              hide_index=True, width="stretch", height=min(35 * len(V) + 40, 500), key=f"nr_tab_{nr_side}_{nr_eco}",
                              on_select="rerun", selection_mode="single-row", column_config={
                                  "24 h": st.column_config.NumberColumn("24 h", format="%+.1f %%"),
                                  "market cap $": st.column_config.NumberColumn("market cap", format="%.2f Md$"),
                                  "volume $": st.column_config.NumberColumn("volume 24 h", format="%.2f Md$")})
            rows_ = list(getattr(getattr(ev, "selection", None), "rows", []) or [])
            if rows_ and rows_[0] < len(V):
                st.session_state.nr_sel = V.id.iloc[rows_[0]]
            sel = st.session_state.get("nr_sel")
            if sel and sel in set(N.id):
                row = N[N.id == sel].iloc[0]
                mem = st.session_state.setdefault("nr_mem", {})
                if sel not in mem or (pd.Timestamp.now(tz="UTC") - mem[sel][1]).total_seconds() > 300:
                    try:
                        with st.spinner(f"Lecture de {row.narratif}…"):
                            mem[sel] = (narratifs.members(sel), pd.Timestamp.now(tz="UTC"))
                    except Exception as e:
                        st.error(str(e)); mem.pop(sel, None)
                if sel in mem:
                    S = narratifs.split(mem[sel][0])
                    with st.container(border=True):
                        st.markdown(f"#### 🧭 {row.narratif} · {row['24 h']:+.1f} % en 24 h")
                        if S["n"] >= 3:
                            kv([("Crypto typique 24 h", f"{S['med']:+.1f} %", "médiane"),
                                ("En hausse", f"{S['up']:.0f} %", f"sur {S['n']} cryptos échangées"),
                                ("Dernière heure", f"{S['med1']:+.1f} %", "médiane 1 h")])
                        cfg = {"crypto": st.column_config.LinkColumn("crypto", display_text=r"symbol=(.*)USDT"),
                               **{k: st.column_config.NumberColumn(k, format="%+.1f %%") for k in ("1 h", "24 h", "7 j")},
                               "rotation %": st.column_config.NumberColumn("volume / cap", format="%.0f %%",
                                                                           help="Part de la capitalisation échangée en 24 h : "
                                                                                "élevé = l'argent arrive (ou sort) en masse."),
                               "market cap": st.column_config.NumberColumn("market cap", format="%.2f M$")}

                        def show_(R):
                            D = pd.DataFrame({"crypto": "https://www.tradingview.com/chart/?symbol=" + R.crypto + "USDT",
                                              "1 h": R["1 h"], "24 h": R["24 h"], "7 j": R["7 j"],
                                              "rotation %": R["rotation %"], "market cap": R["market cap $"] / 1e6})
                            if "démarre" in R: D["démarre"] = R["démarre"].map({True: "🟢 oui", False: ""})
                            st.dataframe(D, hide_index=True, width="stretch", column_config=cfg)

                        st.markdown("**🚀 Attirent l'argent** : plus fortes hausses 24 h, au-dessus de la crypto typique du narratif")
                        if len(S["leaders"]): show_(S["leaders"])
                        else: st.caption("Aucune.")
                        st.markdown("**⏳ Pas encore parties** : moins de la moitié de la hausse du narratif, pas en chute (> −5 %), "
                                    "pas déjà parties cette semaine (7 j < +30 %). « 🟢 démarre » : bouge plus que les autres "
                                    "sur la dernière heure.")
                        if len(S["late"]): show_(S["late"])
                        else: st.caption("Aucune.")
                        st.caption(S["msg"] + " Prix CoinGecko (toutes plateformes), un peu différents de TradingView. "
                                   "Touche un nom pour ouvrir TradingView. Pas un conseil financier.")
                        if S["n"] >= 3:
                            with st.expander("📋 Texte à copier"):
                                st.code(narratifs.text(row.narratif, row["24 h"], S, mem[sel][1]), language=None)
            elif not sel:
                st.caption("👆 Touche un narratif dans le tableau.")

    # ---------- 💥 Pumps de l'année ----------
    with mk_t3:
        st.caption("Cryptos du top market cap qui ont fait plus de +X % en moins de 24 h sur les 12 derniers mois : du plus bas "
                   "d'une bougie 1 h au plus haut des 23 h suivantes (le bas toujours AVANT le haut). Un pump par période de 48 h ; "
                   "les 2 premiers jours de cotation sont ignorés. Bougies Binance (sinon OKX, Gate) : long, compte 2 à 5 minutes.")
        c1, c2 = st.columns(2)
        pp_thr = c1.selectbox("Hausse minimum en < 24 h", [100, 50, 200], index=0, key="pp_thr", format_func=lambda v: f"+{v} %")
        pp_n = c2.selectbox("Cryptos", [300, 200, 100], index=0, key="pp_n", format_func=lambda v: f"top {v} market cap")
        if st.button("💥 Chercher les pumps", type="primary", key="pp_go", width="stretch"):
            bar = st.progress(0.0, text="Lecture des bougies 1 h sur 12 mois…")
            try:
                E_, nread_, miss_, src_, SIG_ = pumps.scan(pp_n, 365, float(pp_thr),
                                                     progress=lambda i, n: bar.progress(i / n, text=f"Lecture des bougies… {i}/{n}"))
                st.session_state.res_pp = dict(E=E_, SIG=SIG_, nread=nread_, miss=miss_, thr=pp_thr, n=pp_n, t=pd.Timestamp.now(tz="UTC"))
            except Exception as e:
                st.error(str(e)); st.session_state.res_pp = None
            bar.empty()
        PP = st.session_state.get("res_pp")
        if PP:
            E = PP["E"]
            st.markdown(f"<span class='small'>{PP['nread']} cryptos lues sur {PP['n']} · {PP['t'].tz_convert(TZ):%d/%m %H:%M}"
                        + (f" · sans données : {', '.join(PP['miss'][:15])}{' …' if len(PP['miss']) > 15 else ''}" if PP["miss"] else "")
                        + "</span>", unsafe_allow_html=True)
            if not len(E):
                st.info(f"Aucune crypto n'a fait +{PP['thr']} % en moins de 24 h sur l'année.")
            else:
                B = pumps.best(E)
                kv([("Cryptos concernées", f"{len(B)}", f"sur {PP['nread']}"), ("Pumps au total", f"{len(E)}", "un par 48 h max"),
                    ("Rendu 7 j après", f"{B.après7j.median():+.0f} %", "médiane, depuis le sommet")])
                pc_ = {k: st.column_config.NumberColumn(k, format="%+.0f %%") for k in ("hausse", "7 j après", "aujourd'hui")}

                def pp_show(R, h=None):
                    D = pd.DataFrame({"crypto": "https://www.tradingview.com/chart/?symbol=" + R.crypto + "USDT",
                                      "début": R["début"].dt.tz_convert(TZ).dt.strftime("%d/%m/%y %H:%M"),
                                      "hausse": R.hausse, "durée h": R["durée"].round(0), "bas": R.bas.map(pumps.data_fp),
                                      "sommet": R.sommet.map(pumps.data_fp), "7 j après": R["après7j"], "aujourd'hui": R.maintenant,
                                      "pumps/an": R.pumps, "# cap": R.rang})
                    st.dataframe(D, hide_index=True, width="stretch", height=h, column_config={
                        "crypto": st.column_config.LinkColumn("crypto", display_text=r"symbol=(.*)USDT"), **pc_})

                st.markdown(f"**Le plus gros pump de chaque crypto** ({len(B)}) · « 7 j après » et « aujourd'hui » : prix comparé au sommet")
                pp_show(B, min(35 * len(B) + 40, 760))
                with st.expander(f"Tous les pumps ({len(E)})"):
                    pp_show(E.sort_values("début", ascending=False), min(35 * len(E) + 40, 600))
                with st.expander("📋 Texte à copier"):
                    st.code(pumps.text(E, 20, PP["thr"], PP["n"], PP["t"]), language=None)
                st.markdown("**🔬 Était-il possible d'entrer en cours de montée ?** Trois déclencheurs testés sur toute l'année, "
                            "pendant les pumps ET en dehors (faux départs compris)")
                st.caption(" · ".join(f"{k} = {v}" for k, v in pumps.TRIG.items()) + ". Sorties : "
                           + " · ".join(f"{k} = {v}" for k, v in pumps.EXITS.items()) + f". Frais {pumps.FEES} % inclus, € pour 10 € risqués.")
                ST = pumps.stats(PP["SIG"])
                if len(ST):
                    st.dataframe(ST.round(2), width="stretch", column_config={
                        **{k: st.column_config.NumberColumn(k, format="%.1f %%") for k in ("dans un pump", "+50 % en 24 h",
                                                                                         "gagnants suiveur %", "gagnants fixe %")},
                        **{k: st.column_config.NumberColumn(k, format="%+.2f €") for k in ("suiveur €", "fixe €")},
                        "signaux": st.column_config.NumberColumn("signaux", format="%d")})
                with st.expander("📋 Prémices et entrées : texte à copier (top 20)"):
                    st.code(pumps.study_text(E, PP["SIG"], 20), language=None)
                st.caption("Le top market cap est celui d'AUJOURD'HUI : une crypto qui a pumpé puis coulé hors du top n'apparaît pas. "
                           "Pas un conseil financier.")

        # ---------- 🔬 Étude complète des départs de hausse ----------
        st.markdown("---")
        st.markdown("**🔬 Étude complète : quels critères, visibles AVANT l'entrée, donnent un résultat positif ?**")
        st.caption("Tous les départs de hausse (bougie ≥ +x % avec volume ×y, selon l'unité choisie), pumps ou pas. Trois entrées comparées : au marché ~10 min "
                   f"après, ou ordre limite sur repli (mi-bougie, ouverture de la bougie) ; {etude.COST} % par ordre, stop, moitié vendue à +2× le risque puis stop suiveur. "
                   "Critères choisis sur la 1re moitié de la période, vérifiés sur la 2de. Long : 3 à 15 minutes (5 min = le plus long).")
        et_tf = st.radio("Unité de temps", list(etude.TFS), index=1, horizontal=True, key="et_tf",
                         format_func=lambda u: f"{u} · {etude.TFS[u][1]} jours · signal +{etude.TFS[u][2]:g} % et volume ×{etude.TFS[u][3]:g}")
        et_fl = st.toggle("Ajouter les flux (futures Gate, Corée Upbit, Hyperliquid) · 160 derniers jours, plus long", value=True, key="et_fl")
        if st.button("🔬 Lancer l'étude", key="et_go", width="stretch"):
            bar = st.progress(0.0, text=f"Lecture des bougies {et_tf} sur {etude.TFS[et_tf][1]} jours…")
            try:
                S_, nr_, miss_ = etude.run(int(st.session_state.get("pp_n", 300)), tf=et_tf, with_flows=et_fl,
                                           progress=lambda i, n: bar.progress(i / n, text=f"Lecture et calcul… {i}/{n} cryptos"))
                if not len(S_): raise RuntimeError("Aucun signal : données indisponibles.")
                bar.progress(1.0, text="Calcul des critères…")
                st.session_state.res_et = dict(S=S_, nr=nr_, miss=miss_, st={c: etude.study(S_, c) for c in etude.ENTRIES},
                                              stf=etude.study_flows(S_), tf=et_tf, fl=bool(et_fl), v=etude.VERSION)
            except Exception as e:
                st.error(str(e)); st.session_state.res_et = None
            bar.empty()
        ET = st.session_state.get("res_et")
        if ET and isinstance(ET.get("st"), dict):
            if ET.get("v") != etude.VERSION:
                st.warning("⚠️ Résultat calculé avec une ancienne version de l'étude : relance l'étude pour avoir les corrections.")
            elif (ET.get("tf"), ET.get("fl")) != (et_tf, bool(et_fl)):
                st.warning(f"⚠️ Résultat affiché = étude **{ET.get('tf')}** {'avec' if ET.get('fl') else 'sans'} flux. "
                           f"Pour l'étude **{et_tf}** {'avec' if et_fl else 'sans'} flux, clique « Lancer l'étude ».")
            kv([(f"{'Au marché' if c == 'res' else 'Repli 50 %' if c == 'r50' else 'Repli 100 %'} · B",
                 f"{ET['st'][c][0]['€ B'].iloc[0]:+.2f} €" if len(ET["st"][c][0]) else "–",
                 f"A {ET['st'][c][0]['€ A'].iloc[0]:+.2f} € · rempli {ET['S'][c].notna().mean() * 100:.0f} %" if len(ET["st"][c][0]) else "")
                for c in etude.ENTRIES])
            et_m = st.radio("Entrée", list(etude.ENTRIES), format_func=lambda c: etude.ENTRIES[c], key="et_m")
            b_, R_, K_ = ET["st"][et_m]
            if len(R_):
                st.markdown("**Meilleur groupe de chaque critère** (✅ = positif sur les deux périodes · ⭐ = positif même au bas de la marge d'erreur)")
                st.dataframe(pd.DataFrame({"": np.where(R_.solide, "⭐", np.where(R_.tient, "✅", "")),
                                           "critère": R_.critère.map(lambda f: etude.FEAT.get(f, (f,))[0]), "groupe": R_.groupe,
                                           "€ A": R_["€ A"], "signaux A": R_["n A"], "€ B": R_["€ B"], "± B": R_["marge B"], "signaux B": R_["n B"],
                                           "gagnants B": R_["gagnants % B"]}),
                             hide_index=True, width="stretch", column_config={
                                 "€ A": st.column_config.NumberColumn(format="%+.2f €"), "€ B": st.column_config.NumberColumn(format="%+.2f €"),
                                 "gagnants B": st.column_config.NumberColumn(format="%.0f %%")})
            with st.expander("📋 Texte à copier (étude complète)", expanded=True):
                st.code(etude.report(ET["S"], ET["st"], ET["nr"], ET.get("stf")), language=None)


# ======================= STRATÉGIES =======================
with tab6:
    st.markdown("**💼 Quatre stratégies pour faire grossir un capital, testées sur ~6 ans puis appliquées aujourd'hui**")
    st.caption("1. **Tendance de fond** (semaines à mois) : achat d'une clôture au plus haut de 50 jours si BTC est au-dessus de sa moyenne 200 j, "
               "vente quand la clôture passe sous le plus bas des 20 derniers jours. · 2. **Rotation hebdomadaire** : chaque lundi, les 5 cryptos "
               "les plus fortes sur 4 et 12 semaines, parts égales ; tout en liquide si BTC est sous sa moyenne 200 j. · 3. **Achat de panique** "
               "(quelques jours) : après une journée à −15 % avec gros volume, ordre limite 3 % plus bas ; revente à +12 %, stop clôture −15 %, "
               "5 jours max. · 4. **Rotation saison des altcoins** : la rotation, seulement si BTC > moyenne 200 j ET ETH/BTC > moyenne 100 j, parmi les 50 plus gros volumes cotés depuis ≥ 1 an. Bougies journalières, achat au comptant, 0,1 % par ordre. Long : 1 à 3 minutes.")
    c1, c2, c3 = st.columns(3)
    sg_risk = c1.selectbox("Risque par trade (stratégies 1 et 3)", [0.01, 0.02, 0.03], index=1, key="sg_risk",
                           format_func=lambda r: f"{r * 100:.0f} % du capital" + (" (prudent)" if r == 0.01 else " (offensif)" if r == 0.03 else ""))
    sg_cap = c2.number_input("Capital (€)", min_value=100.0, value=1000.0, step=100.0, key="sg_cap")
    sg_alloc = c3.selectbox("Répartition tendance / rotation / panique", list(strategies.ALLOCS), key="sg_alloc")
    if st.button("💼 Lancer le test et le plan du jour", key="sg_go", width="stretch"):
        bar = st.progress(0.0, text="Lecture des bougies journalières (~6 ans)…")
        try:
            P_, miss_ = strategies.load(progress=lambda i, n: bar.progress(i / n, text=f"Lecture… {i}/{n} cryptos"))
            bar.progress(1.0, text="Simulation des 4 stratégies…")
            st.session_state.res_sg = dict(P=P_, miss=miss_, R={}, v=strategies.VERSION)
        except Exception as e:
            st.error(str(e)); st.session_state.res_sg = None
        bar.empty()
    SG = st.session_state.get("res_sg")
    if SG and SG.get("v") != strategies.VERSION:
        st.warning("⚠️ Données chargées avec une ancienne version : relance le test.")
    elif SG:
        if sg_risk not in SG["R"]:
            with st.spinner("Simulation des 4 stratégies…"):
                SG["R"][sg_risk] = strategies.run_all(SG["P"], risk=sg_risk)
        R = dict(SG["R"][sg_risk], mix=strategies.mix(SG["R"][sg_risk], sg_alloc))
        kv([(strategies.NAMES[s] if s in strategies.NAMES else lab, f"x{R[s]['stats']['mult']:.2f}",
             f"pire baisse {R[s]['stats']['dd']:.0f} % · x5 en 6 mois {R[s]['stats']['x5']:.0f} % du temps")
            for s, lab in (("s1", ""), ("s2", ""), ("s3", ""), ("s4", ""), ("mix", f"Portefeuille {sg_alloc}"), ("btc", "BTC gardé"))])
        Q = pd.DataFrame({lab: R[s]["eq"] for s, lab in (("s1", "1. Tendance"), ("s2", "2. Rotation"), ("s3", "3. Panique"), ("s4", "4. Rotation saison alt"),
                                                           ("mix", sg_alloc), ("btc", "BTC gardé"))})
        fig = go.Figure([go.Scatter(x=Q.index, y=Q[c], name=c, mode="lines") for c in Q.columns])
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), yaxis_type="log", yaxis_title="$ (départ 1000, échelle log)",
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
        with st.expander("📋 Texte à copier (bilan + plan du jour)", expanded=True):
            st.code(strategies.report(R, sg_cap, SG["miss"], sg_alloc), language=None)

    # ---------- ⚡ Gain quotidien ----------
    st.markdown("---")
    st.markdown("**⚡ Gain quotidien : entrées sur niveaux, et quelle prise de bénéfices laisse le mieux courir les gains ?**")
    st.caption("Entrées : repli Fibonacci 0,618 d'une impulsion, retour dans un FVG 4 h, mèche sous le plus bas de la veille. "
               "10 sorties comparées : objectif fixe, extension 1,618, PDH / PWH / PMH, FVG 4 h baissier, stops suiveurs (ATR, rendre 23,6 / 38,2 / 50 % "
               "de la hausse), cassure de tendance 4 h, mixte. Bougies 1 h sur 1 ou 3 ans, 0,1 % par ordre ; choix sur la 1re moitié, vérification sur la 2de. "
               "Long : 3 à 10 minutes (3 ans : jusqu’à 30 minutes).")
    q1, q2 = st.columns(2)
    qd_risk = q1.selectbox("Risque par trade (capital de 1000 $, gains réinvestis)", [0.01, 0.02, 0.03], index=1, key="qd_risk",
                           format_func=lambda r: f"{r * 100:.0f} %")
    qd_days = q2.selectbox("Période", [365, 1095], key="qd_days",
                           format_func=lambda d: "1 an" if d == 365 else "3 ans (plusieurs phases de marché, ~3× plus long)")
    if st.button("⚡ Lancer l'étude gain quotidien", key="qd_go", width="stretch"):
        bar = st.progress(0.0, text=f"Lecture des bougies 1 h sur {qd_days // 365} an(s)…")
        try:
            S_, pend_, nr_, miss_ = quotidien.run(days=qd_days, progress=lambda i, n: bar.progress(i / n, text=f"Lecture et calcul… {i}/{n} cryptos"))
            if not len(S_): raise RuntimeError("Aucun trade : données indisponibles.")
            st.session_state.res_qd = dict(S=S_, pend=pend_, nr=nr_, miss=miss_, T=quotidien.table(S_), v=quotidien.VERSION)
        except Exception as e:
            st.error(str(e)); st.session_state.res_qd = None
        bar.empty()
    QD = st.session_state.get("res_qd")
    if QD and QD.get("v") != quotidien.VERSION:
        st.warning("⚠️ Résultat calculé avec une ancienne version : relance l'étude.")
    elif QD:
        bq = quotidien.best(QD["T"])
        if bq is not None:
            Pq = quotidien.portfolio(QD["S"], bq.entrée, bq.filtre, bq.sortie, qd_risk)
            if Pq is not None:
                kv([("Meilleur choix · B", f"{bq['m B']:+.2f} €", f"A {bq['m A']:+.2f} € pour 10 € risqués"),
                    ("1000 $ deviennent", f"{Pq['final']:,.0f} $".replace(",", " "), f"pire baisse {Pq['dd']:.0f} %"),
                    ("Moyenne par jour", f"{Pq['jour']:+.1f} $", f"≥ +10 $ : {Pq['j10']:.0f} % des jours")])
                st.bar_chart(Pq["D"].rename("$ par jour (gains clôturés)"), height=220)
        with st.expander("📋 Texte à copier (gain quotidien)", expanded=True):
            st.code(quotidien.report(QD["S"], QD["T"], QD["pend"], QD["nr"], qd_risk), language=None)

    # ---------- 📉 RSI 1 h < 30 + divergence 15 min ----------
    st.markdown("---")
    st.markdown("**📉 RSI 1 h sous 30 puis divergence haussière RSI en 15 min**")
    st.caption("Signal : clôture 1 h avec RSI < 30 ; dans les 48 h, divergence haussière en 15 min sur les clôtures (creux 1 avec RSI < 30 pendant que le RSI 1 h est encore sous 30, "
               "creux 2 dans les 4 h, plus bas ou au plus +0,5 %, RSI d'au moins 3 points plus haut, sans RSI > 50 entre les deux) → achat dès la clôture du creux 2. Stop −5 % ou sous le 2e creux, avec ou sans filtre moyenne 200 j, "
               "objectifs +2 / +3 / +4 / +5 % comparés, plus des objectifs courts (+1 à +3 %) avec stops −2 / −3 / −4 %, un stop suiveur (−1 %, remonté dès +0,5 %), l'achat à la cassure de la droite de tendance baissière du RSI 15 min (stop −5 % ou −3 %), "
               "la vente si la divergence échoue ou au bout de 12 / 24 / 48 h, et le contexte BTC (BTC et ETH ne sont pas tradées). "
               "1 an de bougies 15 min (les 12 derniers mois, ou les 12 d'avant en contrôle), 0,1 % par ordre ; choix sur la 1re moitié, vérification sur la 2de. Long : 2 à 5 minutes pour 15 cryptos, 10 à 20 minutes pour le top 100, 20 à 40 minutes pour le top 200.")
    rd_mode = st.radio("Cryptos (capitalisation, sans BTC ni ETH)", ["Top 100", "Top 200", "Top 300", "201 à 300", "301 à 500", "Ma liste"], index=1,
                       horizontal=True, key="rd_mode",
                       help="Plus de cryptos = plus de petites cryptos, qui chutent et rebondissent plus fort. Top 200 : 20 à 40 minutes, "
                            "top 300 : jusqu'à 1 heure. « 201 à 300 » : seulement les cryptos que le top 200 n'a pas vues (pour confirmer une règle). « 301 à 500 » : les cryptos que le scan surveille en plus, jamais testées (2 à 3 fois plus long que 201 à 300). "
                            "Garde l'écran allumé pendant le test.")
    rd_list = st.text_input("Ma liste", value=rsidiv.DEFAULT, key="rd_list") if rd_mode == "Ma liste" else None
    rd_tf = st.radio("Divergence en", ["15 min", "30 min"], horizontal=True, key="rd_tf",
                     help="Bougies où se lisent les 2 creux et le RSI de la divergence. Le RSI 1 h sous 30, les 48 h, le délai de 4 h "
                          "entre les creux (au moins 1 h en 30 min), le stop et les objectifs restent les mêmes ; le stop et les objectifs "
                          "sont toujours suivis en bougies 15 min.")
    rd_per = st.radio("Période", ["12 derniers mois", "12 mois d'avant (contrôle)"], horizontal=True, key="rd_per",
                      help="Contrôle : les 12 mois qui précèdent. Si tu as choisi tes cryptos d'après les résultats des 12 derniers mois, "
                           "c'est la seule période qui les juge honnêtement (elle n'a pas servi à les choisir).")
    if st.button("📉 Lancer le test RSI + divergence", key="rd_go", width="stretch"):
        bar = st.progress(0.0, text="Lecture des bougies 15 min…")
        try:
            dec_ = 365 if rd_per.startswith("12 mois d'avant") else 0
            if rd_list is not None: syms_ = data.parse_list(rd_list)
            elif rd_mode == "201 à 300": syms_ = rsidiv.top(300)[0][200:]
            elif rd_mode == "301 à 500": syms_ = rsidiv.top(500)[0][300:]
            else: syms_ = rsidiv.top(int(rd_mode.split()[1]))[0]
            tf_ = int(rd_tf.split()[0])
            T_, live_, miss_, hist_, ex_ = rsidiv.run(syms_, decal=dec_, tf=tf_,
                                                      progress=lambda i, n: bar.progress(i / n, text=f"Lecture et calcul… {i}/{n} cryptos"))
            st.session_state.res_rd = dict(T=T_, live=live_, miss=miss_, hist=hist_, ex=ex_, v=rsidiv.VERSION, decal=dec_, tf=tf_,
                                           univ=rd_mode if rd_list is None else "ma liste")
        except Exception as e:
            st.error(str(e)); st.session_state.res_rd = None
        bar.empty()
    RDs = st.session_state.get("res_rd")
    if RDs and RDs.get("v") != rsidiv.VERSION:
        st.warning("⚠️ Résultat calculé avec une ancienne version : relance le test.")
    elif RDs:
        tf_r = RDs.get("tf", 15)
        rep_ = ((f"Cryptos : {RDs['univ']}{' · divergence 30 min' if tf_r == 30 else ''}\n" if RDs.get("univ") else "")
                + ("🔁 PÉRIODE DE CONTRÔLE (les 12 mois d'avant)\n" if RDs.get("decal") else "")
                + rsidiv.report(RDs["T"], RDs["live"], RDs["miss"], RDs["hist"], tf_r))
        with st.expander("📋 Résumé à copier (verdict, contexte BTC, volume) : court, pour le téléphone", expanded=True):
            st.code(rsidiv.short(rep_), language=None)
        with st.expander("📋 Texte complet (RSI + divergence)", expanded=False):
            st.code(rep_, language=None)
        P_ = rsidiv.losers(RDs["T"])
        if len(P_) and RDs.get("ex"):
            with st.expander("📈 Schémas des 10 trades perdants tirés au hasard (stop −5 %, objectif +2 %)", expanded=False):
                st.caption(f"Haut : bougies {tf_r} min (heure de Paris). Bande rose = bougie 1 h dont le RSI clôture sous 30. "
                           f"🔵 1 = clôture du creux 1 (RSI {tf_r} min < 30) → 🟠 2 = clôture du creux 2 (plus bas ou au plus +0,5 %) = divergence ; ▲ vert = achat à la clôture du creux 2. "
                           "Lignes : objectif +2 % (vert), prix d'achat (gris), stop −5 % (rouge) ; ✖ = stop touché ; ◆ = plus haut avant le stop. "
                           f"Bas : RSI {tf_r} min (violet), avec le RSI qui monte du creux 1 au creux 2 (la divergence), et RSI 1 h (bleu épais, "
                           "valeur connue à la clôture de chaque heure).")
                for i_, r_ in enumerate(P_.itertuples(), 1):
                    if i_ in RDs["ex"]:
                        st.plotly_chart(_rd_chart(r_, RDs["ex"][i_], i_, tf_r), width="stretch", config={"displayModeBar": False}, key=f"rd_ex_{i_}")

    # ---------- 💥 Reprise après crash ----------
    st.markdown("---")
    st.markdown("**💥 Reprise après crash (divergence RSI 30 min puis cassure de la droite baissière du prix)**")
    st.caption(f"Crash = clôture 30 min au moins {crash.CHUTE} % sous le plus haut des 24 h. Pendant 4 jours : creux 1 = RSI 30 min le plus bas "
               "des 24 h après le crash (< 30), creux 2 = plus bas plus bas au moins 12 h après, avec un RSI au moins 5 points plus haut, "
               "puis achat quand une bougie 30 min clôture au-dessus de la droite des sommets descendants du prix. Stop sous le creux 2 "
               "(−2 à −8 %) ou −5 %, objectifs +5 %, +10 %, moitié / moitié, ou remontée de 25 / 50 % de la chute. 0,1 % par ordre. "
               "Durée : comme le test RSI (20 à 40 minutes pour 200 cryptos) ; garde l'écran allumé.")
    cr_mode = st.radio("Cryptos (capitalisation, sans BTC ni ETH)", ["Top 100", "Top 200", "Top 300", "201 à 300", "301 à 500", "Ma liste"],
                       index=4, horizontal=True, key="cr_mode")
    cr_list = st.text_input("Ma liste", value=rsidiv.DEFAULT, key="cr_list") if cr_mode == "Ma liste" else None
    cr_per = st.radio("Période", ["12 derniers mois", "12 mois d'avant (contrôle)"], horizontal=True, key="cr_per")
    if st.button("💥 Lancer le test reprise après crash", key="cr_go", width="stretch"):
        bar = st.progress(0.0, text="Liste des cryptos…")
        try:
            dec_ = 365 if cr_per.startswith("12 mois d'avant") else 0
            if cr_list is not None: syms_ = data.parse_list(cr_list)
            elif cr_mode == "201 à 300": syms_ = rsidiv.top(300)[0][200:]
            elif cr_mode == "301 à 500": syms_ = rsidiv.top(500)[0][300:]
            else: syms_ = rsidiv.top(int(cr_mode.split()[1]))[0]
            T_, E_, L_, M_, H_ = crash.run(syms_, decal=dec_, progress=lambda i, n: bar.progress(i / n, text=f"Lecture et calcul… {i}/{n} cryptos"))
            st.session_state.res_cr = dict(T=T_, E=E_, L=L_, M=M_, H=H_, v=crash.VERSION, decal=dec_,
                                           univ=cr_mode if cr_list is None else "ma liste")
        except Exception as e:
            st.error(str(e)); st.session_state.res_cr = None
        bar.empty()
    CRs = st.session_state.get("res_cr")
    if CRs and CRs.get("v") != crash.VERSION:
        st.warning("⚠️ Résultat calculé avec une ancienne version : relance le test.")
    elif CRs:
        rep_ = (f"Cryptos : {CRs['univ']}\n" + ("🔁 PÉRIODE DE CONTRÔLE (les 12 mois d'avant)\n" if CRs.get("decal") else "")
                + crash.report(CRs["T"], CRs["E"], CRs["L"], CRs["M"], CRs["H"]))
        with st.expander("📋 Résultat à copier (reprise après crash)", expanded=True):
            st.code(rep_, language=None)
