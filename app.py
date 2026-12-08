"""Appli Streamlit : scanner combiné, analyse d'une crypto, plan de sortie. Données publiques, aucune clé."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib

import data, setups, lecture, positions, news, scanner, verify
import analyse as an

# Streamlit garde les modules en mémoire entre deux mises à jour : on les recharge à chaque exécution
# pour que la page et le moteur soient toujours de la même version (évite un mélange ancien / nouveau code).
for _m in (data, setups, lecture, positions, news, scanner, verify, an):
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


def action_line(c):
    p, v = c["plan"], c["verdict"]
    if v.startswith("🔴"): return "👉 **Passer.**"
    if p.get("conseil"): return f"👉 Pas au prix actuel : **ordre limite à {fp(p['entrée max'])}**, stop {fp(p['stop'])}."
    if c["prio"] == 2:
        return f"👉 **Ordre stop d'achat à {fp(p['entrée'])}** (ne se déclenche que si le prix casse l'EMA200), stop {fp(p['stop'])}."
    verb = "Acheter" if v.startswith("🟢") else "Si ça se confirme : acheter"
    return f"👉 **{verb} au marché**, stop {fp(p['stop'])}, vendre la moitié à {fp(p['objectifs'][0])}."


tab1, tab2, tab3, tab4 = st.tabs(["🔎 Scanner", "📊 Analyse", "🚪 Sortie", "🧪 Vérifier"])

# ======================= SCANNER =======================
with tab1:
    st.markdown("### 🔎 Scanner combiné")
    st.caption("Compression EMA + divergence RSI, vérifiées par les positions et l'actualité. Pas un conseil financier.")
    with st.expander("⚙️ Réglages"):
        c1, c2, c3 = st.columns(3)
        top_n = c1.selectbox("Cryptos", [50, 100, 150, 250], index=2)
        ema_tf = c2.selectbox("EMA en", ["5m", "15m", "1h", "4h"], index=2, format_func={"5m": "M5", "15m": "M15", "1h": "H1", "4h": "H4"}.get)
        preset = c3.selectbox("Exigence", ["souple", "normal", "strict"], index=1)
    if st.button("🔄 Analyser maintenant", type="primary", key="scan", width="stretch"):
        bar = st.progress(0.0, "Démarrage…")
        try:
            st.session_state.res_scan = scanner.scan(top_n, ema_tf, preset, lambda f, t: bar.progress(min(f, 1.0), t))
        except Exception as e:
            st.error(f"Échec du scan : {type(e).__name__} : {e}")
            st.exception(e)
        bar.empty()
    S = st.session_state.get("res_scan")
    if S:
        st.markdown(f"<p class='small'>Scan du {S['heure']:%d/%m à %H:%M} · {S['n']} cryptos · {S['durée']:.0f} s · "
                    f"BTC {S['btc24']:+.1f} % sur 24 h</p>", unsafe_allow_html=True)
        if not S["detail"]:
            st.info("Aucun setup en ce moment. C'est une réponse : pas de trade.")
        else:
            st.markdown("**En bref**")
            st.markdown("<br>".join(f"{c['verdict'][0]} **{c['crypto']}** · {c['setup'][2:]}" for c in S["detail"]), unsafe_allow_html=True)
        for c in S["detail"]:
            p = c["plan"]
            with st.container(border=True):
                st.markdown(f"#### {tv(c['crypto'])} · {c['verdict']}")
                st.caption(f"{c['setup']} · prix {fp(c['prix'])}")
                kv([("Entrée", fp(p["entrée"]), ""), ("Stop", fp(p["stop"]), f"{p['risque %']:.1f} %"),
                    ("Objectif 1", fp(p["objectifs"][0]), f"{p['gain 1 %']:+.1f} %")])
                st.markdown(action_line(c))
                why(c["pros"], c["cons"])
                with st.expander("Détails"):
                    extra = [f"gain/risque {p['gain/risque']:.1f}"]
                    if len(p["objectifs"]) > 1: extra.append(f"objectif 2 {fp(p['objectifs'][1])}")
                    if p.get("proba objectif 1") is not None and np.isfinite(p["proba objectif 1"]):
                        extra.append(f"objectif 1 avant le stop : {p['proba objectif 1']:.0f} % (24 h)")
                    if p.get("sortie au temps") is not None: extra.append(f"sortie au temps le {p['sortie au temps'].tz_convert(TZ):%d/%m à %H:%M}")
                    st.markdown(" · ".join(extra))
                    pros_cons(c["pros"], c["cons"])
                    pos_flat(c["pos"])
                    news_flat(c.get("news"))
                    df = c["m15"] if c["prio"] == 1 else c["dfe"]
                    chart(df, [(p["entrée"], "entrée", "#2b6cff"), (p["stop"], "stop", "#dc2626"), (p["objectifs"][0], "objectif 1", "#16a34a")],
                          title="M15" if c["prio"] == 1 else {"5m": "M5", "15m": "M15", "1h": "H1", "4h": "H4"}[S["ema_tf"]], key=f"ch_scan_{c['crypto']}")
        if S.get("erreurs"):
            st.caption(f"⚠️ {len(S['erreurs'])} crypto(s) ignorée(s) car leurs données posaient problème : " + " · ".join(S["erreurs"][:3]))
        if any(c["prio"] != 1 for c in S["detail"]):
            st.caption("La compression EMA n'est pas encore validée sur l'historique : elle demande un argument de plus pour passer 🟢.")
        with st.expander("Le reste du marché"):
            if S["autres"]:
                st.markdown("**Autres setups** : " + ", ".join(f"{c['crypto']} ({c['setup'][2:]})" for c in S["autres"]))
            if S["near"]:
                st.markdown("**🟡 Compression presque formée** : " + ", ".join(x["crypto"] for x in S["near"][:15]))
            if S["invalid"]:
                st.markdown("**❌ Divergences déjà invalidées** : " + ", ".join(f"{x['crypto']} (sous {fp(x['invalidation'])})" for x in S["invalid"][:15]))
            if S["div_other"]:
                st.markdown("**⚪ Divergences écartées** (chute < 15 %) : " + ", ".join(x["crypto"] for x in S["div_other"][:25]))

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
            news_flat(A["news"], 10)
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
    st.markdown("### 🧪 La compression EMA marche-t-elle ?")
    st.caption("Rejoue toutes les cassures de compression des 30 derniers jours (10 en M5) et compare à des entrées au hasard "
               "sur les mêmes cryptos, avec le même stop.")
    c1, c2, c3 = st.columns(3)
    v_tf = c1.selectbox("Unité", ["5m", "15m", "1h", "4h"], index=2, format_func={"5m": "M5", "15m": "M15", "1h": "H1", "4h": "H4"}.get, key="v_tf")
    v_n = c2.selectbox("Cryptos", [50, 100, 150], index=1, key="v_n")
    v_p = c3.selectbox("Exigence", ["souple", "normal", "strict"], index=1, key="v_p")
    if st.button("🧪 Lancer la vérification", type="primary", key="v_go", width="stretch"):
        bar = st.progress(0.0, "Démarrage…")
        try:
            st.session_state.res_v = verify.backtest(v_n, v_tf, v_p, 10 if v_tf == "5m" else 30, lambda f, t: bar.progress(min(f, 1.0), t))
        except Exception as e:
            st.error(f"Échec : {type(e).__name__} : {e}")
            st.exception(e)
        bar.empty()
    V = st.session_state.get("res_v")
    if V:
        s, b = V["signal"], V["hasard"]
        lab = {"5m": "M5", "15m": "M15", "1h": "H1", "4h": "H4"}[V["tf"]]
        st.markdown(f"**{verify.conclusion(V)}**")
        if s:
            kv([("Cassures", f"{s['cas']}", f"{lab} · {V['preset']} · {V['days']} j"),
                ("1R avant stop", f"{s['1R avant stop %']:.0f} %", f"hasard {b['1R avant stop %']:.0f} % · ±{verify.marge(V):.0f}"),
                ("Moyenne à 24 h", f"{s['moyenne à 24 h %']:+.1f} %", f"hasard {b['moyenne à 24 h %']:+.1f} %")])
            with st.expander("Détails"):
                tab = pd.DataFrame({"cassures": s, "au hasard": b}).drop(index="cas")
                st.dataframe(tab.round(1), width="stretch")
                st.caption("1R = gagner autant que le risque pris (distance au stop). Suivi 48 h. Limites : l'entrée est prise à la "
                           "première bougie de cassure (en direct, le scanner peut la signaler un peu plus tard), et ni les positions "
                           "ni l'actualité ne sont rejouées.")
                cas = V["cas"].sort_values("date", ascending=False).head(40).copy()
                cas["date"] = cas.date.dt.tz_convert(TZ).dt.strftime("%d/%m %H:%M")
                st.dataframe(cas[["crypto", "date", "risque %", "gain max avant stop %", "à 24 h %", "1R avant stop"]].round(1),
                             hide_index=True, width="stretch")
