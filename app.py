"""Appli Streamlit : scanner combiné, analyse d'une crypto, plan de sortie. Données publiques, aucune clé."""
import numpy as np
import pandas as pd
import streamlit as st

import importlib

import data, setups, lecture, monsetup, flows, perf, precurseurs, combos, macro, narratifs, pumps, etude, rsidiv, rsi30, liqmap

# Streamlit garde les modules en mémoire entre deux mises à jour : on les recharge à chaque exécution
# pour que la page et le moteur soient toujours de la même version (évite un mélange ancien / nouveau code).
for _m in (data, setups, lecture, monsetup, flows, perf, precurseurs, macro, combos, narratifs, pumps, etude, rsidiv, rsi30, liqmap):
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


def kv(items):
    """Petits blocs chiffrés côte à côte (lisibles sur téléphone)."""
    cells = "".join(f"<div><span>{k}</span><b>{v}</b><span>{sub}</span></div>" for k, v, sub in items)
    st.markdown(f"<div class='kv'>{cells}</div>", unsafe_allow_html=True)


MY_DEFAULT = "NEAR, UNI, BCH, QNT, SOL, TAO, PLUME, ARB, AERO, ZEC"
with st.expander(f"📋 Ma liste de cryptos ({len(data.parse_list(st.session_state.get('my_list', MY_DEFAULT)))})"):
    st.text_input("Sépare par des virgules", value=MY_DEFAULT, key="my_list",
                  help="Utilisée quand tu choisis « ma liste » dans Cryptos (scanner et vérifications).")
    MY = data.parse_list(st.session_state.get("my_list", MY_DEFAULT))
    st.caption(" · ".join(MY))
MY = data.parse_list(st.session_state.get("my_list", MY_DEFAULT))
ML = "ma liste"


tab1, tab7, tab8, tab9, tab5, tab6 = st.tabs(["🔎 Scanner", "📡 Scan RSI", "📉 RSI < 30", "⚖️ Longs / Shorts", "📈 Marché", "💼 Stratégies"])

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
    st.caption("Seuls les signaux 🔥 sont affichés : sans grosse chute, le même signal perd après frais (testé sur 500 cryptos et 2 ans).")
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
    if RS and RS.get("v") == rsidiv.VERSION and RS["miss"]:
        with st.expander(f"Sans données ({len(RS['miss'])}) : pas cotées en USDT sur Binance, Gate ou OKX, ou moins de 10 jours"):
            st.caption(" · ".join(RS["miss"]))


# ======================= RSI < 30 (1 h, 15 min, 5 min) =======================
with tab8:
    st.markdown("**📉 Cryptos avec un RSI sous 30**")
    st.caption("RSI 14 sur la dernière bougie clôturée, en 1 h, 15 min et 5 min. Tu choisis le pas de temps filtré ; les 2 autres "
               "RSI sont affichés à côté. Pour info seulement : un RSI sous 30 seul n'est pas un signal d'achat testé (le seul "
               "signal qui a tenu est le 🔥 de l'onglet Scan RSI).")
    r3_mode = st.radio("Cryptos", [f"Top {rsi30.TOP} (capitalisation, sans BTC ni ETH)", "Ma liste"], horizontal=True, key="r3_mode")
    r3_list = st.text_input("Ma liste", value=rsidiv.SCAN_DEFAULT, key="r3_list") if r3_mode == "Ma liste" else None
    if st.button("📉 Lire les RSI", key="r3_go", width="stretch"):
        bar = st.progress(0.0, "Liste des cryptos…" + (" (top 200 : 2 à 4 minutes)" if r3_list is None else ""))
        try:
            syms_, src_ = rsidiv.top(rsi30.TOP) if r3_list is None else (data.parse_list(r3_list), "ma liste")
            T_, M_ = rsi30.scan(syms_, progress=lambda f, t: bar.progress(min(f, 1.0), t))
            st.session_state.res_r3 = dict(T=T_, miss=M_, src=src_, n=len(syms_), t=pd.Timestamp.now(tz=TZ),
                                           rang={s: i + 1 for i, s in enumerate(syms_)} if r3_list is None else {})
        except Exception as e:
            st.error(str(e)); st.session_state.res_r3 = None
        bar.empty()
    R3 = st.session_state.get("res_r3")
    if R3 and len(R3["T"]):
        tf_ = st.radio("RSI sous 30 en", list(rsi30.TFS), horizontal=True, key="r3_tf")
        Q_ = rsi30.under(R3["T"], tf_)
        st.caption(f"{len(R3['T'])} cryptos lues sur {R3['n']} ({R3['src']}) à {R3['t']:%d/%m %H:%M} · relance pour mettre à jour"
                   + (" · en 1 h : heure clôturée ou heure en cours (pas finie, peut remonter)" if tf_ == "1 h" else ""))
        st.markdown(f"**RSI {tf_} sous 30 : {len(Q_)} crypto{'s' if len(Q_) > 1 else ''}**")
        if len(Q_):
            order_ = [tf_] + [k for k in rsi30.TFS if k != tf_]
            tab_ = {"crypto": Q_.crypto}
            if R3["rang"]: tab_["rang"] = Q_.crypto.map(R3["rang"]).map(lambda v: f"{v:.0f}" if np.isfinite(v) else "–")
            for k in order_:
                tab_[f"RSI {k}"] = Q_[k].round(1)
                if k == "1 h": tab_["RSI 1 h en cours"] = Q_["1 h en cours"].round(1)
            tab_["chute 24 h"] = Q_["chute 24 h"].map(lambda v: f"{v:+.0f} %" if np.isfinite(v) else "–")
            tab_["prix"] = Q_.prix.map(lambda v: fp(v) if np.isfinite(v) else "–")
            st.dataframe(pd.DataFrame(tab_), hide_index=True, width="stretch")
        else:
            st.caption(f"Aucune crypto avec un RSI {tf_} sous 30 en ce moment.")
    elif R3:
        st.warning("Aucune crypto lue : réessaie dans une minute.")
    if R3 and R3["miss"]:
        with st.expander(f"Sans données ({len(R3['miss'])})"):
            st.caption(" · ".join(R3["miss"]))


# ======================= LONGS / SHORTS (positions estimées par prix) =======================
def _usd(v):
    v = abs(v)
    return f"{v / 1e9:.2f} Md$" if v >= 1e9 else f"{v / 1e6:.1f} M$" if v >= 1e6 else f"{v / 1e3:.0f} k$" if v >= 1e3 else f"{v:.0f} $"


@st.cache_data(ttl=600, show_spinner="Lecture de l'historique…")
def _hl_hist():
    return liqmap.history()


with tab9:
    st.markdown("**⚖️ Où sont les longs et les shorts (Hyperliquid)**")
    st.caption(f"VRAIES positions perp Hyperliquid des {liqmap.N_ACCOUNTS} plus gros comptes (les positions sont publiques sur la "
               "blockchain) : prix d'entrée, levier et prix de liquidation exacts. Seulement ces comptes et seulement "
               "Hyperliquid : une image des gros joueurs, pas tout le marché. Le choix 24 h / 7 jours / 30 jours vient d'une "
               "photo prise toutes les heures depuis le lancement de l'historique (date d'ouverture à 1 h près).")
    HL_ = st.session_state.get("res_hl")
    go_ = st.button("🔄 Relire les positions Hyperliquid" if HL_ else "⚖️ Lire les positions Hyperliquid (environ 1 minute)",
                    key="lq_go")
    if go_:
        bar = st.progress(0.0, "Démarrage…")
        try:
            HL_ = st.session_state.res_hl = dict(r=liqmap.load(progress=lambda f, t: bar.progress(min(f, 1.0), t)),
                                                 t=pd.Timestamp.now(tz=TZ))
        except Exception as e:
            st.error(str(e))
        bar.empty()
    if HL_:
        P_all, mids_, n_acc_ = HL_["r"]
        st.caption(f"Lu à {HL_['t']:%d/%m %H:%M} : {n_acc_} comptes, {len(P_all)} positions. Relis pour mettre à jour.")
        lq_sym = st.text_input("Crypto", placeholder="tape le nom : BTC, TAO, SOL…", key="lq_sym")
        lq_view = st.radio("Prix affiché", ["Prix d'entrée", "Prix de liquidation"], index=1, horizontal=True, key="lq_view")
        lq_per = st.radio("Positions", list(liqmap.PERIODS), horizontal=True, key="lq_per",
                          help="Seulement les parts des positions encore ouvertes qui ont été ouvertes (ou augmentées) pendant la période.")
        lq_zone = st.radio("Zone autour du prix actuel", ["± 5 %", "± 10 %", "± 20 %", "tout"], index=1, horizontal=True, key="lq_zone",
                           help="Seules les tranches proches du prix actuel comptent à court terme. Le reste est résumé sous le graphique.")
        sym_ = (data.parse_list(lq_sym) or [""])[0] if lq_sym else ""
        coin_, mult_ = liqmap.coin_of(sym_, set(P_all.coin) | set(mids_)) if sym_ else (None, 1)
        if sym_ and coin_ is None:
            st.warning(f"{sym_} : pas de position chez ces comptes, ou pas cotée en perp sur Hyperliquid.")
        elif coin_:
            col_ = "entrée" if lq_view == "Prix d'entrée" else "liquidation"
            X_ = P_all[P_all.coin == coin_]
            h_, herr_ = liqmap.PERIODS[lq_per], False
            try:
                tr_, meta_ = _hl_hist() if h_ else (None, None)
            except Exception as e:
                st.error(str(e)); h_, herr_, X_ = None, True, X_.iloc[0:0]
            if h_:
                deb_, last_ = (pd.Timestamp(meta_[k], unit="s", tz="UTC").tz_convert(TZ) for k in ("debut", "t"))
                since_ = (HL_["t"] - pd.Timedelta(hours=h_)).timestamp()
                st.caption(f"Historique depuis le {deb_:%d/%m %H:%M}, dernière photo {last_:%d/%m %H:%M}"
                           + (f" ({meta_['illisibles']} comptes illisibles)" if meta_.get("illisibles") else "")
                           + " : ce qui a été ouvert après la dernière photo n'est pas encore compté.")
                if since_ < meta_["debut"]:
                    st.warning(f"Pas encore {lq_per.split('ces ')[-1]} d'historique : on ne voit que les positions ouvertes depuis le "
                               f"{deb_:%d/%m %H:%M}. Celles d'avant comptent comme anciennes.")
                if HL_["t"].timestamp() - meta_["t"] > 3 * 3600:
                    st.warning(f"Dernière photo il y a plus de 3 h ({last_:%d/%m %H:%M}) : la tâche horaire GitHub ne tourne plus ?")
                X_ = liqmap.recent(X_, tr_[tr_.coin == coin_], mids_, since_)
            now_ = mids_.get(coin_, np.nan)
            if mult_ > 1:
                st.caption(f"{coin_} : cotée par {mult_} sur Hyperliquid, les prix sont ceux de {mult_} {sym_}.")
            z_ = {"± 5 %": 0.05, "± 10 %": 0.10, "± 20 %": 0.20}.get(lq_zone)
            out_ = X_.iloc[0:0]
            if z_ and np.isfinite(now_):                           # seulement les tranches proches du prix actuel
                inz_ = X_[col_].between(now_ * (1 - z_), now_ * (1 + z_))
                out_ = X_[X_[col_].notna() & ~inz_]
                X_ = X_[inz_ | X_[col_].isna()]
            if np.isfinite(now_):
                st.markdown(f"### Prix actuel {coin_} : {fp(now_)}")
            Xc_ = X_[X_[col_].notna()]
            if herr_:
                pass
            elif not len(Xc_):
                st.info(f"Aucune position {coin_} chez ces comptes" + (f" ({lq_per.lower()})" if h_ else "") + (" avec un prix de liquidation (marge croisée bien couverte)."
                                                                      if len(X_) else "."))
            else:
                ref_ = ([now_ * (1 - z_), now_ * (1 + z_)] if z_ and np.isfinite(now_) else [Xc_[col_].min(), Xc_[col_].max()]) \
                    + ([now_] if np.isfinite(now_) else [])
                lo_, hi_ = min(ref_), max(ref_)
                step_ = st.number_input("Pas de prix ($)", min_value=0.0, value=liqmap.nice_step(lo_, hi_), format="%g",
                                        key=f"lq_step_{coin_}_{col_}_{lq_zone}",
                                        help="Hauteur de chaque tranche de prix. Automatique (environ 30 tranches) ; modifiable.")
                if step_ <= 0 or (hi_ - lo_) / step_ > 400:
                    st.warning("Pas trop petit : plus de 400 tranches. Augmente-le.")
                else:
                    B_ = liqmap.buckets(X_, col_, step_)
                    import plotly.graph_objects as go
                    y_ = B_.prix + step_ / 2
                    lab_ = [f"{fp(a)} – {fp(a + step_)}" for a in B_.prix]
                    fig = go.Figure()
                    fig.add_bar(y=y_, x=-B_.short, orientation="h", name="Shorts", marker_color="#e0525a", width=step_ * 0.85,
                                customdata=np.c_[lab_, [_usd(v) for v in B_.short]], hovertemplate="%{customdata[0]} : shorts %{customdata[1]}<extra></extra>")
                    fig.add_bar(y=y_, x=B_.long, orientation="h", name="Longs", marker_color="#2e9e5b", width=step_ * 0.85,
                                customdata=np.c_[lab_, [_usd(v) for v in B_.long]], hovertemplate="%{customdata[0]} : longs %{customdata[1]}<extra></extra>")
                    M_ = float(max(B_.short.max(), B_.long.max(), 1))
                    Ll_, Ss_ = Xc_[Xc_["côté"] == "long"], Xc_[Xc_["côté"] == "short"]      # ce qui est sur le graphique
                    # en haut : « Shorts » à gauche, « Longs » à droite, et juste dessous le montant encore ouvert de chaque côté
                    for xp_, nm_, v_, n_, c_ in ((0.25, "Shorts", Ss_["encore ouvert $"].sum(), Ss_.compte.nunique(), "#e0525a"),
                                                 (0.75, "Longs", Ll_["encore ouvert $"].sum(), Ll_.compte.nunique(), "#2e9e5b")):
                        fig.add_annotation(x=xp_, y=1.0, xref="paper", yref="paper", yanchor="bottom", showarrow=False,
                                           text=f"<b>{nm_}</b><br>{_usd(v_)} encore ouverts ({n_} comptes)" + (f"<br>dans la zone {lq_zone}" if z_ else ""), font=dict(color=c_, size=14))
                    tv_ = np.linspace(-M_, M_, 5)
                    if np.isfinite(now_):                              # prix actuel : trait orange épais, étiquette sur fond plein
                        fig.add_hline(y=now_, line_color="#f0a020", line_width=3)
                        fig.add_annotation(x=1, xref="paper", y=now_, xanchor="right", yanchor="bottom", showarrow=False,
                                           text=f"<b>prix actuel {fp(now_)}</b>", font=dict(color="white", size=13),
                                           bgcolor="#f0a020", borderpad=3)
                    fig.add_vline(x=0, line_color="#333", line_width=1)
                    fig.update_layout(barmode="overlay", height=max(420, 16 * len(B_) + 160), margin=dict(l=10, r=10, t=90, b=10),
                                      showlegend=False,
                                      xaxis=dict(tickvals=tv_, ticktext=[_usd(v) for v in tv_], range=[-M_ * 1.05, M_ * 1.05]),
                                      yaxis=dict(title=None, tickformat="~g",
                                                 range=[now_ * (1 - z_), now_ * (1 + z_)] if z_ and np.isfinite(now_) else None),
                                      dragmode=False)
                    st.markdown(f"**{coin_} · {'où elles ont été ouvertes' if col_ == 'entrée' else 'où elles seraient liquidées'}"
                                + (f" · {lq_per.lower()}" if h_ else "") + "**")
                    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                    txt_ = []
                    if col_ == "liquidation":
                        nl_ = int(X_[col_].isna().sum())
                        if nl_: txt_.append(f"{nl_} position{'s' if nl_ > 1 else ''} sans prix de liquidation (marge croisée bien couverte) : non affichée{'s' if nl_ > 1 else ''}.")
                        if np.isfinite(now_):
                            dn_ = B_[(B_.prix + step_ <= now_) & (B_.long > 0)]
                            up_ = B_[(B_.prix >= now_) & (B_.short > 0)]
                            if len(dn_):
                                r_ = dn_.loc[dn_.long.idxmax()]
                                txt_.append(f"Plus grosse zone de liquidation des LONGS sous le prix : {fp(r_.prix)} – {fp(r_.prix + step_)} "
                                            f"({_usd(r_.long)}, {(r_.prix + step_ / 2) / now_ * 100 - 100:+.1f} %) : si le prix y descend, "
                                            "leurs ventes forcées peuvent accélérer la baisse.")
                            if len(up_):
                                r_ = up_.loc[up_.short.idxmax()]
                                txt_.append(f"Plus grosse zone de liquidation des SHORTS au-dessus : {fp(r_.prix)} – {fp(r_.prix + step_)} "
                                            f"({_usd(r_.short)}, {(r_.prix + step_ / 2) / now_ * 100 - 100:+.1f} %) : si le prix y monte, "
                                            "leurs rachats forcés peuvent accélérer la hausse.")
                    if len(out_):
                        lo2_, sh2_ = out_[out_["côté"] == "long"]["encore ouvert $"].sum(), out_[out_["côté"] == "short"]["encore ouvert $"].sum()
                        txt_.append(f"Hors de la zone affichée ({lq_zone}) : longs {_usd(lo2_)}, shorts {_usd(sh2_)} (trop loin pour le court terme).")
                    big_ = X_.sort_values("encore ouvert $", ascending=False).head(5)
                    txt_.append("Plus grosses positions : " + " · ".join(
                        f"{r.côté} {_usd(r._8)} entrée {fp(r.entrée)}" + (f" liq. {fp(r.liquidation)}" if np.isfinite(r.liquidation) else "")
                        + (f" ×{r.levier:.0f}" if np.isfinite(r.levier) else "") for r in big_.itertuples()))
                    st.caption("  \n".join(txt_))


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

    with st.container(border=True):
        st.markdown("**📒 Suivi réel depuis le 10/12**")
        st.caption("Rejoue les 2 règles ci-dessus depuis leur mise en place (10/12) sur le top 50 d'aujourd'hui, sans meme coins : chaque "
                   "signal, objectif ou stop, et le résultat en € pour 10 € risqués. Entrée supposée au prix du signal. 1 à 3 minutes.")
        if st.button("📒 Voir le suivi", key="sv_go", width="stretch"):
            bar = st.progress(0.0, "Démarrage…")
            try:
                st.session_state.res_sv = combos.suivi(progress=lambda f, t: bar.progress(min(f, 1.0), t))
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} : {e}"); st.session_state.res_sv = None
            bar.empty()
        SV_ = st.session_state.get("res_sv")
        if SV_ is not None:
            st.code(combos.suivi_text(SV_, fp), language=None)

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
                    st.markdown(f"**{tv(r.crypto)}** · {r.durée} **{r.hausse:+.1f} %** (les autres : {r.médiane:+.1f} %)"
                                + (f" · aussi sur {r.aussi}" if r.aussi else "") + f" · #{r.rang}")
            else:
                st.caption("🚀 Aucune crypto ne sort vraiment du lot en ce moment : elles bougent toutes à peu près pareil.")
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
    # ---------- 📉 RSI 1 h < 30 + divergence 15 min ----------
    st.markdown("**📉 Test de la règle 🔥 (RSI 1 h sous 30, divergence RSI 15 min, grosse chute)**")
    st.caption("Rejoue la règle 🔥 du scan sur un an : RSI 1 h < 30, divergence haussière 15 min, clôture du creux 2 au moins "
               f"{rsidiv.CHUTE} % sous le plus haut des 24 h → achat, stop −5 %, objectifs +2 à +10 % et moitié +5 % / moitié +10 %. "
               "Le signal simple (sans grosse chute) est donné pour comparer. 1 an de bougies 15 min, 0,1 % par ordre. BTC et ETH "
               "ne sont pas tradées. Long : 10 à 20 minutes pour le top 100, 20 à 40 minutes pour 200 cryptos ; garde l'écran allumé.")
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
            else:
                hi_ = {"201 à 300": 300, "301 à 500": 500}.get(rd_mode) or int(rd_mode.split()[1])
                all_ = rsidiv.top(hi_)[0]
                if len(all_) < hi_:                     # liste coupée (CoinGecko) : le test ne serait pas celui demandé
                    raise ValueError(f"Liste incomplète : {len(all_)} cryptos reçues au lieu de {hi_} (CoinGecko limite les "
                                     "requêtes). Relance dans une minute.")
                syms_ = all_[{"201 à 300": 200, "301 à 500": 300}.get(rd_mode, 0):]
            tf_ = int(rd_tf.split()[0])
            T_, live_, miss_, hist_ = rsidiv.run(syms_, decal=dec_, tf=tf_,
                                                 progress=lambda i, n: bar.progress(i / n, text=f"Lecture et calcul… {i}/{n} cryptos"))
            st.session_state.res_rd = dict(T=T_, live=live_, miss=miss_, hist=hist_, v=rsidiv.VERSION, decal=dec_, tf=tf_,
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
        with st.expander("📋 Résultat à copier", expanded=True):
            st.code(rep_, language=None)

    # ---------- 🧪 test agitation : règles du Scanner ----------
    st.markdown("---")
    st.markdown("**🧪 Test agitation : règles du Scanner (« Candidats maintenant »)**")
    st.caption(f"Rejoue un an des 2 règles du Scanner (M5, top {combos.LIVE_TOP} par volume, sans meme coins) et compare les cryptos "
               "moins agitées, normales et plus agitées que d'habitude (amplitude moyenne d'une heure sur les 24 h avant l'entrée ÷ "
               "celle des 7 jours avant). Le test de la règle 🔥 "
               "ci-dessus donne aussi ce classement, en bas du résultat. Long : 15 à 30 minutes ; garde l'écran allumé.")
    if st.button("🧪 Lancer le test agitation du Scanner", key="nv_go", width="stretch"):
        bar = st.progress(0.0, "Démarrage…")
        try:
            st.session_state.res_nv = dict(L=combos.longtest(365, combos.LIVE_TOP, lambda f, t: bar.progress(min(f, 1.0), t), light=True),
                                           v=combos.NERV_VERSION)
        except Exception as e:
            st.error(str(e)); st.session_state.res_nv = None
        bar.empty()
    NV_ = st.session_state.get("res_nv")
    if NV_ and NV_.get("v") != combos.NERV_VERSION:
        st.warning("⚠️ Résultat calculé avec une ancienne version : relance le test.")
    elif NV_:
        with st.expander("📋 Résultat à copier", expanded=True):
            st.code(combos.nerv_text(NV_["L"]), language=None)
