import io
import zipfile
import requests
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
import plotly.graph_objects as go
import yfinance as yf

st.set_page_config(page_title="Cockpit Confluência B3 • WIN / WDO / IFNC / EWZ", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .stApp { background-color: #090C10; color: #E2E8F0; }
    label[data-testid="stWidgetLabel"] p { color: #E2E8F0 !important; font-weight: 600 !important; }
    div.stButton > button { background-color: #1B2838 !important; color: #58A6FF !important; border: 1px solid #30363D !important; font-weight: 700 !important; }
    .kpi-card {
        background-color: #11161D;
        border: 1px solid #232A34;
        border-radius: 8px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-title { color: #8B949E; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-main { color: #FFFFFF; font-size: 1.45rem; font-weight: 800; margin: 4px 0; }
    .kpi-pill { display: inline-block; background-color: #1B2838; color: #58A6FF; padding: 3px 10px; border-radius: 12px; font-size: 0.80rem; font-weight: 600; }
    .kpi-pill-green { background-color: #122B22; color: #3FB950; }
    .kpi-pill-red { background-color: #2D1619; color: #F85149; }
    .kpi-pill-yellow { background-color: #2E2611; color: #FFD600; }
</style>
""", unsafe_allow_html=True)

ATIVOS_B3 = {
    "VALE3":  {"yf": "VALE3.SA",  "grupo": "IBOV", "spot_fb": 58.50,  "peso": 0.14, "iv": 0.28},
    "PETR4":  {"yf": "PETR4.SA",  "grupo": "IBOV", "spot_fb": 37.80,  "peso": 0.13, "iv": 0.30},
    "ITUB4":  {"yf": "ITUB4.SA",  "grupo": "IFNC", "spot_fb": 38.50,  "peso": 0.30, "iv": 0.25},
    "B3SA3":  {"yf": "B3SA3.SA",  "grupo": "IFNC", "spot_fb": 12.80,  "peso": 0.20, "iv": 0.34},
    "BBDC4":  {"yf": "BBDC4.SA",  "grupo": "IFNC", "spot_fb": 15.20,  "peso": 0.18, "iv": 0.31},
    "BPAC11": {"yf": "BPAC11.SA", "grupo": "IFNC", "spot_fb": 36.00,  "peso": 0.14, "iv": 0.33},
    "BBAS3":  {"yf": "BBAS3.SA",  "grupo": "IFNC", "spot_fb": 28.40,  "peso": 0.12, "iv": 0.26},
    "BBSE3":  {"yf": "BBSE3.SA",  "grupo": "IFNC", "spot_fb": 34.10,  "peso": 0.06, "iv": 0.22},
    "ELET3":  {"yf": "ELET3.SA",  "grupo": "IBOV", "spot_fb": 41.20,  "peso": 0.05, "iv": 0.27},
    "WEGE3":  {"yf": "WEGE3.SA",  "grupo": "IBOV", "spot_fb": 52.00,  "peso": 0.05, "iv": 0.26},
    "BOVA11": {"yf": "BOVA11.SA", "grupo": "IBOV", "spot_fb": 161.00, "peso": 0.26, "iv": 0.21},
}

def preco_bs(S, K, T, r, sigma, tipo):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if tipo == "Call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def gregas_bs(premio, S, K, T, r, tipo, iv_fb):
    T = max(T, 1e-4)
    try:
        iv = brentq(lambda x: preco_bs(S, K, T, r, x, tipo) - premio, 0.03, 2.5, maxiter=40)
    except Exception:
        iv = iv_fb
    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    gamma = norm.pdf(d1) / (S * iv * np.sqrt(T))
    delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
    return iv, delta, gamma

@st.cache_data(ttl=180)
def buscar_mercado_global():
    spots = {}
    token_brapi = st.secrets.get("BRAPI_TOKEN", "").strip()
    usou_brapi = False

    # Consulta as principais acoes via Brapi.dev (1 a 1 para compatibilidade total com o plano gratuito)
    if token_brapi:
        for tk in ("VALE3", "PETR4", "ITUB4", "BBDC4", "B3SA3", "BOVA11"):
            try:
                url = f"https://brapi.dev{tk}?token={token_brapi}"
                r = requests.get(url, timeout=5)
                if r.status_code == 200:
                    res = r.json().get("results", [])
                    if res:
                        px = float(res[0].get("regularMarketPrice") or 0)
                        if px > 0:
                            spots[tk] = px
                            usou_brapi = True
            except Exception:
                pass

    # Preenche as demais acoes via Yahoo Finance
    for tk, cfg in ATIVOS_B3.items():
        if tk not in spots or spots[tk] <= 0:
            try:
                h = yf.Ticker(cfg["yf"]).history(period="1d")
                spots[tk] = float(h["Close"].iloc[-1]) if not h.empty else cfg["spot_fb"]
            except Exception:
                spots[tk] = cfg["spot_fb"]

    def pegar_indice(simbolo, fb):
        if token_brapi and simbolo in ("^BVSP", "^IFNC"):
            try:
                r = requests.get(f"https://brapi.dev{simbolo}?token={token_brapi}", timeout=5)
                if r.status_code == 200:
                    res = r.json().get("results", [{}])[0]
                    px = float(res.get("regularMarketPrice") or 0)
                    chg = float(res.get("regularMarketChangePercent") or 0)
                    if px > 1000:
                        return px, chg
            except Exception:
                pass
        try:
            h = yf.Ticker(simbolo).history(period="5d")
            if len(h) >= 2:
                ult = float(h["Close"].iloc[-1])
                ant = float(h["Close"].iloc[-2])
                return ult, ((ult / ant) - 1.0) * 100.0
            elif len(h) == 1:
                return float(h["Close"].iloc[-1]), 0.0
        except Exception:
            pass
        return fb, 0.0

    ibov_p, ibov_v = pegar_indice("^BVSP", 165000.0)
    ifnc_p, ifnc_v = pegar_indice("^IFNC", 15200.0)
    usd_p, usd_v = pegar_indice("USDBRL=X", 5.785)
    ewz_p, ewz_v = pegar_indice("EWZ", 28.50)

    return spots, (ibov_p, ibov_v), (ifnc_p, ifnc_v), (round(usd_p * 1000.0, 1), usd_v), (ewz_p, ewz_v), usou_brapi

def consolidar_dados_cockpit(spots, wdo_pts, selic, arquivo_zip=None):
    hoje = pd.Timestamp.today().normalize()
    acoes_reg = list()
    dolar_reg = list()
    fonte_str = "Modelo Quantitativo + Live"

    if arquivo_zip is not None:
        with zipfile.ZipFile(io.BytesIO(arquivo_zip.read())) as z:
            nome_txt = [f for f in z.namelist() if f.upper().endswith(".TXT")][0]
            linhas = z.open(nome_txt).read().decode("latin1").splitlines()

        mapa_pref = {k[:4]: k for k in ATIVOS_B3.keys()}
        spots_fech = {}
        data_arq = "B3"

        for linha in linhas:
            if linha.startswith("00"):
                data_arq = f"{linha[23:31]}"
            if not linha.startswith("01"):
                continue
            tk = linha[12:24].strip()
            tp_m = linha[24:27].strip()
            premio = int(linha[108:121]) / 100.0
            vol = int(linha[152:170])
            strike = int(linha[188:201]) / 100.0
            venc_str = linha[202:210].strip()

            if tp_m == "010" and tk in ATIVOS_B3:
                spots_fech[tk] = premio

            if tp_m in ("070", "080") and vol > 0:
                venc = pd.to_datetime(venc_str, format="%Y%m%d")
                dte = max(int(np.busday_count(hoje.date(), venc.date())), 1)
                if dte > 35:
                    continue
                T = dte / 252.0
                tipo = "Call" if tp_m == "070" else "Put"
                sinal = 1 if tipo == "Call" else -1

                pref = tk[:4]
                if pref in mapa_pref:
                    ativo = mapa_pref[pref]
                    sa = spots.get(ativo, 0)
                    sf = spots_fech.get(ativo, sa)
                    if sa > 0 and abs((strike / sa) - 1.0) <= 0.08:
                        _, delta, gamma = gregas_bs(max(premio, 0.01), sf, strike, T, selic, tipo, ATIVOS_B3[ativo]["iv"])
                        acoes_reg.append({
                            "Ativo": ativo, "Grupo": ATIVOS_B3[ativo]["grupo"],
                            "Dist_%": ((strike / sa) - 1.0) * 100.0, "Tipo": tipo,
                            "GEX": sinal * vol * gamma * (sa ** 2) * 0.01 / 1e6,
                            "DEX": vol * delta * sa / 1e6
                        })
                elif tk.startswith("DOL") and strike > 3000 and abs((strike / wdo_pts) - 1.0) <= 0.06:
                    _, delta, gamma = gregas_bs(max(premio, 0.5), wdo_pts, strike, T, 0.075, tipo, 0.145)
                    dolar_reg.append({
                        "Nivel_WDO": int(round(strike / 10.0)) * 10, "Tipo": tipo,
                        "GEX": sinal * vol * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                        "DEX": vol * delta * wdo_pts * 10.0 / 1e6
                    })
        if acoes_reg:
            fonte_str = f"B3 Oficial ZIP ({data_arq})"

    if not acoes_reg:
        np.random.seed(42)
        for ativo, cfg in ATIVOS_B3.items():
            sa = spots[ativo]
            for dte in (4, 15):
                T = dte / 252.0
                for m in np.arange(-0.06, 0.065, 0.01):
                    iv = np.clip(cfg["iv"] - 0.3 * m, 0.14, 0.65)
                    liq = np.exp(-20 * (m ** 2)) * (140000 / sa) * cfg["peso"] * 6
                    for tipo, mult in (("Call", 1.25 if m >= 0 else 0.55), ("Put", 1.35 if m <= 0 else 0.50)):
                        oi = int(np.random.poisson(liq * mult))
                        if oi == 0:
                            continue
                        _, delta, gamma = gregas_bs(1.0, sa, sa * (1 + m), T, selic, tipo, iv)
                        sinal = 1 if tipo == "Call" else -1
                        acoes_reg.append({
                            "Ativo": ativo, "Grupo": cfg["grupo"],
                            "Dist_%": m * 100.0, "Tipo": tipo,
                            "GEX": sinal * oi * gamma * (sa ** 2) * 0.01 / 1e6,
                            "DEX": oi * delta * sa / 1e6
                        })

    if not dolar_reg:
        np.random.seed(99)
        for dte in (4, 15):
            T = dte / 252.0
            for diff in range(-180, 190, 10):
                m = diff / wdo_pts
                iv = np.clip(0.145 + 0.45 * m, 0.08, 0.40)
                liq = np.exp(-380 * (m ** 2)) * 2200
                for tipo, mult in (("Call", 1.3 if m >= 0 else 0.55), ("Put", 1.2 if m <= 0 else 0.55)):
                    oi = int(np.random.poisson(liq * mult))
                    if oi == 0:
                        continue
                    _, delta, gamma = gregas_bs(1.0, wdo_pts, wdo_pts + diff, T, 0.075, tipo, iv)
                    sinal = 1 if tipo == "Call" else -1
                    dolar_reg.append({
                        "Nivel_WDO": int(round((wdo_pts + diff) / 10.0)) * 10, "Tipo": tipo,
                        "GEX": sinal * oi * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                        "DEX": oi * delta * wdo_pts * 10.0 / 1e6
                    })

    return pd.DataFrame(acoes_reg), pd.DataFrame(dolar_reg), fonte_str
col_b1, col_b2 = st.columns([1.2, 2.8])
with col_b1:
    if st.button("🔄 Atualizar Preços Agora (Brapi)"):
        st.cache_data.clear()
with col_b2:
    with st.expander("📂 Subir Arquivo Oficial da B3 (COTAHIST_D...ZIP) — Unifica IBOV, IFNC e WDO", expanded=False):
        arq_zip = st.file_uploader("Arraste ou selecione o arquivo .ZIP oficial da B3:", type=["zip"], key="up_cockpit")

spots, (ibov_auto, ibov_var), (ifnc_auto, ifnc_var), (wdo_auto, wdo_var), (ewz_auto, ewz_var), usou_brapi = buscar_mercado_global()
tag_api = "Brapi.dev Conectada ✅" if usou_brapi else "Yahoo Finance (Configure BRAPI_TOKEN nos Secrets)"

c_top1, c_top2, c_top3, c_top4 = st.columns(4)
with c_top1:
    win_atual = st.number_input("WIN Futuro (Pts)", value=int(round(ibov_auto * 1.015)), step=50)
with c_top2:
    wdo_atual = st.number_input("WDO Futuro (Pts)", value=float(wdo_auto), step=2.5)
with c_top3:
    ifnc_atual = st.number_input("IFNC (Pts)", value=int(round(ifnc_auto)), step=50)
with c_top4:
    ewz_atual = st.number_input("EWZ NY (US$)", value=float(round(ewz_auto, 2)), step=0.05)

df_acoes, df_dolar, fonte_dados = consolidar_dados_cockpit(spots, wdo_atual, 0.1225, arq_zip)

df_acoes["Nivel_WIN"] = (win_atual * (1 + df_acoes["Dist_%"] / 100.0)).round(-2).astype(int)
gex_ibov = df_acoes["GEX"].sum()
dex_ibov = df_acoes["DEX"].sum()
cw_win = int(df_acoes[df_acoes["Tipo"] == "Call"].groupby("Nivel_WIN")["GEX"].sum().idxmax())
pw_win = int(df_acoes[df_acoes["Tipo"] == "Put"].groupby("Nivel_WIN")["GEX"].sum().idxmin())
gf_win = int(df_acoes.groupby("Nivel_WIN")["GEX"].sum().abs().idxmin())

df_bancos = df_acoes[df_acoes["Grupo"] == "IFNC"].copy()
df_bancos["Nivel_IFNC"] = (ifnc_atual * (1 + df_bancos["Dist_%"] / 100.0) / 50.0).round(0).astype(int) * 50
gex_ifnc = df_bancos["GEX"].sum()
dex_ifnc = df_bancos["DEX"].sum()
cw_ifnc = int(df_bancos[df_bancos["Tipo"] == "Call"].groupby("Nivel_IFNC")["GEX"].sum().idxmax())
pw_ifnc = int(df_bancos[df_bancos["Tipo"] == "Put"].groupby("Nivel_IFNC")["GEX"].sum().idxmin())

gex_wdo = df_dolar["GEX"].sum()
dex_wdo = df_dolar["DEX"].sum()
cw_wdo = int(df_dolar[df_dolar["Tipo"] == "Call"].groupby("Nivel_WDO")["GEX"].sum().idxmax())
pw_wdo = int(df_dolar[df_dolar["Tipo"] == "Put"].groupby("Nivel_WDO")["GEX"].sum().idxmin())
gf_wdo = int(df_dolar.groupby("Nivel_WDO")["GEX"].sum().abs().idxmin())

score_alta = 0
sinais_lista = []

if dex_ibov > 0:
    score_alta += 1
    sinais_lista.append("✅ IBOV DEX Comprador")
else:
    score_alta -= 1
    sinais_lista.append("🔻 IBOV DEX Vendedor")

if dex_ifnc > 0 and ifnc_var >= 0:
    score_alta += 1
    sinais_lista.append("✅ Bancos (IFNC) Puxando Alta")
elif dex_ifnc < 0 and ifnc_var < 0:
    score_alta -= 1
    sinais_lista.append("🔻 Bancos (IFNC) Pressionando Queda")
else:
    sinais_lista.append("⚖️ IFNC Neutro/Misto")

if ewz_var > 0.15:
    score_alta += 1
    sinais_lista.append(f"✅ EWZ NY Positivo ({ewz_var:+.2f}%)")
elif ewz_var < -0.15:
    score_alta -= 1
    sinais_lista.append(f"🔻 EWZ NY Negativo ({ewz_var:+.2f}%)")
else:
    sinais_lista.append(f"⚖️ EWZ NY Estavel ({ewz_var:+.2f}%)")

if dex_wdo < 0 and wdo_var <= 0:
    score_alta += 1
    sinais_lista.append("✅ Dolar WDO Cedendo (Alivio)")
elif dex_wdo > 0 and wdo_var > 0:
    score_alta -= 1
    sinais_lista.append("🔻 Dolar WDO Subindo (Estresse)")
else:
    sinais_lista.append("⚖️ Dolar WDO Travado")

st.write("")
if score_alta >= 2:
    veredito_txt = "CONFLUENCIA COMPRADORA NO WIN / VENDEDORA NO WDO"
    cor_borda = "#00E676"
    estrategia_txt = f"Priorizar compras no WIN (alvo Call Wall {cw_win:,} pts) e vendas no WDO (alvo Put Wall {pw_wdo} pts)."
elif score_alta <= -2:
    veredito_txt = "CONFLUENCIA VENDEDORA NO WIN / COMPRADORA NO WDO"
    cor_borda = "#FF1744"
    estrategia_txt = f"Priorizar vendas no WIN (alvo Put Wall {pw_win:,} pts) e compras no WDO (alvo Call Wall {cw_wdo} pts)."
else:
    veredito_txt = "MERCADO MISTO / LATERAL (OPERAR EXTREMIDADES)"
    cor_borda = "#FFD600"
    estrategia_txt = f"Sem direcao unica: vender resistencias ({cw_win:,} WIN / {cw_wdo} WDO) e comprar suportes ({pw_win:,} WIN / {pw_wdo} WDO)."

st.markdown(f"""
<div style="background-color:#11161D; border:2px solid {cor_borda}; border-radius:10px; padding:18px 20px; margin-bottom:16px;">
    <div style="color:#8B949E; font-size:0.80rem; font-weight:700; text-transform:uppercase;">🧭 TERMOMETRO DE CONFLUENCIA • {fonte_dados} • {tag_api}</div>
    <div style="color:#FFFFFF; font-size:1.55rem; font-weight:800; margin:6px 0;">{veredito_txt} (Score: {score_alta:+d} / 4)</div>
    <div style="color:#E2E8F0; font-size:0.95rem; margin-bottom:10px;"><b>Plano de Entrada:</b> {estrategia_txt}</div>
    <div style="font-size:0.85rem; color:#CBD5E1;">{" &nbsp;|&nbsp; ".join(sinais_lista)}</div>
</div>
""".replace(",", "."), unsafe_allow_html=True)

st.markdown("### 📊 MATRIZ UNIFICADA DOS 4 MOTORES (WIN • IFNC • DÓLAR WDO • EWZ NY)")

df_resumo = pd.DataFrame([
    {
        "Ativo / Índice": "🇧🇷 Mini Índice (WIN)",
        "Cotação Atual": f"{win_atual:,} pts".replace(",", "."),
        "Var. Dia": f"{ibov_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_ibov >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_ibov:+.1f} M ({'Compra' if dex_ibov >= 0 else 'Venda'})",
        "Gamma Flip": f"{gf_win:,} pts".replace(",", "."),
        "Call Wall (Teto)": f"{cw_win:,} pts".replace(",", "."),
        "Put Wall (Piso)": f"{pw_win:,} pts".replace(",", "."),
    },
    {
        "Ativo / Índice": "🏦 Bancos (IFNC)",
        "Cotação Atual": f"{ifnc_atual:,} pts".replace(",", "."),
        "Var. Dia": f"{ifnc_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_ifnc >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_ifnc:+.1f} M ({'Compra' if dex_ifnc >= 0 else 'Venda'})",
        "Gamma Flip": "—",
        "Call Wall (Teto)": f"{cw_ifnc:,} pts".replace(",", "."),
        "Put Wall (Piso)": f"{pw_ifnc:,} pts".replace(",", "."),
    },
    {
        "Ativo / Índice": "💵 Dólar Futuro (WDO)",
        "Cotação Atual": f"{wdo_atual:,.1f} pts",
        "Var. Dia": f"{wdo_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_wdo >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_wdo:+.1f} M ({'Compra' if dex_wdo >= 0 else 'Venda'})",
        "Gamma Flip": f"{gf_wdo} pts",
        "Call Wall (Teto)": f"{cw_wdo} pts",
        "Put Wall (Piso)": f"{pw_wdo} pts",
    },
    {
        "Ativo / Índice": "🇺🇸 ETF Brasil NY (EWZ)",
        "Cotação Atual": f"US$ {ewz_atual:.2f}",
        "Var. Dia": f"{ewz_var:+.2f}%",
        "Regime Gama (GEX)": "Fluxo Estrangeiro ADR",
        "Fluxo Delta (DEX)": "Comprador NY" if ewz_var >= 0 else "Vendedor NY",
        "Gamma Flip": "—",
        "Call Wall (Teto)": f"US$ {ewz_atual * 1.02:.2f}",
        "Put Wall (Piso)": f"US$ {ewz_atual * 0.98:.2f}",
    }
])

st.dataframe(df_resumo, use_container_width=True, hide_index=True, height=195)

st.write("")
st.markdown("### 🎯 GATILHOS PRÁTICOS DE ENTRADA POR CONFLUÊNCIA (CHECKLIST DE PREGÃO)")

g_col1, g_col2, g_col3 = st.columns(3)
with g_col1:
    st.markdown(f"""<div style="background-color:#11161D; border:1px solid #00E676; border-radius:8px; padding:14px; font-size:0.84rem; height:100%;">
    <b style="color:#00E676;">🟢 ENTRADA DE COMPRA NO WIN (ou Venda WDO)</b><br><br>
    1. <b>Confirmacao:</b> IFNC acima da abertura + EWZ subindo em NY.<br>
    2. <b>Ponto de Entrada:</b> Pullback no <b>Gamma Flip ({gf_win:,} pts)</b> ou rompimento acima dele com fluxo comprador.<br>
    3. <b>Alvo Principal:</b> <b>Call Wall WIN ({cw_win:,} pts)</b> / <b>Put Wall WDO ({pw_wdo} pts)</b>.<br>
    4. <b>Stop Tecnico:</b> Perda de 250 pts abaixo do Gamma Flip com IFNC virando negativo.
    </div>""".replace(",", "."), unsafe_allow_html=True)

with g_col2:
    st.markdown(f"""<div style="background-color:#11161D; border:1px solid #FF1744; border-radius:8px; padding:14px; font-size:0.84rem; height:100%;">
    <b style="color:#FF1744;">🔴 ENTRADA DE VENDA NO WIN (ou Compra WDO)</b><br><br>
    1. <b>Confirmacao:</b> IFNC perdendo minima + Dolar WDO rompendo maxima.<br>
    2. <b>Ponto de Entrada:</b> Perda do <b>Gamma Flip ({gf_win:,} pts)</b> com <i>Short Gamma</i> ativo.<br>
    3. <b>Alvo Principal:</b> <b>Put Wall WIN ({pw_win:,} pts)</b> / <b>Call Wall WDO ({cw_wdo} pts)</b>.<br>
    4. <b>Stop Tecnico:</b> Retorno acima de 250 pts do Gamma Flip com bancos recuperando.
    </div>""".replace(",", "."), unsafe_allow_html=True)

with g_col3:
    st.markdown(f"""<div style="background-color:#11161D; border:1px solid #00E5FF; border-radius:8px; padding:14px; font-size:0.84rem; height:100%;">
    <b style="color:#00E5FF;">🔵 OPERACAO DE REVERSAO (LONG GAMMA)</b><br><br>
    1. <b>Quando usar:</b> Quando <b>WIN</b> e <b>WDO</b> estiverem em <i>Long Gamma</i> e o Score estiver entre <b>-1 e +1</b>.<br>
    2. <b>Venda de Topo:</b> Rejeicao no <b>Call Wall ({cw_win:,} WIN / {cw_wdo} WDO)</b>.<br>
    3. <b>Compra de Fundo:</b> Defesa no <b>Put Wall ({pw_win:,} WIN / {pw_wdo} WDO)</b>.<br>
    4. <b>Alvo:</b> Retorno ao meio do canal (Gamma Flip).
    </div>""".replace(",", "."), unsafe_allow_html=True)
