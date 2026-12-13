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

st.set_page_config(page_title="Cockpit Confluência B3 • WIN / IBOV / IFNC / WDO", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")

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

def inferir_tipo_b3(ticker, col_tipo=""):
    t = str(col_tipo).upper().strip()
    if "CALL" in t or t == "C" or t == "070":
        return "Call"
    if "PUT" in t or t == "P" or t == "080":
        return "Put"
    tk_clean = str(ticker).upper().strip()
    if len(tk_clean) >= 5 and tk_clean[4] in "ABCDEFGHIJKL":
        return "Call"
    if len(tk_clean) >= 5 and tk_clean[4] in "MNOPQRSTUVWX":
        return "Put"
    return "Call"
@st.cache_data(ttl=180)
def buscar_mercado_global():
    spots = {}
    token_brapi = st.secrets.get("BRAPI_TOKEN", "").strip()
    usou_brapi = False
    base_brapi = "/".join(["https://brapi.dev", "api", "quote"])

    if token_brapi:
        for tk in ("VALE3", "PETR4", "ITUB4", "BBDC4", "B3SA3", "BOVA11"):
            try:
                r = requests.get(f"{base_brapi}/{tk}?token={token_brapi}", timeout=6)
                if r.status_code == 200:
                    res = r.json().get("results", [])
                    if res:
                        px = float(res[0].get("regularMarketPrice") or 0)
                        if px > 0:
                            spots[tk] = px
                            usou_brapi = True
            except Exception:
                pass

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
                r = requests.get(f"{base_brapi}/{simbolo}?token={token_brapi}", timeout=6)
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
def consolidar_dados_cockpit(spots, wdo_pts, selic, arquivo_upload=None):
    hoje = pd.Timestamp.today().normalize()
    acoes_reg = list()
    dolar_reg = list()
    fonte_str = "Modelo Quantitativo + Live"
    mapa_pref = {k[:4]: k for k in ATIVOS_B3.keys()}

    if arquivo_upload is not None:
        nome_arq = arquivo_upload.name.upper()

        if nome_arq.endswith(".ZIP"):
            with zipfile.ZipFile(io.BytesIO(arquivo_upload.read())) as z:
                nome_txt = [f for f in z.namelist() if f.upper().endswith(".TXT")][0]
                linhas = z.open(nome_txt).read().decode("latin1").splitlines()

            spots_fech = {}
            data_arq = "B3"

            for linha in linhas:
                if linha.startswith("00"):
                    raw_dt = linha[23:31]
                    data_arq = f"{raw_dt[6:8]}/{raw_dt[4:6]}/{raw_dt[0:4]}"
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

                if tp_m in ("070", "080"):
                    venc = pd.to_datetime(venc_str, format="%Y%m%d")
                    dte = max(int(np.busday_count(hoje.date(), venc.date())), 1)
                    if dte > 40:
                        continue
                    T = dte / 252.0
                    tipo = "Call" if tp_m == "070" else "Put"
                    sinal = 1 if tipo == "Call" else -1
                    qtd_efetiva = max(vol, 1)

                    pref = tk[:4]
                    if pref in mapa_pref:
                        ativo = mapa_pref[pref]
                        sa = spots.get(ativo, 0)
                        sf = spots_fech.get(ativo, sa)
                        if sa > 0 and abs((strike / sa) - 1.0) <= 0.055:
                            _, delta, gamma = gregas_bs(max(premio, 0.01), sf, strike, T, selic, tipo, ATIVOS_B3[ativo]["iv"])
                            acoes_reg.append({
                                "Ativo": ativo, "Grupo": ATIVOS_B3[ativo]["grupo"],
                                "Dist_%": ((strike / sa) - 1.0) * 100.0, "Tipo": tipo,
                                "Contratos": vol,
                                "GEX": sinal * qtd_efetiva * gamma * (sa ** 2) * 0.01 / 1e6,
                                "DEX": qtd_efetiva * delta * sa / 1e6
                            })
                    elif tk.startswith("DOL") and strike > 3000 and abs((strike / wdo_pts) - 1.0) <= 0.055:
                        _, delta, gamma = gregas_bs(max(premio, 0.5), wdo_pts, strike, T, 0.075, tipo, 0.145)
                        dolar_reg.append({
                            "Nivel_WDO": int(round(strike / 10.0)) * 10, "Tipo": tipo,
                            "Contratos": vol,
                            "GEX": sinal * qtd_efetiva * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                            "DEX": qtd_efetiva * delta * wdo_pts * 10.0 / 1e6
                        })
            if acoes_reg or dolar_reg:
                fonte_str = f"B3 Oficial ZIP ({data_arq})"
v        elif nome_arq.endswith(".CSV"):
            raw_bytes = arquivo_upload.read()
            texto_csv = raw_bytes.decode("latin1", errors="ignore")
            sep_csv = ";" if texto_csv.count(";") >= texto_csv.count(",") else ","
            linhas_csv = texto_csv.splitlines()
            skip_rows = 0
            for idx_l, l_txt in enumerate(linhas_csv[:15]):
                l_up = l_txt.upper()
                if ("TICKER" in l_up or "CODIGO" in l_up or "INSTRUMENTO" in l_up or "MERCADORIA" in l_up) and ("STRIKE" in l_up or "EXERCICIO" in l_up):
                    skip_rows = idx_l
                    break
            df_csv = pd.read_csv(io.StringIO(texto_csv), sep=sep_csv, skiprows=skip_rows, decimal=",")
            df_csv.columns = [str(c).strip().upper() for c in df_csv.columns]

            col_tk = next((c for c in df_csv.columns if any(k in c for k in ("TICKER", "CODIGO", "INSTRUMENTO", "PAPEL", "SERIE"))), None)
            col_st = next((c for c in df_csv.columns if any(k in c for k in ("STRIKE", "EXERCICIO"))), None)
            col_tp = next((c for c in df_csv.columns if any(k in c for k in ("TIPO", "OPCAO", "SIDE"))), "")
            col_oi = next((c for c in df_csv.columns if any(k in c for k in ("ABERTO", "OPEN", "CONTRATOS", "QUANTIDADE", "VOLUME", "OI"))), None)
            col_pr = next((c for c in df_csv.columns if any(k in c for k in ("FECHAMENTO", "ULTIMO", "PREMIO", "AJUSTE", "PRECO"))), None)
            col_vc = next((c for c in df_csv.columns if any(k in c for k in ("VENCIMENTO", "EXPIRACAO", "DATA_VENC"))), None)

            if col_tk and col_st:
                for _, row in df_csv.iterrows():
                    tk = str(row[col_tk]).strip().upper()
                    try:
                        strike = float(str(row[col_st]).replace(".", "").replace(",", ".")) if "," in str(row[col_st]) else float(row[col_st])
                    except Exception:
                        continue
                    if strike <= 0:
                        continue

                    vol = 10
                    if col_oi and pd.notna(row[col_oi]):
                        try:
                            vol = int(float(str(row[col_oi]).replace(".", "").replace(",", ".")))
                        except Exception:
                            vol = 10

                    premio = 0.5
                    if col_pr and pd.notna(row[col_pr]):
                        try:
                            premio = max(float(str(row[col_pr]).replace(".", "").replace(",", ".")), 0.01)
                        except Exception:
                            premio = 0.5

                    dte = 12
                    if col_vc and pd.notna(row[col_vc]):
                        try:
                            venc = pd.to_datetime(str(row[col_vc]).strip(), dayfirst=True)
                            dte = max(int(np.busday_count(hoje.date(), venc.date())), 1)
                        except Exception:
                            dte = 12
                    if dte > 45:
                        continue

                    T = dte / 252.0
                    tipo = inferir_tipo_b3(tk, row[col_tp] if col_tp else "")
                    sinal = 1 if tipo == "Call" else -1
                    qtd_efetiva = max(vol, 1)

                    pref = tk[:4]
                    if pref in mapa_pref:
                        ativo = mapa_pref[pref]
                        sa = spots.get(ativo, 0)
                        if sa > 0 and abs((strike / sa) - 1.0) <= 0.055:
                            _, delta, gamma = gregas_bs(premio, sa, strike, T, selic, tipo, ATIVOS_B3[ativo]["iv"])
                            acoes_reg.append({
                                "Ativo": ativo, "Grupo": ATIVOS_B3[ativo]["grupo"],
                                "Dist_%": ((strike / sa) - 1.0) * 100.0, "Tipo": tipo,
                                "Contratos": vol,
                                "GEX": sinal * qtd_efetiva * gamma * (sa ** 2) * 0.01 / 1e6,
                                "DEX": qtd_efetiva * delta * sa / 1e6
                            })
                    elif tk.startswith("DOL") and strike > 3000 and abs((strike / wdo_pts) - 1.0) <= 0.055:
                        _, delta, gamma = gregas_bs(max(premio, 0.5), wdo_pts, strike, T, 0.075, tipo, 0.145)
                        dolar_reg.append({
                            "Nivel_WDO": int(round(strike / 10.0)) * 10, "Tipo": tipo,
                            "Contratos": vol,
                            "GEX": sinal * qtd_efetiva * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                            "DEX": qtd_efetiva * delta * wdo_pts * 10.0 / 1e6
                        })
            if acoes_reg or dolar_reg:
                fonte_str = f"B3 Oficial CSV Emergência ({hoje.strftime('%d/%m/%Y')})"
    if not acoes_reg:
        np.random.seed(42)
        for ativo, cfg in ATIVOS_B3.items():
            sa = spots[ativo]
            for dte in (4, 15):
                T = dte / 252.0
                for m in np.arange(-0.05, 0.0525, 0.0025):
                    iv = np.clip(cfg["iv"] - 0.3 * m, 0.14, 0.65)
                    liq = np.exp(-25 * (m ** 2)) * (140000 / sa) * cfg["peso"] * 6
                    for tipo, mult in (("Call", 1.25 if m >= 0 else 0.55), ("Put", 1.35 if m <= 0 else 0.50)):
                        oi = max(int(np.random.poisson(liq * mult)), 5)
                        _, delta, gamma = gregas_bs(1.0, sa, sa * (1 + m), T, selic, tipo, iv)
                        sinal = 1 if tipo == "Call" else -1
                        acoes_reg.append({
                            "Ativo": ativo, "Grupo": cfg["grupo"],
                            "Dist_%": m * 100.0, "Tipo": tipo,
                            "Contratos": oi,
                            "GEX": sinal * oi * gamma * (sa ** 2) * 0.01 / 1e6,
                            "DEX": oi * delta * sa / 1e6
                        })

    if not dolar_reg:
        np.random.seed(99)
        passo_5pct = int(round(wdo_pts * 0.05 / 10.0)) * 10
        for dte in (4, 15):
            T = dte / 252.0
            for diff in range(-passo_5pct, passo_5pct + 10, 10):
                m = diff / wdo_pts
                iv = np.clip(0.145 + 0.45 * m, 0.08, 0.40)
                liq = np.exp(-380 * (m ** 2)) * 2200
                for tipo, mult in (("Call", 1.3 if m >= 0 else 0.55), ("Put", 1.2 if m <= 0 else 0.55)):
                    oi = max(int(np.random.poisson(liq * mult)), 10)
                    _, delta, gamma = gregas_bs(1.0, wdo_pts, wdo_pts + diff, T, 0.075, tipo, iv)
                    sinal = 1 if tipo == "Call" else -1
                    dolar_reg.append({
                        "Nivel_WDO": int(round((wdo_pts + diff) / 10.0)) * 10, "Tipo": tipo,
                        "Contratos": oi,
                        "GEX": sinal * oi * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                        "DEX": oi * delta * wdo_pts * 10.0 / 1e6
                    })

    return pd.DataFrame(acoes_reg), pd.DataFrame(dolar_reg), fonte_str

col_b1, col_b2 = st.columns([1.2, 2.8])
with col_b1:
    if st.button("🔄 Atualizar Preços Agora (Brapi)"):
        st.cache_data.clear()
with col_b2:
    with st.expander("📂 Subir Arquivo Oficial da B3 (.ZIP COTAHIST ou .CSV Emergência)", expanded=False):
        arq_zip = st.file_uploader("Selecione o .ZIP (COTAHIST) ou .CSV (Posições em Aberto B3):", type=["zip", "csv"], key="up_cockpit")

spots, (ibov_auto, ibov_var), (ifnc_auto, ifnc_var), (wdo_auto, wdo_var), (ewz_auto, ewz_var), usou_brapi = buscar_mercado_global()
tag_api = "Brapi.dev Conectada ✅" if usou_brapi else "Yahoo Finance (Configure BRAPI_TOKEN nos Secrets)"

c_top1, c_top2, c_top3, c_top4 = st.columns(4)
with c_top1:
    win_atual = st.number_input("WIN Futuro (Pts)", value=int(round(ibov_auto * 1.015)), step=50)
with c_top2:
    ibov_atual = st.number_input("IBOV À Vista (Pts)", value=int(round(ibov_auto)), step=100)
with c_top3:
    ifnc_atual = st.number_input("IFNC Bancos (Pts)", value=int(round(ifnc_auto)), step=50)
with c_top4:
    wdo_atual = st.number_input("WDO Dólar (Pts)", value=float(wdo_auto), step=2.5)
    if not acoes_reg:
        np.random.seed(42)
        for ativo, cfg in ATIVOS_B3.items():
            sa = spots[ativo]
            for dte in (4, 15):
                T = dte / 252.0
                for m in np.arange(-0.05, 0.0525, 0.0025):
                    iv = np.clip(cfg["iv"] - 0.3 * m, 0.14, 0.65)
                    liq = np.exp(-25 * (m ** 2)) * (140000 / sa) * cfg["peso"] * 6
                    for tipo, mult in (("Call", 1.25 if m >= 0 else 0.55), ("Put", 1.35 if m <= 0 else 0.50)):
                        oi = max(int(np.random.poisson(liq * mult)), 5)
                        _, delta, gamma = gregas_bs(1.0, sa, sa * (1 + m), T, selic, tipo, iv)
                        sinal = 1 if tipo == "Call" else -1
                        acoes_reg.append({
                            "Ativo": ativo, "Grupo": cfg["grupo"],
                            "Dist_%": m * 100.0, "Tipo": tipo,
                            "Contratos": oi,
                            "GEX": sinal * oi * gamma * (sa ** 2) * 0.01 / 1e6,
                            "DEX": oi * delta * sa / 1e6
                        })

    if not dolar_reg:
        np.random.seed(99)
        passo_5pct = int(round(wdo_pts * 0.05 / 10.0)) * 10
        for dte in (4, 15):
            T = dte / 252.0
            for diff in range(-passo_5pct, passo_5pct + 10, 10):
                m = diff / wdo_pts
                iv = np.clip(0.145 + 0.45 * m, 0.08, 0.40)
                liq = np.exp(-380 * (m ** 2)) * 2200
                for tipo, mult in (("Call", 1.3 if m >= 0 else 0.55), ("Put", 1.2 if m <= 0 else 0.55)):
                    oi = max(int(np.random.poisson(liq * mult)), 10)
                    _, delta, gamma = gregas_bs(1.0, wdo_pts, wdo_pts + diff, T, 0.075, tipo, iv)
                    sinal = 1 if tipo == "Call" else -1
                    dolar_reg.append({
                        "Nivel_WDO": int(round((wdo_pts + diff) / 10.0)) * 10, "Tipo": tipo,
                        "Contratos": oi,
                        "GEX": sinal * oi * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                        "DEX": oi * delta * wdo_pts * 10.0 / 1e6
                    })

    return pd.DataFrame(acoes_reg), pd.DataFrame(dolar_reg), fonte_str

col_b1, col_b2 = st.columns([1.2, 2.8])
with col_b1:
    if st.button("🔄 Atualizar Preços Agora (Brapi)"):
        st.cache_data.clear()
with col_b2:
    with st.expander("📂 Subir Arquivo Oficial da B3 (.ZIP COTAHIST ou .CSV Emergência)", expanded=False):
        arq_zip = st.file_uploader("Selecione o .ZIP (COTAHIST) ou .CSV (Posições em Aberto B3):", type=["zip", "csv"], key="up_cockpit")

spots, (ibov_auto, ibov_var), (ifnc_auto, ifnc_var), (wdo_auto, wdo_var), (ewz_auto, ewz_var), usou_brapi = buscar_mercado_global()
tag_api = "Brapi.dev Conectada ✅" if usou_brapi else "Yahoo Finance (Configure BRAPI_TOKEN nos Secrets)"

c_top1, c_top2, c_top3, c_top4 = st.columns(4)
with c_top1:
    win_atual = st.number_input("WIN Futuro (Pts)", value=int(round(ibov_auto * 1.015)), step=50)
with c_top2:
    ibov_atual = st.number_input("IBOV À Vista (Pts)", value=int(round(ibov_auto)), step=100)
with c_top3:
    ifnc_atual = st.number_input("IFNC Bancos (Pts)", value=int(round(ifnc_auto)), step=50)
with c_top4:
    wdo_atual = st.number_input("WDO Dólar (Pts)", value=float(wdo_auto), step=2.5)
df_acoes, df_dolar, fonte_dados = consolidar_dados_cockpit(spots, wdo_atual, 0.1225, arq_zip)

df_acoes["Nivel_WIN"] = ((win_atual * (1 + df_acoes["Dist_%"] / 100.0)) / 250.0).round(0).astype(int) * 250
df_acoes["Nivel_IBOV"] = ((ibov_atual * (1 + df_acoes["Dist_%"] / 100.0)) / 250.0).round(0).astype(int) * 250

gex_ibov = df_acoes["GEX"].sum()
dex_ibov = df_acoes["DEX"].sum()
cw_win = int(df_acoes[df_acoes["Tipo"] == "Call"].groupby("Nivel_WIN")["GEX"].sum().idxmax())
pw_win = int(df_acoes[df_acoes["Tipo"] == "Put"].groupby("Nivel_WIN")["GEX"].sum().idxmin())
gf_win = int(df_acoes.groupby("Nivel_WIN")["GEX"].sum().abs().idxmin())

cw_ibov = int(df_acoes[df_acoes["Tipo"] == "Call"].groupby("Nivel_IBOV")["GEX"].sum().idxmax())
pw_ibov = int(df_acoes[df_acoes["Tipo"] == "Put"].groupby("Nivel_IBOV")["GEX"].sum().idxmin())
gf_ibov = int(df_acoes.groupby("Nivel_IBOV")["GEX"].sum().abs().idxmin())

df_bancos = df_acoes[df_acoes["Grupo"] == "IFNC"].copy()
df_bancos["Nivel_IFNC"] = ((ifnc_atual * (1 + df_bancos["Dist_%"] / 100.0)) / 50.0).round(0).astype(int) * 50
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
    sinais_lista.append("✅ IBOV/WIN DEX Comprador")
else:
    score_alta -= 1
    sinais_lista.append("🔻 IBOV/WIN DEX Vendedor")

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
    sinais_lista.append(f"✅ EWZ NY US$ {ewz_auto:.2f} ({ewz_var:+.2f}%)")
elif ewz_var < -0.15:
    score_alta -= 1
    sinais_lista.append(f"🔻 EWZ NY US$ {ewz_auto:.2f} ({ewz_var:+.2f}%)")
else:
    sinais_lista.append(f"⚖️ EWZ NY US$ {ewz_auto:.2f} ({ewz_var:+.2f}%)")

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
    <div style="color:#FFFFFF; font-size:1.50rem; font-weight:800; margin:6px 0;">{veredito_txt} (Score: {score_alta:+d} / 4)</div>
    <div style="color:#E2E8F0; font-size:0.95rem; margin-bottom:10px;"><b>Plano de Entrada:</b> {estrategia_txt}</div>
    <div style="font-size:0.85rem; color:#CBD5E1;">{" &nbsp;|&nbsp; ".join(sinais_lista)}</div>
</div>
""".replace(",", "."), unsafe_allow_html=True)

st.markdown("### 📊 MATRIZ UNIFICADA (ORDEM: WIN • IBOV • IFNC • DÓLAR WDO)")

df_resumo = pd.DataFrame([
    {
        "Ativo / Índice": "1. Mini Índice (WIN)",
        "Cotação Atual": f"{win_atual:,} pts".replace(",", "."),
        "Var. Dia": f"{ibov_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_ibov >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_ibov:+.1f} M ({'Compra' if dex_ibov >= 0 else 'Venda'})",
        "Gamma Flip": f"{gf_win:,} pts".replace(",", "."),
        "Call Wall (Teto)": f"{cw_win:,} pts".replace(",", "."),
        "Put Wall (Piso)": f"{pw_win:,} pts".replace(",", "."),
    },
    {
        "Ativo / Índice": "2. IBOV À Vista",
        "Cotação Atual": f"{ibov_atual:,} pts".replace(",", "."),
        "Var. Dia": f"{ibov_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_ibov >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_ibov:+.1f} M ({'Compra' if dex_ibov >= 0 else 'Venda'})",
        "Gamma Flip": f"{gf_ibov:,} pts".replace(",", "."),
        "Call Wall (Teto)": f"{cw_ibov:,} pts".replace(",", "."),
        "Put Wall (Piso)": f"{pw_ibov:,} pts".replace(",", "."),
    },
    {
        "Ativo / Índice": "3. Bancos (IFNC)",
        "Cotação Atual": f"{ifnc_atual:,} pts".replace(",", "."),
        "Var. Dia": f"{ifnc_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_ifnc >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_ifnc:+.1f} M ({'Compra' if dex_ifnc >= 0 else 'Venda'})",
        "Gamma Flip": "—",
        "Call Wall (Teto)": f"{cw_ifnc:,} pts".replace(",", "."),
        "Put Wall (Piso)": f"{pw_ifnc:,} pts".replace(",", "."),
    },
    {
        "Ativo / Índice": "4. Dólar Futuro (WDO)",
        "Cotação Atual": f"{wdo_atual:,.1f} pts",
        "Var. Dia": f"{wdo_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_wdo >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_wdo:+.1f} M ({'Compra' if dex_wdo >= 0 else 'Venda'})",
        "Gamma Flip": f"{gf_wdo} pts",
        "Call Wall (Teto)": f"{cw_wdo} pts",
        "Put Wall (Piso)": f"{pw_wdo} pts",
    }
])

st.dataframe(df_resumo, use_container_width=True, hide_index=True, height=195)
df_acoes, df_dolar, fonte_dados = consolidar_dados_cockpit(spots, wdo_atual, 0.1225, arq_zip)

df_acoes["Nivel_WIN"] = ((win_atual * (1 + df_acoes["Dist_%"] / 100.0)) / 250.0).round(0).astype(int) * 250
df_acoes["Nivel_IBOV"] = ((ibov_atual * (1 + df_acoes["Dist_%"] / 100.0)) / 250.0).round(0).astype(int) * 250

gex_ibov = df_acoes["GEX"].sum()
dex_ibov = df_acoes["DEX"].sum()
cw_win = int(df_acoes[df_acoes["Tipo"] == "Call"].groupby("Nivel_WIN")["GEX"].sum().idxmax())
pw_win = int(df_acoes[df_acoes["Tipo"] == "Put"].groupby("Nivel_WIN")["GEX"].sum().idxmin())
gf_win = int(df_acoes.groupby("Nivel_WIN")["GEX"].sum().abs().idxmin())

cw_ibov = int(df_acoes[df_acoes["Tipo"] == "Call"].groupby("Nivel_IBOV")["GEX"].sum().idxmax())
pw_ibov = int(df_acoes[df_acoes["Tipo"] == "Put"].groupby("Nivel_IBOV")["GEX"].sum().idxmin())
gf_ibov = int(df_acoes.groupby("Nivel_IBOV")["GEX"].sum().abs().idxmin())

df_bancos = df_acoes[df_acoes["Grupo"] == "IFNC"].copy()
df_bancos["Nivel_IFNC"] = ((ifnc_atual * (1 + df_bancos["Dist_%"] / 100.0)) / 50.0).round(0).astype(int) * 50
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
    sinais_lista.append("✅ IBOV/WIN DEX Comprador")
else:
    score_alta -= 1
    sinais_lista.append("🔻 IBOV/WIN DEX Vendedor")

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
    sinais_lista.append(f"✅ EWZ NY US$ {ewz_auto:.2f} ({ewz_var:+.2f}%)")
elif ewz_var < -0.15:
    score_alta -= 1
    sinais_lista.append(f"🔻 EWZ NY US$ {ewz_auto:.2f} ({ewz_var:+.2f}%)")
else:
    sinais_lista.append(f"⚖️ EWZ NY US$ {ewz_auto:.2f} ({ewz_var:+.2f}%)")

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
    <div style="color:#FFFFFF; font-size:1.50rem; font-weight:800; margin:6px 0;">{veredito_txt} (Score: {score_alta:+d} / 4)</div>
    <div style="color:#E2E8F0; font-size:0.95rem; margin-bottom:10px;"><b>Plano de Entrada:</b> {estrategia_txt}</div>
    <div style="font-size:0.85rem; color:#CBD5E1;">{" &nbsp;|&nbsp; ".join(sinais_lista)}</div>
</div>
""".replace(",", "."), unsafe_allow_html=True)

st.markdown("### 📊 MATRIZ UNIFICADA (ORDEM: WIN • IBOV • IFNC • DÓLAR WDO)")

df_resumo = pd.DataFrame([
    {
        "Ativo / Índice": "1. Mini Índice (WIN)",
        "Cotação Atual": f"{win_atual:,} pts".replace(",", "."),
        "Var. Dia": f"{ibov_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_ibov >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_ibov:+.1f} M ({'Compra' if dex_ibov >= 0 else 'Venda'})",
        "Gamma Flip": f"{gf_win:,} pts".replace(",", "."),
        "Call Wall (Teto)": f"{cw_win:,} pts".replace(",", "."),
        "Put Wall (Piso)": f"{pw_win:,} pts".replace(",", "."),
    },
    {
        "Ativo / Índice": "2. IBOV À Vista",
        "Cotação Atual": f"{ibov_atual:,} pts".replace(",", "."),
        "Var. Dia": f"{ibov_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_ibov >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_ibov:+.1f} M ({'Compra' if dex_ibov >= 0 else 'Venda'})",
        "Gamma Flip": f"{gf_ibov:,} pts".replace(",", "."),
        "Call Wall (Teto)": f"{cw_ibov:,} pts".replace(",", "."),
        "Put Wall (Piso)": f"{pw_ibov:,} pts".replace(",", "."),
    },
    {
        "Ativo / Índice": "3. Bancos (IFNC)",
        "Cotação Atual": f"{ifnc_atual:,} pts".replace(",", "."),
        "Var. Dia": f"{ifnc_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_ifnc >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_ifnc:+.1f} M ({'Compra' if dex_ifnc >= 0 else 'Venda'})",
        "Gamma Flip": "—",
        "Call Wall (Teto)": f"{cw_ifnc:,} pts".replace(",", "."),
        "Put Wall (Piso)": f"{pw_ifnc:,} pts".replace(",", "."),
    },
    {
        "Ativo / Índice": "4. Dólar Futuro (WDO)",
        "Cotação Atual": f"{wdo_atual:,.1f} pts",
        "Var. Dia": f"{wdo_var:+.2f}%",
        "Regime Gama (GEX)": "🟢 Long Gamma (Travado)" if gex_wdo >= 0 else "🔴 Short Gamma (Volátil)",
        "Fluxo Delta (DEX)": f"R$ {dex_wdo:+.1f} M ({'Compra' if dex_wdo >= 0 else 'Venda'})",
        "Gamma Flip": f"{gf_wdo} pts",
        "Call Wall (Teto)": f"{cw_wdo} pts",
        "Put Wall (Piso)": f"{pw_wdo} pts",
    }
])

st.dataframe(df_resumo, use_container_width=True, hide_index=True, height=195)
st.write("")
st.markdown("### 🎯 MAPA GRAFICO DE STRIKES (±5% ACIMA E ABAIXO DO SPOT • INCLUI BAIXO VOLUME)")
st.caption("Ordem: 1. WIN  |  2. IBOV  |  3. IFNC  |  4. DÓLAR (WDO). Barras largas: DEX (Verde/Laranja) • Barras finas: GEX (Roxo/Amarelo) • Linha Azul: Spot Atual.")

def fmt_k_m(v):
    return f"{v:+.2f}M".replace(".", ",") if abs(v) >= 0.1 else f"{v*1000:+.0f}K"

def plotar_grafico_strikes_5pct(df_base, col_nivel, spot_ref, titulo_graf, fmt_y="{:,.0f}"):
    lim_inf = spot_ref * 0.95
    lim_sup = spot_ref * 1.05
    sub_r = df_base[df_base[col_nivel].between(lim_inf, lim_sup)]

    grp_s = sub_r.groupby(col_nivel).agg(
        Contratos=("Contratos", "sum"),
        GEX=("GEX", "sum"),
        DEX=("DEX", "sum")
    ).reset_index().sort_values(col_nivel, ascending=True)

    if grp_s.empty:
        return go.Figure()

    y_labels = [fmt_y.format(nv).replace(",", ".") for nv in grp_s[col_nivel]]
    spot_idx = int(np.abs(grp_s[col_nivel] - spot_ref).argmin())
    spot_txt = f"SPOT: {fmt_y.format(spot_ref).replace(',', '.')}"

    max_x = max(grp_s["DEX"].abs().max(), grp_s["GEX"].abs().max(), 0.2) * 2.35

    anotacoes = []
    for idx_y, (_, r) in enumerate(grp_s.iterrows()):
        dv, gv = float(r["DEX"]), float(r["GEX"])
        ponta = dv if abs(dv) >= abs(gv) else gv
        lado_pos = ponta >= 0
        txt_val = f"<b>{fmt_k_m(dv)}</b> <span style='color:#CBD5E1;'>({fmt_k_m(gv)})</span>"
        offset_x = ponta + (max_x * 0.03) if lado_pos else ponta - (max_x * 0.03)
        anotacoes.append(dict(
            x=offset_x, y=idx_y, text=txt_val,
            xanchor="left" if lado_pos else "right",
            yanchor="middle", showarrow=False,
            font=dict(size=11, color="#FFFFFF")
        ))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=y_labels, x=grp_s["DEX"], orientation="h", name="DEX",
        marker_color=["rgba(0, 230, 118, 0.32)" if v >= 0 else "rgba(255, 145, 0, 0.32)" for v in grp_s["DEX"]]
    ))
    fig.add_trace(go.Bar(
        y=y_labels, x=grp_s["GEX"], orientation="h", name="GEX", width=0.45,
        marker_color=["#AA00FF" if v >= 0 else "#FFD600" for v in grp_s["GEX"]]
    ))
    fig.add_hline(
        y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2,
        annotation_text=spot_txt, annotation_position="top left",
        annotation_font=dict(color="#00E5FF", size=11)
    )
    fig.update_layout(
        title=dict(text=titulo_graf, font=dict(size=14, color="#FFFFFF")),
        paper_bgcolor="#090C10", plot_bgcolor="#0D1117",
        font=dict(color="#F8FAFC", size=12),
        barmode="overlay", showlegend=False, height=680,
        xaxis=dict(range=[-max_x, max_x], gridcolor="#1C2128", zerolinecolor="#475569", tickfont=dict(size=11, color="#CBD5E1")),
        yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=11, color="#FFFFFF")),
        annotations=anotacoes,
        margin=dict(l=72, r=20, t=45, b=25)
    )
    return fig

g_row1_c1, g_row1_c2 = st.columns(2)
with g_row1_c1:
    st.plotly_chart(plotar_grafico_strikes_5pct(df_acoes, "Nivel_WIN", win_atual, "1️⃣ WIN FUTURO (±5%) • DEX (GEX)", "{:,.0f}"), use_container_width=True)

with g_row1_c2:
    st.plotly_chart(plotar_grafico_strikes_5pct(df_acoes, "Nivel_IBOV", ibov_atual, "2️⃣ IBOV À VISTA (±5%) • DEX (GEX)", "{:,.0f}"), use_container_width=True)

g_row2_c1, g_row2_c2 = st.columns(2)
with g_row2_c1:
    st.plotly_chart(plotar_grafico_strikes_5pct(df_bancos, "Nivel_IFNC", ifnc_atual, "3️⃣ IFNC BANCOS (±5%) • DEX (GEX)", "{:,.0f}"), use_container_width=True)

with g_row2_c2:
    st.plotly_chart(plotar_grafico_strikes_5pct(df_dolar, "Nivel_WDO", wdo_atual, "4️⃣ DÓLAR FUTURO WDO (±5%) • DEX (GEX)", "{:.0f}"), use_container_width=True)

st.markdown("""
<div style="background-color:#11161D; border:1px solid #232A34; border-radius:8px; padding:12px 16px; margin-bottom:14px; font-size:0.83rem;">
<b style="color:#00E5FF;">📖 LEITURA DOS 4 GRAFICOS ACIMA:</b> &nbsp;
• <b>1º Numero (Branco) & Barra Larga:</b> <b>DEX</b> (Verde = Compra institucional / Laranja = Venda institucional). &nbsp;|&nbsp;
• <b>2º Numero (Parenteses) & Barra Fina:</b> <b>GEX</b> (Roxo = <i>Long Gamma</i> trava o preco / Amarelo = <i>Short Gamma</i> acelera rompimento). &nbsp;|&nbsp;
• <b>Linha Pontilhada Azul:</b> Cotacao atual do ativo.
</div>
""", unsafe_allow_html=True)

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
st.write("")
st.markdown("### 🎯 MAPA GRAFICO DE STRIKES (±5% ACIMA E ABAIXO DO SPOT • INCLUI BAIXO VOLUME)")
st.caption("Ordem: 1. WIN  |  2. IBOV  |  3. IFNC  |  4. DÓLAR (WDO). Barras largas: DEX (Verde/Laranja) • Barras finas: GEX (Roxo/Amarelo) • Linha Azul: Spot Atual.")

def fmt_k_m(v):
    return f"{v:+.2f}M".replace(".", ",") if abs(v) >= 0.1 else f"{v*1000:+.0f}K"

def plotar_grafico_strikes_5pct(df_base, col_nivel, spot_ref, titulo_graf, fmt_y="{:,.0f}"):
    lim_inf = spot_ref * 0.95
    lim_sup = spot_ref * 1.05
    sub_r = df_base[df_base[col_nivel].between(lim_inf, lim_sup)]

    grp_s = sub_r.groupby(col_nivel).agg(
        Contratos=("Contratos", "sum"),
        GEX=("GEX", "sum"),
        DEX=("DEX", "sum")
    ).reset_index().sort_values(col_nivel, ascending=True)

    if grp_s.empty:
        return go.Figure()

    y_labels = [fmt_y.format(nv).replace(",", ".") for nv in grp_s[col_nivel]]
    spot_idx = int(np.abs(grp_s[col_nivel] - spot_ref).argmin())
    spot_txt = f"SPOT: {fmt_y.format(spot_ref).replace(',', '.')}"

    max_x = max(grp_s["DEX"].abs().max(), grp_s["GEX"].abs().max(), 0.2) * 2.35

    anotacoes = []
    for idx_y, (_, r) in enumerate(grp_s.iterrows()):
        dv, gv = float(r["DEX"]), float(r["GEX"])
        ponta = dv if abs(dv) >= abs(gv) else gv
        lado_pos = ponta >= 0
        txt_val = f"<b>{fmt_k_m(dv)}</b> <span style='color:#CBD5E1;'>({fmt_k_m(gv)})</span>"
        offset_x = ponta + (max_x * 0.03) if lado_pos else ponta - (max_x * 0.03)
        anotacoes.append(dict(
            x=offset_x, y=idx_y, text=txt_val,
            xanchor="left" if lado_pos else "right",
            yanchor="middle", showarrow=False,
            font=dict(size=11, color="#FFFFFF")
        ))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=y_labels, x=grp_s["DEX"], orientation="h", name="DEX",
        marker_color=["rgba(0, 230, 118, 0.32)" if v >= 0 else "rgba(255, 145, 0, 0.32)" for v in grp_s["DEX"]]
    ))
    fig.add_trace(go.Bar(
        y=y_labels, x=grp_s["GEX"], orientation="h", name="GEX", width=0.45,
        marker_color=["#AA00FF" if v >= 0 else "#FFD600" for v in grp_s["GEX"]]
    ))
    fig.add_hline(
        y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2,
        annotation_text=spot_txt, annotation_position="top left",
        annotation_font=dict(color="#00E5FF", size=11)
    )
    fig.update_layout(
        title=dict(text=titulo_graf, font=dict(size=14, color="#FFFFFF")),
        paper_bgcolor="#090C10", plot_bgcolor="#0D1117",
        font=dict(color="#F8FAFC", size=12),
        barmode="overlay", showlegend=False, height=680,
        xaxis=dict(range=[-max_x, max_x], gridcolor="#1C2128", zerolinecolor="#475569", tickfont=dict(size=11, color="#CBD5E1")),
        yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=11, color="#FFFFFF")),
        annotations=anotacoes,
        margin=dict(l=72, r=20, t=45, b=25)
    )
    return fig

g_row1_c1, g_row1_c2 = st.columns(2)
with g_row1_c1:
    st.plotly_chart(plotar_grafico_strikes_5pct(df_acoes, "Nivel_WIN", win_atual, "1️⃣ WIN FUTURO (±5%) • DEX (GEX)", "{:,.0f}"), use_container_width=True)

with g_row1_c2:
    st.plotly_chart(plotar_grafico_strikes_5pct(df_acoes, "Nivel_IBOV", ibov_atual, "2️⃣ IBOV À VISTA (±5%) • DEX (GEX)", "{:,.0f}"), use_container_width=True)

g_row2_c1, g_row2_c2 = st.columns(2)
with g_row2_c1:
    st.plotly_chart(plotar_grafico_strikes_5pct(df_bancos, "Nivel_IFNC", ifnc_atual, "3️⃣ IFNC BANCOS (±5%) • DEX (GEX)", "{:,.0f}"), use_container_width=True)

with g_row2_c2:
    st.plotly_chart(plotar_grafico_strikes_5pct(df_dolar, "Nivel_WDO", wdo_atual, "4️⃣ DÓLAR FUTURO WDO (±5%) • DEX (GEX)", "{:.0f}"), use_container_width=True)

st.markdown("""
<div style="background-color:#11161D; border:1px solid #232A34; border-radius:8px; padding:12px 16px; margin-bottom:14px; font-size:0.83rem;">
<b style="color:#00E5FF;">📖 LEITURA DOS 4 GRAFICOS ACIMA:</b> &nbsp;
• <b>1º Numero (Branco) & Barra Larga:</b> <b>DEX</b> (Verde = Compra institucional / Laranja = Venda institucional). &nbsp;|&nbsp;
• <b>2º Numero (Parenteses) & Barra Fina:</b> <b>GEX</b> (Roxo = <i>Long Gamma</i> trava o preco / Amarelo = <i>Short Gamma</i> acelera rompimento). &nbsp;|&nbsp;
• <b>Linha Pontilhada Azul:</b> Cotacao atual do ativo.
</div>
""", unsafe_allow_html=True)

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
