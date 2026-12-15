import io
import re
import zipfile
import requests
import streamlit as st
import pandas as pd
import numpy as np
from pypdf import PdfReader
from scipy.stats import norm
from scipy.optimize import brentq
import plotly.graph_objects as go
import yfinance as yf

st.set_page_config(page_title="Cockpit Confluência B3 • WIN / IBOV / IFNC / WDO", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .stApp { background-color: #090C10; color: #E2E8F0; }
    label[data-testid="stWidgetLabel"] p { color: #E2E8F0 !important; font-weight: 600 !important; }
    div[role="radiogroup"] label p { color: #FFFFFF !important; font-weight: 600 !important; }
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
    vars_pct = {}
    token_brapi = st.secrets.get("BRAPI_TOKEN", "").strip()
    usou_brapi = False
    base_brapi = "/".join(["https://brapi.dev", "api", "quote"])

    if token_brapi:
        for tk in ATIVOS_B3.keys():
            try:
                r = requests.get(f"{base_brapi}/{tk}?token={token_brapi}", timeout=6)
                if r.status_code == 200:
                    res = r.json().get("results", [])
                    if res:
                        px = float(res[0].get("regularMarketPrice") or 0)
                        chg = float(res[0].get("regularMarketChangePercent") or 0)
                        if px > 0:
                            spots[tk] = px
                            vars_pct[tk] = chg
                            usou_brapi = True
            except Exception:
                pass

    for tk, cfg in ATIVOS_B3.items():
        if tk not in spots or spots[tk] <= 0:
            try:
                h = yf.Ticker(cfg["yf"]).history(period="5d")
                if len(h) >= 2:
                    ult = float(h["Close"].iloc[-1])
                    ant = float(h["Close"].iloc[-2])
                    spots[tk] = ult
                    vars_pct[tk] = ((ult / ant) - 1.0) * 100.0
                elif len(h) == 1:
                    spots[tk] = float(h["Close"].iloc[-1])
                    vars_pct[tk] = 0.0
                else:
                    spots[tk] = cfg["spot_fb"]
                    vars_pct[tk] = 0.0
            except Exception:
                spots[tk] = cfg["spot_fb"]
                vars_pct[tk] = 0.0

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

    ibov_p, ibov_v = pegar_indice("^BVSP", 163550.0)
    usd_p, usd_v = pegar_indice("USDBRL=X", 5.775)
    ewz_p, ewz_v = pegar_indice("EWZ", 28.50)

    ifnc_p, ifnc_v = pegar_indice("^IFNC", 0.0)
    if ifnc_p <= 1000:
        bancos_ifnc = [k for k, v in ATIVOS_B3.items() if v["grupo"] == "IFNC"]
        var_pond = sum(vars_pct.get(b, 0.0) * ATIVOS_B3[b]["peso"] for b in bancos_ifnc)
        ifnc_v = var_pond
        ifnc_p = round(16300.0 * (1.0 + var_pond / 100.0), 0)

    return spots, (ibov_p, ibov_v), (ifnc_p, ifnc_v), (round(usd_p * 1000.0, 1), usd_v), (ewz_p, ewz_v), usou_brapi
def _ler_lista_arquivos_b3(lista_arqs, spots, wdo_pts, selic, filtro_modo):
    hoje = pd.Timestamp.today().normalize()
    acoes_out = []
    dolar_out = []
    lidos = []
    mapa_pref = {k[:4]: k for k in ATIVOS_B3.keys()}
    mapa_pref["BOVB"] = "BOVA11"
    mapa_pref["BOV1"] = "BOVA11"

    def aceita_acao(ativo_nome):
        if filtro_modo == "IFNC":
            return ATIVOS_B3[ativo_nome]["grupo"] == "IFNC"
        if filtro_modo == "IBOV":
            return True
        return False

    for arq in (lista_arqs or []):
        if arq is None:
            continue
        nome_arq = arq.name.upper()
        arq.seek(0)
        ativo_por_nome = next((k for k in ATIVOS_B3.keys() if k[:4] in nome_arq), None)
        antes_a, antes_d = len(acoes_out), len(dolar_out)

        if nome_arq.endswith(".ZIP"):
            with zipfile.ZipFile(io.BytesIO(arq.read())) as z:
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
                tot_neg = int(linha[147:152])
                qtd_titulos = int(linha[152:170])
                strike = int(linha[188:201]) / 100.0
                venc_str = linha[202:210].strip()

                if tp_m == "010" and tk in ATIVOS_B3:
                    spots_fech[tk] = premio

                if tp_m in ("070", "080"):
                    venc = pd.to_datetime(venc_str, format="%Y%m%d")
                    dte = max(int(np.busday_count(hoje.date(), venc.date())), 1)
                    if dte > 75:
                        continue
                    T = dte / 252.0
                    tipo = "Call" if tp_m == "070" else "Put"
                    sinal = 1 if tipo == "Call" else -1
                    qtd_efetiva = max(qtd_titulos, tot_neg * 100, 100)
                    pref = tk[:4]

                    if filtro_modo in ("IBOV", "IFNC") and pref in mapa_pref:
                        ativo = mapa_pref[pref]
                        if aceita_acao(ativo):
                            sa = spots.get(ativo, 0)
                            sf = spots_fech.get(ativo, sa)
                            if sa > 0 and abs((strike / sa) - 1.0) <= 0.085:
                                _, delta, gamma = gregas_bs(max(premio, 0.01), sf, strike, T, selic, tipo, ATIVOS_B3[ativo]["iv"])
                                acoes_out.append({
                                    "Ativo": ativo,
                                    "Grupo": "IFNC" if filtro_modo == "IFNC" else ATIVOS_B3[ativo]["grupo"],
                                    "Dist_%": ((strike / sa) - 1.0) * 100.0,
                                    "Tipo": tipo,
                                    "Contratos": qtd_efetiva,
                                    "GEX": sinal * qtd_efetiva * gamma * (sa ** 2) * 0.01 / 1e6,
                                    "DEX": qtd_efetiva * delta * sa / 1e6
                                })
                    elif filtro_modo == "WDO" and (tk.startswith("DOL") or tk.startswith("WDO")) and strike > 3000 and abs((strike / wdo_pts) - 1.0) <= 0.085:
                        _, delta, gamma = gregas_bs(max(premio, 0.5), wdo_pts, strike, T, 0.075, tipo, 0.145)
                        dolar_out.append({
                            "Nivel_WDO": int(round(strike / 10.0)) * 10,
                            "Tipo": tipo,
                            "Contratos": qtd_efetiva,
                            "GEX": sinal * qtd_efetiva * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                            "DEX": qtd_efetiva * delta * wdo_pts * 10.0 / 1e6
                        })
            if len(acoes_out) > antes_a or len(dolar_out) > antes_d:
                lidos.append(f"{filtro_modo}:ZIP({data_arq})")
        elif nome_arq.endswith(".CSV"):
            raw_bytes = arq.read()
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

            if col_st:
                for _, row in df_csv.iterrows():
                    tk = str(row[col_tk]).strip().upper() if col_tk else ""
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
                    if dte > 75:
                        continue

                    T = dte / 252.0
                    tipo = inferir_tipo_b3(tk, row[col_tp] if col_tp else "")
                    sinal = 1 if tipo == "Call" else -1
                    qtd_efetiva = max(vol, 1)
                    pref = tk[:4]
                    ativo = mapa_pref.get(pref, ativo_por_nome)

                    if filtro_modo in ("IBOV", "IFNC") and ativo is not None and aceita_acao(ativo):
                        sa = spots.get(ativo, 0)
                        if sa > 0 and abs((strike / sa) - 1.0) <= 0.085:
                            _, delta, gamma = gregas_bs(premio, sa, strike, T, selic, tipo, ATIVOS_B3[ativo]["iv"])
                            acoes_out.append({
                                "Ativo": ativo,
                                "Grupo": "IFNC" if filtro_modo == "IFNC" else ATIVOS_B3[ativo]["grupo"],
                                "Dist_%": ((strike / sa) - 1.0) * 100.0,
                                "Tipo": tipo,
                                "Contratos": vol,
                                "GEX": sinal * qtd_efetiva * gamma * (sa ** 2) * 0.01 / 1e6,
                                "DEX": qtd_efetiva * delta * sa / 1e6
                            })
                    elif filtro_modo == "WDO" and strike > 3000 and abs((strike / wdo_pts) - 1.0) <= 0.085:
                        _, delta, gamma = gregas_bs(max(premio, 0.5), wdo_pts, strike, T, 0.075, tipo, 0.145)
                        dolar_out.append({
                            "Nivel_WDO": int(round(strike / 10.0)) * 10,
                            "Tipo": tipo,
                            "Contratos": vol,
                            "GEX": sinal * qtd_efetiva * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                            "DEX": qtd_efetiva * delta * wdo_pts * 10.0 / 1e6
                        })
            if len(acoes_out) > antes_a or len(dolar_out) > antes_d:
                lidos.append(f"{filtro_modo}:{arq.name}")
        elif nome_arq.endswith(".PDF"):
            reader = PdfReader(io.BytesIO(arq.read()))
            texto_pdf = "\n".join(page.extract_text() or "" for page in reader.pages)
            padrao_opt = re.compile(r"\b([A-Z]{4}[A-X]\d{1,3}|DOL[A-X]\d{1,4}|WDO[A-X]\d{1,4})\b[^\n]*?(\d{1,4}[.,]\d{2})[^\n]*?(\d[\d.]*)")

            for match in padrao_opt.finditer(texto_pdf.upper()):
                tk = match.group(1)
                try:
                    strike = float(match.group(2).replace(".", "").replace(",", ".")) if "," in match.group(2) else float(match.group(2))
                    vol = int(match.group(3).replace(".", ""))
                except Exception:
                    continue
                if strike <= 0:
                    continue

                T = 12 / 252.0
                tipo = inferir_tipo_b3(tk)
                sinal = 1 if tipo == "Call" else -1
                qtd_efetiva = max(vol, 1)
                pref = tk[:4]

                if filtro_modo in ("IBOV", "IFNC") and pref in mapa_pref:
                    ativo = mapa_pref[pref]
                    if aceita_acao(ativo):
                        sa = spots.get(ativo, 0)
                        if sa > 0 and abs((strike / sa) - 1.0) <= 0.085:
                            _, delta, gamma = gregas_bs(0.5, sa, strike, T, selic, tipo, ATIVOS_B3[ativo]["iv"])
                            acoes_out.append({
                                "Ativo": ativo,
                                "Grupo": "IFNC" if filtro_modo == "IFNC" else ATIVOS_B3[ativo]["grupo"],
                                "Dist_%": ((strike / sa) - 1.0) * 100.0,
                                "Tipo": tipo,
                                "Contratos": vol,
                                "GEX": sinal * qtd_efetiva * gamma * (sa ** 2) * 0.01 / 1e6,
                                "DEX": qtd_efetiva * delta * sa / 1e6
                            })
                elif filtro_modo == "WDO" and (tk.startswith("DOL") or tk.startswith("WDO")) and strike > 3000 and abs((strike / wdo_pts) - 1.0) <= 0.085:
                    _, delta, gamma = gregas_bs(1.0, wdo_pts, strike, T, 0.075, tipo, 0.145)
                    dolar_out.append({
                        "Nivel_WDO": int(round(strike / 10.0)) * 10,
                        "Tipo": tipo,
                        "Contratos": vol,
                        "GEX": sinal * qtd_efetiva * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                        "DEX": qtd_efetiva * delta * wdo_pts * 10.0 / 1e6
                    })
            if len(acoes_out) > antes_a or len(dolar_out) > antes_d:
                lidos.append(f"{filtro_modo}:{arq.name}")

    return acoes_out, dolar_out, lidos

def consolidar_dados_cockpit(spots, wdo_pts, selic, arquivo_upload=None):
    if isinstance(arquivo_upload, dict):
        arqs_ibov = arquivo_upload.get("IBOV") or []
        arqs_ifnc = arquivo_upload.get("IFNC") or []
        arqs_wdo = arquivo_upload.get("WDO") or []
    elif arquivo_upload is None:
        arqs_ibov, arqs_ifnc, arqs_wdo = [], [], []
    elif isinstance(arquivo_upload, (list, tuple)):
        arqs_ibov = [a for a in arquivo_upload if a is not None]
        arqs_ifnc = []
        arqs_wdo = [a for a in arquivo_upload if a is not None]
    else:
        arqs_ibov = [arquivo_upload]
        arqs_ifnc = []
        arqs_wdo = [arquivo_upload]

    acoes_ibov, _, l_ibov = _ler_lista_arquivos_b3(arqs_ibov, spots, wdo_pts, selic, "IBOV")
    acoes_ifnc, _, l_ifnc = _ler_lista_arquivos_b3(arqs_ifnc, spots, wdo_pts, selic, "IFNC")
    _, dolar_reg, l_wdo = _ler_lista_arquivos_b3(arqs_wdo, spots, wdo_pts, selic, "WDO")

    if acoes_ifnc:
        acoes_reg = [r for r in acoes_ibov if r["Grupo"] != "IFNC"] + acoes_ifnc
    else:
        acoes_reg = acoes_ibov

    fontes_lidas = l_ibov + l_ifnc + l_wdo
    fonte_str = "B3 Compilado: " + " | ".join(fontes_lidas[:4]) if fontes_lidas else "Modelo Quantitativo + Live"

    if not acoes_reg:
        np.random.seed(42)
        for ativo, cfg in ATIVOS_B3.items():
            sa = spots[ativo]
            for dte in (4, 15):
                T = dte / 252.0
                for m in np.arange(-0.08, 0.0825, 0.005):
                    iv = np.clip(cfg["iv"] - 0.3 * m, 0.14, 0.65)
                    liq = np.exp(-25 * (m ** 2)) * (140000 / sa) * cfg["peso"] * 6
                    for tipo, mult in (("Call", 1.25 if m >= 0 else 0.55), ("Put", 1.35 if m <= 0 else 0.50)):
                        oi = max(int(np.random.poisson(liq * mult)), 5)
                        _, delta, gamma = gregas_bs(1.0, sa, sa * (1 + m), T, selic, tipo, iv)
                        sinal = 1 if tipo == "Call" else -1
                        acoes_reg.append({
                            "Ativo": ativo,
                            "Grupo": cfg["grupo"],
                            "Dist_%": m * 100.0,
                            "Tipo": tipo,
                            "Contratos": oi,
                            "GEX": sinal * oi * gamma * (sa ** 2) * 0.01 / 1e6,
                            "DEX": oi * delta * sa / 1e6
                        })

    if not dolar_reg:
        np.random.seed(99)
        passo_8pct = int(round(wdo_pts * 0.08 / 10.0)) * 10
        for dte in (4, 15):
            T = dte / 252.0
            for diff in range(-passo_8pct, passo_8pct + 10, 10):
                m = diff / wdo_pts
                iv = np.clip(0.145 + 0.45 * m, 0.08, 0.40)
                liq = np.exp(-380 * (m ** 2)) * 2200
                for tipo, mult in (("Call", 1.3 if m >= 0 else 0.55), ("Put", 1.2 if m <= 0 else 0.55)):
                    oi = max(int(np.random.poisson(liq * mult)), 10)
                    _, delta, gamma = gregas_bs(1.0, wdo_pts, wdo_pts + diff, T, 0.075, tipo, iv)
                    sinal = 1 if tipo == "Call" else -1
                    dolar_reg.append({
                        "Nivel_WDO": int(round((wdo_pts + diff) / 10.0)) * 10,
                        "Tipo": tipo,
                        "Contratos": oi,
                        "GEX": sinal * oi * gamma * (wdo_pts ** 2) * 0.01 * 10.0 / 1e6,
                        "DEX": oi * delta * wdo_pts * 10.0 / 1e6
                    })

    return pd.DataFrame(acoes_reg), pd.DataFrame(dolar_reg), fonte_str
if st.button("🔄 Atualizar Preços Agora (Brapi)"):
    st.cache_data.clear()

with st.expander("📂 Subir e Compilar Arquivos da B3 por Grupo (IBOV→WIN • IFNC • Dólar WDO)", expanded=True):
    up_c1, up_c2, up_c3 = st.columns(3)
    with up_c1:
        arqs_ibov = st.file_uploader("1️⃣ Arquivo(s) IBOV (já converte p/ WIN):", type=["zip", "csv", "pdf"], accept_multiple_files=True, key="up_grupo_ibov")
    with up_c2:
        arqs_ifnc = st.file_uploader("2️⃣ Arquivo(s) IFNC (Bancos):", type=["zip", "csv", "pdf"], accept_multiple_files=True, key="up_grupo_ifnc")
    with up_c3:
        arqs_wdo = st.file_uploader("3️⃣ Arquivo(s) Dólar (DOL / WDO):", type=["zip", "csv", "pdf"], accept_multiple_files=True, key="up_grupo_wdo")
    compilar_btn = st.button("⚙️ Ler e Compilar Arquivos Enviados")

pacote_arqs = {"IBOV": arqs_ibov, "IFNC": arqs_ifnc, "WDO": arqs_wdo}
if compilar_btn:
    st.session_state["pacote_compilado"] = pacote_arqs
pacote_ativo = st.session_state.get("pacote_compilado", pacote_arqs)

spots, (ibov_auto, ibov_var), (ifnc_auto, ifnc_var), (wdo_auto, wdo_var), (ewz_auto, ewz_var), usou_brapi = buscar_mercado_global()
tag_api = "Brapi.dev Conectada ✅" if usou_brapi else "Yahoo Finance (Configure BRAPI_TOKEN nos Secrets)"

c_top1, c_top2, c_top3, c_top4 = st.columns(4)
with c_top1:
    win_atual = st.number_input("WIN Futuro (Pts)", value=int(round(ibov_auto)), step=50)
with c_top2:
    ibov_atual = st.number_input("IBOV À Vista (Pts)", value=int(round(ibov_auto)), step=100)
with c_top3:
    ifnc_atual = st.number_input("IFNC Bancos (Pts)", value=int(round(ifnc_auto)), step=50)
with c_top4:
    wdo_atual = st.number_input("WDO Dólar (Pts)", value=float(wdo_auto), step=2.5)

df_acoes, df_dolar, fonte_dados = consolidar_dados_cockpit(spots, wdo_atual, 0.1225, pacote_ativo)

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
st.markdown("### 🎯 MAPA GRAFICO DE STRIKES (±8% ACIMA E ABAIXO DO SPOT • INCLUI BAIXO VOLUME)")
st.caption("Ordem: 1. WIN  |  2. IBOV  |  3. IFNC  |  4. DÓLAR (WDO). Barras largas: DEX (Verde/Laranja) • Barras finas: GEX (Roxo/Amarelo) • Linha Azul: Spot Atual.")

def fmt_k_m(v):
    return f"{v:+.2f}M".replace(".", ",") if abs(v) >= 0.1 else f"{v*1000:+.0f}K"

def plotar_grafico_strikes_8pct(df_base, col_nivel, spot_ref, titulo_graf, fmt_y="{:,.0f}"):
    lim_inf = spot_ref * 0.92
    lim_sup = spot_ref * 1.08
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

    p92_d = float(np.percentile(grp_s["DEX"].abs(), 92))
    p92_g = float(np.percentile(grp_s["GEX"].abs(), 92))
    max_x = max(p92_d, p92_g, 0.5) * 2.45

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
            font=dict(size=10, color="#FFFFFF")
        ))

    fig = go.Figure()
    fig.add_trace(go.Bar(y=y_labels, x=grp_s["DEX"], orientation="h", name="DEX", marker_color=["rgba(0, 230, 118, 0.32)" if v >= 0 else "rgba(255, 145, 0, 0.32)" for v in grp_s["DEX"]]))
    fig.add_trace(go.Bar(y=y_labels, x=grp_s["GEX"], orientation="h", name="GEX", width=0.45, marker_color=["#AA00FF" if v >= 0 else "#FFD600" for v in grp_s["GEX"]]))
    fig.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig.update_layout(
        title=dict(text=titulo_graf, font=dict(size=14, color="#FFFFFF")),
        paper_bgcolor="#090C10", plot_bgcolor="#0D1117", font=dict(color="#F8FAFC", size=12),
        barmode="overlay", showlegend=False, height=820,
        xaxis=dict(range=[-max_x, max_x], gridcolor="#1C2128", zerolinecolor="#475569", tickfont=dict(size=11, color="#CBD5E1")),
        yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=10, color="#FFFFFF")),
        annotations=anotacoes, margin=dict(l=72, r=20, t=45, b=25)
    )
    return fig

g_row1_c1, g_row1_c2 = st.columns(2)
with g_row1_c1:
    st.plotly_chart(plotar_grafico_strikes_8pct(df_acoes, "Nivel_WIN", win_atual, "1️⃣ WIN FUTURO (±8%) • DEX (GEX)", "{:,.0f}"), use_container_width=True, key="graf_win_8_final")
with g_row1_c2:
    st.plotly_chart(plotar_grafico_strikes_8pct(df_acoes, "Nivel_IBOV", ibov_atual, "2️⃣ IBOV À VISTA (±8%) • DEX (GEX)", "{:,.0f}"), use_container_width=True, key="graf_ibov_8_final")

g_row2_c1, g_row2_c2 = st.columns(2)
with g_row2_c1:
    st.plotly_chart(plotar_grafico_strikes_8pct(df_bancos, "Nivel_IFNC", ifnc_atual, "3️⃣ IFNC BANCOS (±8%) • DEX (GEX)", "{:,.0f}"), use_container_width=True, key="graf_ifnc_8_final")
with g_row2_c2:
    st.plotly_chart(plotar_grafico_strikes_8pct(df_dolar, "Nivel_WDO", wdo_atual, "4️⃣ DÓLAR FUTURO WDO (±8%) • DEX (GEX)", "{:.0f}"), use_container_width=True, key="graf_wdo_8_final")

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
st.markdown("### 📟 GERADORES PROFIT PRO — 4 ABAS (±8% ACIMA E ABAIXO DO FECHAMENTO)")
st.caption("Cada aba gera toda a grade de ±8% ja com o parametro 'Abertura_Pregao(0)' por deslocamento fixo em pontos.")

def fmt_ntsl_val(v):
    vr = v * 1e6
    if abs(vr) >= 1e6:
        return f"{v:+.2f}M".replace(".", ",")
    elif abs(vr) >= 1e3:
        return f"{vr/1e3:+.1f}K".replace(".", ",")
    return f"{vr:+.0f}"

def construir_codigo_profit_cockpit(df_base, col_nivel, spot_ref, cw_n, pw_n, gf_n, min_dist, tick_mult, tag_ativo, simplificado=False):
    sub_8pct = df_base[df_base[col_nivel].between(spot_ref * 0.92, spot_ref * 1.08)]
    grp_p = sub_8pct.groupby(col_nivel).agg(GEX=("GEX", "sum"), DEX=("DEX", "sum"), Contratos=("Contratos", "sum")).reset_index().sort_values(col_nivel)
    grp_p["Forca"] = grp_p["GEX"].abs() * 10 + grp_p["DEX"].abs() + grp_p["Contratos"] / 100000.0

    def filtrar_dist(sub_df):
        sel, ult = [], None
        for _, r in sub_df.iterrows():
            nv = float(r[col_nivel])
            if ult is None or abs(nv - ult) >= min_dist:
                sel.append(r)
                ult = nv
        return pd.DataFrame(sel)

    acima_all = filtrar_dist(grp_p[grp_p[col_nivel] > spot_ref].sort_values([col_nivel, "Forca"], ascending=[True, False]))
    abaixo_all = filtrar_dist(grp_p[grp_p[col_nivel] < spot_ref].sort_values([col_nivel, "Forca"], ascending=[False, False]))
    grade_8 = pd.concat([acima_all, abaixo_all]).sort_values(col_nivel, ascending=False)
    max_f = max(grade_8["Forca"].max(), 0.001) if not grade_8.empty else 1.0

    linhas_txt = ""
    for _, rp in grade_8.iterrows():
        nv = float(rp[col_nivel])
        gv, dv = float(rp["GEX"]), float(rp["DEX"])
        ct_k = int(round(rp["Contratos"] / 1000.0))
        esp = int(np.clip(round((rp["Forca"] / max_f) * 4), 1, 4))
        est = 0 if esp >= 3 else 1
        g_fmt, d_fmt = fmt_ntsl_val(gv), fmt_ntsl_val(dv)

        if simplificado:
            if abs(nv - cw_n) <= min_dist * 0.6:
                tag, cor = "TETO FORTE (Rejeicao)", "clLime"
            elif abs(nv - pw_n) <= min_dist * 0.6:
                tag, cor = "PISO FORTE (Suporte)", "clRed"
            elif gf_n > 0 and abs(nv - gf_n) <= min_dist * 0.6:
                tag, cor = "PONTO DE VIRADA", "clAqua"
            elif gv >= 0:
                tag, cor = "FREIO (Travado)", "clFuchsia"
            else:
                tag, cor = "ACELERADOR (Volatil)", "clYellow"
            dir_s = "COMPRA" if dv >= 0 else "VENDA"
            rot = f"{tag} | Forca: {g_fmt} | Pressao: {dir_s} | {ct_k}k Cts"
        else:
            if abs(nv - cw_n) <= min_dist * 0.6:
                tag, cor = "CALL WALL", "clLime"
            elif abs(nv - pw_n) <= min_dist * 0.6:
                tag, cor = "PUT WALL", "clRed"
            elif gf_n > 0 and abs(nv - gf_n) <= min_dist * 0.6:
                tag, cor = "GAMMA FLIP", "clAqua"
            elif gv >= 0:
                tag, cor = "LONG GEX (+)", "clFuchsia"
            else:
                tag, cor = "SHORT GEX (-)", "clYellow"
            rot = f"{tag} | GEX: {g_fmt} | DEX: {d_fmt} | {ct_k}k Cts"

        expr_preco = f"Round(({nv:.1f} + DeltaPts) * 2) / 2" if tick_mult == 2.0 else f"Round(({nv:.1f} + DeltaPts) / 5) * 5"
        linhas_txt += f'    HorizontalLineCustom({expr_preco}, {cor}, {esp}, {est}, "{rot}", 8, tpTopRight, 0, 0, 0, 900, 1900);\n'

    spot_expr = f"Round(({float(spot_ref):.1f} + DeltaPts) * 2) / 2" if tick_mult == 2.0 else f"Round(({float(spot_ref):.1f} + DeltaPts) / 5) * 5"

    return f"""// =========================================================================
// COCKPIT B3 • INDICADOR {tag_ativo} (±8% + DESLOCAMENTO FIXO EM PONTOS)
// Fonte: {fonte_dados}
// =========================================================================
input
  Abertura_Pregao(0); // Digite a abertura exata ou deixe 0 para manter base

var
  linesDrawn : boolean;
  DeltaPts, SpotPlot : float;

begin
  if (Abertura_Pregao > 0) then
    DeltaPts := Abertura_Pregao - {float(spot_ref):.1f}
  else
    DeltaPts := 0.0;

  SpotPlot := {spot_expr};
  Plot(SpotPlot);
  SetPlotColor(1, clAqua);
  SetPlotWidth(1, 2);

  if (not linesDrawn) then
  begin
{linhas_txt}    linesDrawn := true;
  end;
end;"""

aba_win, aba_ibov, aba_ifnc, aba_wdo = st.tabs(["1️⃣ WIN Futuro (±8%)", "2️⃣ IBOV À Vista (±8%)", "3️⃣ IFNC Bancos (±8%)", "4️⃣ Dólar Futuro WDO (±8%)"])
with aba_win:
    cod_win = construir_codigo_profit_cockpit(df_acoes, "Nivel_WIN", win_atual, cw_win, pw_win, gf_win, 350, 0.2, "WIN", simplificado=True)
    st.download_button("📥 Baixar Indicador WIN ±8% (.txt)", cod_win, "Cockpit_WIN_8pct_Profit.txt", "text/plain", key="btn_dl_win8_final")
    st.code(cod_win, language="text")
with aba_ibov:
    cod_ibov = construir_codigo_profit_cockpit(df_acoes, "Nivel_IBOV", ibov_atual, cw_ibov, pw_ibov, gf_ibov, 350, 0.2, "IBOV", simplificado=False)
    st.download_button("📥 Baixar Indicador IBOV ±8% (.txt)", cod_ibov, "Cockpit_IBOV_8pct_Profit.txt", "text/plain", key="btn_dl_ibov8_final")
    st.code(cod_ibov, language="text")
with aba_ifnc:
    cod_ifnc = construir_codigo_profit_cockpit(df_bancos, "Nivel_IFNC", ifnc_atual, cw_ifnc, pw_ifnc, 0, 70, 0.2, "IFNC", simplificado=False)
    st.download_button("📥 Baixar Indicador IFNC ±8% (.txt)", cod_ifnc, "Cockpit_IFNC_8pct_Profit.txt", "text/plain", key="btn_dl_ifnc8_final")
    st.code(cod_ifnc, language="text")
with aba_wdo:
    cod_wdo = construir_codigo_profit_cockpit(df_dolar, "Nivel_WDO", wdo_atual, cw_wdo, pw_wdo, gf_wdo, 15, 2.0, "WDO", simplificado=True)
    st.download_button("📥 Baixar Indicador WDO ±8% (.txt)", cod_wdo, "Cockpit_WDO_8pct_Profit.txt", "text/plain", key="btn_dl_wdo8_final")
    st.code(cod
_wdo, language="text")

### Parte 10 de 11 (`app.py` — `Cockpit-B3`):
```python
st.write("")
st.markdown("### 🧪 GERADOR DE TESTE • STRIKES (±8%) + AGRESSÃO EDITÁVEL (1 MINUTO)")
st.caption("Indicador separado para testes: Amarelo (20k–29.999) • Ciano (30k–39.999) • Fúcsia (40k+) com níveis de agressão editáveis nos parâmetros do Profit.")

def construir_indicador_teste_agressao(cod_base, agr1=20000, agr2=30000, agr3=40000):
    cabecalho_novo = f"""input
  Abertura_Pregao(0);       // Digite a abertura exata ou deixe 0
  Agressao_Nivel_1({agr1}); // Amarelo: de Nivel 1 ate Nivel 2 - 1
  Agressao_Nivel_2({agr2}); // Ciano:   de Nivel 2 ate Nivel 3 - 1
  Agressao_Nivel_3({agr3}); // Fuscia:  a partir de Nivel 3 em diante

var
  linesDrawn : boolean;
  DeltaPts, SpotPlot, AccSaldo, SaldoCandle, AbsSaldo : float;"""

    bloco_agressao = """
  // Detector de Agressao Liquida no Candle (1 Minuto)
  AccSaldo    := AccAgressSaldo(1);
  SaldoCandle := AccSaldo - AccSaldo[1];
  AbsSaldo    := Abs(SaldoCandle);

  if (AbsSaldo >= Agressao_Nivel_3) then
    PaintBar(clFuchsia)
  else if (AbsSaldo >= Agressao_Nivel_2) then
    PaintBar(clAqua)
  else if (AbsSaldo >= Agressao_Nivel_1) then
    PaintBar(clYellow);

  if (SaldoCandle >= Agressao_Nivel_1) then
  begin
    Plot2(Low - (2 * MinPriceIncrement));
    SetPlotColor(2, clLime);
    SetPlotWidth(2, 3);
  end
  else if (SaldoCandle <= -Agressao_Nivel_1) then
  begin
    Plot3(High + (2 * MinPriceIncrement));
    SetPlotColor(3, clRed);
    SetPlotWidth(3, 3);
  end;
end;"""

    cod_mod = cod_base.replace("""input
  Abertura_Pregao(0); // Digite a abertura exata ou deixe 0 para manter base

var
  linesDrawn : boolean;
  DeltaPts, SpotPlot : float;""", cabecalho_novo)
    return cod_mod[:-4] + bloco_agressao

t_win, t_ibov, t_ifnc, t_wdo = st.tabs(["🧪 Teste WIN + Agressão", "🧪 Teste IBOV + Agressão", "🧪 Teste IFNC + Agressão", "🧪 Teste WDO + Agressão"])
with t_win:
    ct_win = construir_indicador_teste_agressao(cod_win, 20000, 30000, 40000)
    st.download_button("📥 Baixar Teste WIN + Agressão (.txt)", ct_win, "Teste_WIN_Agressao_Profit.txt", "text/plain", key="btn_teste_win_f")
    st.code(ct_win, language="text")
with t_ibov:
    ct_ibov = construir_indicador_teste_agressao(cod_ibov, 20000, 30000, 40000)
    st.download_button("📥 Baixar Teste IBOV + Agressão (.txt)", ct_ibov, "Teste_IBOV_Agressao_Profit.txt", "text/plain", key="btn_teste_ibov_f")
    st.code(ct_ibov, language="text")
with t_ifnc:
    ct_ifnc = construir_indicador_teste_agressao(cod_ifnc, 20000, 30000, 40000)
    st.download_button("📥 Baixar Teste IFNC + Agressão (.txt)", ct_ifnc, "Teste_IFNC_Agressao_Profit.txt", "text/plain", key="btn_teste_ifnc_f")
    st.code(ct_ifnc, language="text")
with t_wdo:
    ct_wdo = construir_indicador_teste_agressao(cod_wdo, 5000, 10000, 15000)
    st.download_button("📥 Baixar Teste WDO + Agressão (.txt)", ct_wdo, "Teste_WDO_Agressao_Profit.txt", "text/plain", key="btn_teste_wdo_f")
    st.code(ct_wdo, language="text")
    st.write("")
st.markdown("### 📊 HISTÓRICO DE FLUXO: ENTRADA VS. SAÍDA DE VOLUME (DIÁRIO • SEMANAL • MENSAL)")
st.caption("Suba o arquivo de Hoje (D0) e compare contra Ontem (D-1), Semanal (D-5) ou Mensal (D-21) para ver onde entrou e saiu dinheiro.")

c_h1, c_h2, c_h3, c_h4 = st.columns(4)
with c_h1:
    arq_hoje = st.file_uploader("1️⃣ Hoje (D0 - Atual):", type=["zip", "csv"], key="up_hist_d0")
with c_h2:
    arq_ontem = st.file_uploader("2️⃣ Ontem (D-1):", type=["zip", "csv"], key="up_hist_d1")
with c_h3:
    arq_semanal = st.file_uploader("3️⃣ Semanal (D-5):", type=["zip", "csv"], key="up_hist_w1")
with c_h4:
    arq_mensal = st.file_uploader("4️⃣ Mensal (D-21):", type=["zip", "csv"], key="up_hist_m1")

opcoes_comp = []
if arq_ontem is not None:
    opcoes_comp.append("Diário (Hoje × Ontem D-1)")
if arq_semanal is not None:
    opcoes_comp.append("Semanal (Hoje × Semana D-5)")
if arq_mensal is not None:
    opcoes_comp.append("Mensal (Hoje × Mês D-21)")

if arq_hoje is not None and opcoes_comp:
    modo_comp = st.radio("Selecione a base de comparação contra Hoje (D0):", opcoes_comp, horizontal=True)
    eh_mensal_fechado = False
    if "Diário" in modo_comp:
        arq_base_sel, tag_base = arq_ontem, "Ontem (D-1)"
    elif "Semanal" in modo_comp:
        arq_base_sel, tag_base = arq_semanal, "Semanal (D-5)"
    else:
        arq_base_sel, tag_base = arq_mensal, "Média Diária Mensal (M-1)"
        eh_mensal_fechado = arq_mensal.name.upper().startswith("COTAHIST_M")

    df_ac_1, df_dol_1, _ = consolidar_dados_cockpit(spots, wdo_atual, 0.1225, arq_base_sel)
    df_ac_0, df_dol_0, _ = consolidar_dados_cockpit(spots, wdo_atual, 0.1225, arq_hoje)

    if eh_mensal_fechado:
        df_ac_1["Contratos"] = df_ac_1["Contratos"] / 20.0
        df_dol_1["Contratos"] = df_dol_1["Contratos"] / 20.0

    df_ac_1["Nivel_WIN"] = ((win_atual * (1 + df_ac_1["Dist_%"] / 100.0)) / 250.0).round(0).astype(int) * 250
    df_ac_0["Nivel_WIN"] = ((win_atual * (1 + df_ac_0["Dist_%"] / 100.0)) / 250.0).round(0).astype(int) * 250

    def plotar_delta_volume(df_ant, df_atu, col_niv, spot_ref, titulo_d, fmt_n="{:,.0f}"):
        s1 = df_ant[df_ant[col_niv].between(spot_ref * 0.92, spot_ref * 1.08)].groupby(col_niv)["Contratos"].sum()
        s0 = df_atu[df_atu[col_niv].between(spot_ref * 0.92, spot_ref * 1.08)].groupby(col_niv)["Contratos"].sum()
        idx_comum = sorted(list(set(s1.index).union(set(s0.index))))
        diff_vol = pd.Series([s0.get(k, 0) - s1.get(k, 0) for k in idx_comum], index=idx_comum)

        if diff_vol.empty:
            return go.Figure(), pd.DataFrame()

        y_lbl = [fmt_n.format(k).replace(",", ".") for k in diff_vol.index]
        spot_i = int(np.abs(np.array(diff_vol.index) - spot_ref).argmin())
        max_v = max(float(np.percentile(diff_vol.abs(), 92)), 100.0) * 2.2

        anot = []
        for i, val in enumerate(diff_vol.values):
            if val == 0:
                continue
            pos = val > 0
            txt_v = f"<b>{val/1000:+.1f}k</b>" if abs(val) >= 1000 else f"<b>{val:+.0f}</b>"
            anot.append(dict(
                x=val + (max_v * 0.03 if pos else -max_v * 0.03), y=i, text=txt_v,
                xanchor="left" if pos else "right", yanchor="middle", showarrow=False,
                font=dict(size=10, color="#00E676" if pos else "#FF5252")
            ))

        fig_dv = go.Figure(go.Bar(
            y=y_lbl, x=diff_vol.values, orientation="h",
            marker_color=["#00E676" if v >= 0 else "#FF1744" for v in diff_vol.values]
        ))
        fig_dv.add_hline(y=spot_i, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=f"ATUAL: {fmt_n.format(spot_ref).replace(',', '.')}", annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
        fig_dv.update_layout(
            title=dict(text=titulo_d, font=dict(size=14, color="#FFFFFF")),
            paper_bgcolor="#090C10", plot_bgcolor="#0D1117", font=dict(color="#F8FAFC", size=12),
            height=720, showlegend=False,
            xaxis=dict(range=[-max_v, max_v], gridcolor="#1C2128", zerolinecolor="#475569"),
            yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=10, color="#FFFFFF")),
            annotations=anot, margin=dict(l=70, r=20, t=45, b=25)
        )

        top_in = diff_vol.nlargest(4)
        top_out = diff_vol.nsmallest(4)
        res_list = []
        for k, v in top_in.items():
            if v > 0:
                res_list.append({"Nível": fmt_n.format(k).replace(",", "."), "Variação": f"+{v:,.0f} cts".replace(",", "."), "Leitura": "🟢 Entrada Forte (Nova Defesa / Ímã)"})
        for k, v in top_out.items():
            if v < 0:
                res_list.append({"Nível": fmt_n.format(k).replace(",", "."), "Variação": f"{v:,.0f} cts".replace(",", "."), "Leitura": "🔴 Saída Forte (Desmontagem / Alvo Batido)"})
        return fig_dv, pd.DataFrame(res_list)

    hd1, hd2 = st.columns(2)
    with hd1:
        fg_win_d, tb_win_d = plotar_delta_volume(df_ac_1, df_ac_0, "Nivel_WIN", win_atual, f"WIN: Hoje × {tag_base}", "{:,.0f}")
        st.plotly_chart(fg_win_d, use_container_width=True, key="graf_delta_win")
        if not tb_win_d.empty:
            st.dataframe(tb_win_d, use_container_width=True, hide_index=True)

    with hd2:
        fg_wdo_d, tb_wdo_d = plotar_delta_volume(df_dol_1, df_dol_0, "Nivel_WDO", wdo_atual, f"WDO: Hoje × {tag_base}", "{:.0f}")
        st.plotly_chart(fg_wdo_d, use_container_width=True, key="graf_delta_wdo")
        if not tb_wdo_d.empty:
            st.dataframe(tb_wdo_d, use_container_width=True, hide_index=True)

    st.write("")
    st.markdown("#### 📟 GERADORES PROFIT PRO — FLUXO DE ENTRADA (+) E SAÍDA (-) DE VOLUME")
    st.caption("Plota no Profit Pro os maiores pontos de entrada (Verde) e saida (Vermelho) de volume do periodo selecionado, com deslocamento fixo em pontos.")

    def gerar_ntsl_fluxo_comparador(df_ant, df_atu, col_niv, spot_ref, tick_mult, tag_ativo, tag_per, eh_mensal=False):
        s1 = df_ant[df_ant[col_niv].between(spot_ref * 0.92, spot_ref * 1.08)].groupby(col_niv)["Contratos"].sum()
        s0 = df_atu[df_atu[col_niv].between(spot_ref * 0.92, spot_ref * 1.08)].groupby(col_niv)["Contratos"].sum()
        if eh_mensal:
            s1 = s1 / 20.0
        idx_comum = sorted(list(set(s1.index).union(set(s0.index))))
        diff_vol = pd.Series([s0.get(k, 0) - s1.get(k, 0) for k in idx_comum], index=idx_comum)

        if diff_vol.empty:
            return "// Sem dados suficientes para gerar linhas."

        top_entradas = diff_vol[diff_vol > 0].nlargest(12)
        top_saidas = diff_vol[diff_vol < 0].nsmallest(12)
        selecionados = pd.concat([top_entradas, top_saidas]).sort_index(ascending=False)
        max_abs = max(selecionados.abs().max(), 1.0)

        linhas_flx = ""
        for nv_f, val_f in selecionados.items():
            esp = int(np.clip(round((abs(val_f) / max_abs) * 4), 1, 4))
            est = 0 if esp >= 3 else 1
            val_k = f"{val_f/1000:+.1f}k".replace(".", ",") if abs(val_f) >= 1000 else f"{val_f:+.0f}"
            if val_f > 0:
                cor_f = "clLime"
                rot_f = f"ENTRADA VOL ({tag_per}) | {val_k} Cts"
            else:
                cor_f = "clRed"
                rot_f = f"SAIDA VOL ({tag_per}) | {val_k} Cts"

            expr_p = f"Round(({float(nv_f):.1f} + DeltaPts) * 2) / 2" if tick_mult == 2.0 else f"Round(({float(nv_f):.1f} + DeltaPts) / 5) * 5"
            linhas_flx += f'    HorizontalLineCustom({expr_p}, {cor_f}, {esp}, {est}, "{rot_f}", 8, tpTopRight, 0, 0, 0, 900, 1900);\n'

        spot_e = f"Round(({float(spot_ref):.1f} + DeltaPts) * 2) / 2" if tick_mult == 2.0 else f"Round(({float(spot_ref):.1f} + DeltaPts) / 5) * 5"

        return f"""// =========================================================================
// COCKPIT B3 • FLUXO ENTRADA/SAIDA {tag_ativo} - {tag_per} (PROFIT PRO)
// Verde = Entrada de Volume Novo | Vermelho = Saida / Desmontagem
// =========================================================================
input
  Abertura_Pregao(0); // Digite a abertura exata ou deixe 0 para manter base

var
  linesDrawn : boolean;
  DeltaPts, SpotPlot : float;

begin
  if (Abertura_Pregao > 0) then
    DeltaPts := Abertura_Pregao - {float(spot_ref):.1f}
  else
    DeltaPts := 0.0;

  SpotPlot := {spot_e};
  Plot(SpotPlot);
  SetPlotColor(1, clAqua);
  SetPlotWidth(1, 2);

  if (not linesDrawn) then
  begin
{linhas_flx}    linesDrawn := true;
  end;
end;"""

    aba_flx_d, aba_flx_s, aba_flx_m = st.tabs([
        "📅 Indicador Diário (Hoje × Ontem)",
        "📆 Indicador Semanal (Hoje × Semana)",
        "🗓️ Indicador Mensal (Hoje × Mês)"
    ])

    def renderizar_aba_fluxo(arq_ref, nome_per, eh_m=False, sufixo_key="d"):
        if arq_ref is None:
            st.warning(f"Suba o arquivo **{nome_per}** na caixinha correspondente acima para gerar os códigos WIN e WDO deste período.")
            return
        df_a_ref, df_d_ref, _ = consolidar_dados_cockpit(spots, wdo_atual, 0.1225, arq_ref)
        df_a_ref["Nivel_WIN"] = ((win_atual * (1 + df_a_ref["Dist_%"] / 100.0)) / 250.0).round(0).astype(int) * 250
        c_f1, c_f2 = st.columns(2)
        with c_f1:
            ntsl_win_f = gerar_ntsl_fluxo_comparador(df_a_ref, df_ac_0, "Nivel_WIN", win_atual, 0.2, "WIN", nome_per, eh_m)
            st.download_button(f"📥 Baixar WIN Fluxo {nome_per} (.txt)", ntsl_win_f, f"WIN_Fluxo_{sufixo_key}_Profit.txt", "text/plain", key=f"dl_flx_win_{sufixo_key}")
            st.code(ntsl_win_f, language="text")
        with c_f2:
            ntsl_wdo_f = gerar_ntsl_fluxo_comparador(df_d_ref, df_dol_0, "Nivel_WDO", wdo_atual, 2.0, "WDO", nome_per, eh_m)
            st.download_button(f"📥 Baixar WDO Fluxo {nome_per} (.txt)", ntsl_wdo_f, f"WDO_Fluxo_{sufixo_key}_Profit.txt", "text/plain", key=f"dl_flx_wdo_{sufixo_key}")
            st.code(ntsl_wdo_f, language="text")

    with aba_flx_d:
        renderizar_aba_fluxo(arq_ontem, "DIARIO", False, "diario")
    with aba_flx_s:
        renderizar_aba_fluxo(arq_semanal, "SEMANAL", False, "semanal")
    with aba_flx_m:
        renderizar_aba_fluxo(arq_mensal, "MENSAL", True, "mensal")
else:
    st.info("⬆️ Suba o arquivo de Hoje (D0) e pelo menos um período anterior (Ontem, Semanal ou Mensal) para visualizar a entrada e saída de volume.")
