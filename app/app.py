"""AgroClima EC — app de Streamlit (versión 3: diseño tipo dashboard, sin emojis).

Lee los resultados que genera el notebook (carpeta salidas/), la base de conocimiento (carpeta conocimiento/)
y las ilustraciones de cultivos (carpeta app/img/).
Ejecutar desde la raíz del proyecto:  streamlit run app/app.py
"""
import base64
import html
import json
from datetime import timedelta
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
SALIDAS = RAIZ / "salidas"
CONOC = RAIZ / "conocimiento"
DATOS = RAIZ / "datos"
IMG = APP / "img"

# ----------------------------------------------------------------- paleta y textos
VERDE = "#173d2c"        # verde bosque (barra lateral, tarjeta destacada)
VERDE_2 = "#2c6b4a"
LIMA = "#d6f26a"
FONDO_APP = "#eef3ef"
TINTA = "#14211b"
GRIS = "#6b7a72"
LINEA = "#e1e8e3"

CLASES = ["bajo", "medio", "alto"]
COLOR = {"bajo": "#3f8f5f", "medio": "#d99a1e", "alto": "#cf4430"}
FONDO = {"bajo": "#e9f4ed", "medio": "#fbf1dc", "alto": "#fbe7e3"}
TITULO_NIVEL = {"bajo": "Sin alerta", "medio": "Atención", "alto": "Alerta"}
MODELOS = {"Random Forest": "rf", "XGBoost": "xgb", "LSTM": "lstm"}
ETAPAS = ["Siembra", "Desarrollo", "Floración", "Cosecha"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]
IMAGEN_CULTIVO = {"Papa": "papa", "Maíz suave": "maiz_suave", "Maíz duro": "maiz_duro", "Arroz": "arroz",
                  "Cacao": "cacao", "Banano": "banano", "Café arábigo": "cafe_arabico", "Quinua": "quinua"}
NOMBRE_VARIABLE = {
    "lluvia_7d": "Lluvia de la última semana", "lluvia_14d": "Lluvia de las últimas 2 semanas",
    "lluvia_30d": "Lluvia del último mes", "lluvia_60d": "Lluvia de los últimos 2 meses",
    "lluvia_90d": "Lluvia de los últimos 3 meses", "dias_lluvia_30d": "Días con lluvia en el mes",
    "lluvia_max_30d": "Aguacero más fuerte del mes", "anomalia_lluvia_30d": "Lluvia del mes frente a lo normal",
    "lluvia_30d_lag30": "Lluvia de hace un mes", "lluvia_30d_lag60": "Lluvia de hace dos meses",
    "tmax_7d": "Temperatura máxima (semana)", "tmin_7d": "Temperatura mínima (semana)",
    "tmax_30d": "Temperatura máxima (mes)", "tmin_30d": "Temperatura mínima (mes)",
    "hr_7d": "Humedad del aire (semana)", "hr_30d": "Humedad del aire (mes)",
    "oni": "El Niño (índice ONI)", "oni_cambio_3m": "Tendencia de El Niño",
    "mes_sin": "Época del año", "mes_cos": "Época del año", "clim_lluvia_futura": "Lluvia normal para esas semanas",
    "altitud_m": "Altitud", "es_costa": "Costa o Sierra", "ph": "pH del suelo", "arcilla": "Arcilla del suelo",
    "arena": "Arena del suelo", "carbono": "Materia orgánica del suelo",
}

# Iconos de línea (SVG propios, trazo de 1.6 px)
_SVG = {
    "pin": '<path d="M12 21s-6.5-5.6-6.5-11a6.5 6.5 0 0 1 13 0c0 5.4-6.5 11-6.5 11z"/><circle cx="12" cy="10" r="2.4"/>',
    "gota": '<path d="M12 3.5s6 6.6 6 11a6 6 0 0 1-12 0c0-4.4 6-11 6-11z"/>',
    "termo": '<path d="M10 13.5V5a2 2 0 0 1 4 0v8.5a4 4 0 1 1-4 0z"/><path d="M12 9v6"/>',
    "ola": '<path d="M3 9c2 0 2-1.5 4.5-1.5S9.5 9 12 9s2.5-1.5 4.5-1.5S19 9 21 9"/>'
           '<path d="M3 15c2 0 2-1.5 4.5-1.5S9.5 15 12 15s2.5-1.5 4.5-1.5S19 15 21 15"/>',
    "calendario": '<rect x="3.5" y="5" width="17" height="15" rx="2.5"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
    "objetivo": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r=".8"/>',
    "hoja": '<path d="M5 19c0-8 5-13 14-14-1 9-6 14-14 14z"/><path d="M5 19l7-7"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "x": '<path d="M6 6l12 12M18 6L6 18"/>',
    "info": '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5M12 8h.01"/>',
    "flecha": '<path d="M7 17L17 7M9 7h8v8"/>',
}


def icono(nombre, color="currentColor", tam=18):
    return (f'<svg width="{tam}" height="{tam}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.6" '
            f'stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-3px">{_SVG[nombre]}</svg>')


def svg_uri(cuerpo, color):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">{cuerpo}</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


NAV_ICONOS = [
    '<rect x="3.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.5"/>'
    '<rect x="3.5" y="13.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.5"/>',
    _SVG["hoja"],
    '<path d="M4 20h16"/><rect x="5.5" y="11" width="3" height="7"/><rect x="10.5" y="6" width="3" height="12"/>'
    '<rect x="15.5" y="13" width="3" height="5"/>',
]
css_nav = "".join(
    f'[data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child({i + 1}) label::before'
    f'{{background-image:url("{svg_uri(c, "#c9d8cf")}");}}'
    f'[data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child({i + 1}) label[data-selected="true"]::before'
    f'{{background-image:url("{svg_uri(c, VERDE)}");}}'
    for i, c in enumerate(NAV_ICONOS))

st.set_page_config(page_title="AgroClima EC", page_icon=str(IMG / "papa.png") if (IMG / "papa.png").exists() else None,
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
.stApp {{background:{FONDO_APP};}}
.stApp, .stApp p, .stApp li, .stApp label, .stMarkdown, .stCaption {{font-family:'Space Grotesk',sans-serif; color:{TINTA};}}
.block-container {{max-width:1480px; padding:2.4rem 2.4rem 3rem;}}
h1, h2, h3, h4 {{font-family:'Space Grotesk',sans-serif !important; color:{TINTA}; letter-spacing:-.02em;}}
header[data-testid="stHeader"] {{background:transparent;}}
.mono {{font-family:'IBM Plex Mono',monospace;}}

/* ---------- barra lateral ---------- */
[data-testid="stSidebar"] {{background:{VERDE};}}
[data-testid="stSidebar"] * {{color:#e7efe9;}}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{padding-top:1.2rem;}}
.stApp [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{font-family:'IBM Plex Mono',monospace; font-size:.72rem;
    letter-spacing:.08em; text-transform:uppercase; color:#9fb8aa;}}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] {{background:#21503a !important;
    border:1px solid #2f5f47 !important; border-radius:12px !important;}}
[data-testid="stSidebar"] [data-testid="stSelectbox"] input {{color:#fff !important; -webkit-text-fill-color:#fff;
    background:transparent !important; font-family:'Space Grotesk',sans-serif;}}
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {{fill:#c9d8cf;}}
.stApp [data-testid="stSidebar"] p, .stApp [data-testid="stSidebar"] li {{color:#e7efe9;}}
[data-testid="stSidebar"] hr {{border-color:#2a5a43;}}
[data-testid="stSidebar"] [data-testid="stExpander"] details {{background:#1d4733; border:1px solid #2a5a43; border-radius:12px;}}
.stApp [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{color:#9fb8aa;}}
/* navegación: radio convertido en menú */
[data-testid="stSidebar"] div[role="radiogroup"] {{gap:.3rem; width:100%;}}
[data-testid="stSidebar"] div[role="radiogroup"] > div {{width:100%;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{display:flex; align-items:center; gap:.75rem; width:100%;
    padding:.7rem .85rem; border-radius:12px; margin:0; cursor:pointer;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{display:none;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]::before {{content:""; width:20px; height:20px; flex:none;
    background-size:20px 20px; background-repeat:no-repeat;}}
.stApp [data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{font-size:.95rem; font-weight:500; color:#e7efe9;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{background:#1f4a36;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{background:{LIMA};}}
.stApp [data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {{color:{VERDE}; font-weight:600;}}
{css_nav}
.marca {{display:flex; align-items:center; gap:.6rem; margin:0 0 1.4rem .2rem;}}
.marca .logo {{width:34px; height:34px; border-radius:10px; background:{LIMA}; display:flex; align-items:center;
    justify-content:center;}}
.marca .nom {{font-weight:700; font-size:1.15rem; color:#fff; letter-spacing:-.01em;}}
.marca .sub {{font-family:'IBM Plex Mono',monospace; font-size:.66rem; color:#9fb8aa; letter-spacing:.08em;}}

/* ---------- tarjetas ---------- */
.card {{background:#fff; border-radius:22px; padding:1.3rem 1.4rem; border:1px solid {LINEA}; height:100%;}}
.card.oscura {{background:{VERDE}; border-color:{VERDE}; color:#e7efe9;}}
.etiqueta {{font-family:'IBM Plex Mono',monospace; font-size:.74rem; letter-spacing:.06em; text-transform:uppercase;
    color:{GRIS};}}
.titulo-pag {{font-size:2rem; font-weight:700; letter-spacing:-.03em; margin:.1rem 0 0 0; line-height:1.15;}}
.pill {{display:inline-flex; align-items:center; gap:.4rem; background:#fff; border:1px solid {LINEA};
    border-radius:999px; padding:.45rem .9rem; font-size:.85rem;}}
.chip {{display:inline-block; font-family:'IBM Plex Mono',monospace; font-size:.7rem; font-weight:600;
    letter-spacing:.05em; text-transform:uppercase; padding:.22rem .6rem; border-radius:999px;}}
.grande {{font-size:2.6rem; font-weight:700; letter-spacing:-.04em; line-height:1.05;}}
.dato {{display:flex; align-items:center; gap:.45rem; font-family:'IBM Plex Mono',monospace; font-size:.86rem; color:{TINTA};}}
.suave {{color:{GRIS}; font-size:.9rem;}}
.kpi {{background:#fff; border:1px solid {LINEA}; border-radius:18px; padding:.9rem 1.1rem; display:flex;
    align-items:center; gap:.8rem;}}
.kpi .punto {{width:12px; height:12px; border-radius:50%;}}
.kpi .num {{font-size:1.7rem; font-weight:700; letter-spacing:-.03em; line-height:1;}}
.kpi .lbl {{font-size:.82rem; color:{GRIS};}}
.cultivo {{background:#fff; border:1px solid {LINEA}; border-radius:22px; padding:.75rem .75rem 1rem; margin-bottom:1rem;}}
.cultivo .foto {{background:#f1f6f1; border-radius:16px; height:150px; display:flex; align-items:flex-end;
    justify-content:center; overflow:hidden; padding-top:.6rem;}}
.cultivo .foto img {{max-height:140px; max-width:85%; object-fit:contain;}}
.cultivo .nombre {{font-weight:700; font-size:1.05rem; margin:.7rem .2rem .35rem;}}
.cultivo .cuerpo {{padding:0 .2rem;}}
.barra {{height:6px; border-radius:99px; background:#edf2ee; margin:.6rem 0 .45rem;}}
.barra > div {{height:6px; border-radius:99px;}}
.razon {{font-size:.84rem; color:{GRIS}; line-height:1.4; min-height:2.4em;}}
.reco {{display:flex; gap:.9rem; background:#fff; border:1px solid {LINEA}; border-radius:16px; padding:.85rem 1rem;
    margin-bottom:.55rem;}}
.reco .n {{font-family:'IBM Plex Mono',monospace; font-weight:600; color:{VERDE}; background:{LIMA};
    border-radius:8px; min-width:28px; height:28px; display:flex; align-items:center; justify-content:center; font-size:.8rem;}}
.reco .fuente {{font-family:'IBM Plex Mono',monospace; font-size:.7rem; color:{GRIS}; margin-top:.25rem;}}
.modelo .grande {{font-size:2.3rem;}}
.aviso {{display:flex; gap:.6rem; align-items:center; background:#fff8e1; border:1px solid #f1e2b0; color:#6b5313;
    border-radius:14px; padding:.65rem 1rem; font-size:.9rem; margin-bottom:1rem;}}
[data-testid="stExpander"] details {{background:#fff; border:1px solid {LINEA}; border-radius:16px;}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > [data-testid="stFullScreenFrame"] [data-testid="stPlotlyChart"]) {{
    background:#fff; border:1px solid {LINEA} !important; border-radius:22px !important;}}
button[data-variant="segmented_control"][data-selected="true"] {{background:{LIMA} !important; color:{VERDE} !important;
    border-color:#b9d65a !important;}}
button[data-variant="segmented_control"][data-selected="true"] p {{color:{VERDE} !important; font-weight:600;}}
.cultivo {{min-height:338px;}}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- datos
@st.cache_data
def cargar():
    if not (SALIDAS / "metadatos.json").exists():
        return None

    def leer(nombre, **kw):
        ruta = SALIDAS / nombre
        return pd.read_csv(ruta, **kw) if ruta.exists() else None

    d = {"meta": json.loads((SALIDAS / "metadatos.json").read_text(encoding="utf-8"))}
    d["actual"] = leer("riesgo_actual.csv", parse_dates=["fecha"])
    d["hist"] = leer("predicciones_prueba.csv", parse_dates=["fecha"])
    d["aptitud"] = leer("aptitud_cultivos.csv")
    d["metricas"] = leer("metricas_prueba.csv", index_col=0)
    d["metricas_val"] = leer("metricas_validacion.csv", index_col=0)
    d["pr"] = leer("curvas_pr.csv")
    d["importancias"] = leer("importancias.csv", index_col=0)
    d["ablacion"] = leer("ablacion_oni.csv")
    d["reciente"] = leer("clima_reciente.csv", parse_dates=["fecha"])
    d["clim_mes"] = leer("climatologia_mensual.csv")
    mc = SALIDAS / "matrices_confusion.json"
    d["matrices"] = json.loads(mc.read_text(encoding="utf-8")) if mc.exists() else {}
    d["reglas"] = pd.read_csv(CONOC / "reglas_cuidados.csv")
    d["ecocrop"] = pd.read_csv(CONOC / "cultivos_ecocrop.csv")
    d["cantones"] = pd.read_csv(DATOS / "cantones_piloto.csv")
    geo = DATOS / "cantones.geojson"
    d["geojson"] = json.loads(geo.read_text(encoding="utf-8")) if geo.exists() else None
    return d


@st.cache_data
def imagen_b64(nombre):
    ruta = IMG / f"{nombre}.png"
    return base64.b64encode(ruta.read_bytes()).decode() if ruta.exists() else None


def fecha_larga(f):
    return f"{f.day} de {MESES[f.month - 1]}"


def ventana(fecha_emision):
    ini, fin = fecha_emision + timedelta(days=14), fecha_emision + timedelta(days=28)
    return f"{fecha_larga(ini)} al {fecha_larga(fin)}"


def frase_tipo(nivel, tipo):
    if nivel == "bajo":
        return "No se espera un evento fuera de lo normal."
    if tipo == "exceso":
        return "Podría llover mucho más de lo normal: riesgo de inundación o encharcamiento."
    return "Podría llover mucho menos de lo normal: riesgo de sequía."


def texto_oni(v):
    if v >= 0.5:
        return "El Niño", "El Pacífico está más caliente de lo normal; suele traer más lluvia a la Costa."
    if v <= -0.5:
        return "La Niña", "El Pacífico está más frío de lo normal; suele traer menos lluvia a la Costa."
    return "Neutral", "El Pacífico está en condiciones normales."


def miles(x):
    return f"{x:,.0f}".replace(",", ".")


def recomendar(reglas, tipo, nivel, cultivo, etapa):
    """Motor de reglas (Módulo C): SI riesgo Y cultivo Y etapa ENTONCES cuidado."""
    if nivel == "bajo":
        tipo, niveles = "ninguno", ["bajo"]
    else:
        niveles = ["medio", "alto"] if nivel == "alto" else ["medio"]
    r = reglas[(reglas["tipo_riesgo"] == tipo) & reglas["nivel"].isin(niveles)
               & reglas["cultivo"].isin([cultivo, "Todos"]) & reglas["etapa"].isin([etapa, "Todas"])].copy()
    r["esp"] = (r["cultivo"] != "Todos") * 2 + (r["etapa"] != "Todas") + (r["nivel"] == nivel)
    return r.sort_values("esp", ascending=False)


def razones_cultivo(fila, eco):
    """Explica en palabras simples por qué un cultivo no es ideal."""
    if fila["clase"] == "apto":
        return "El clima y el suelo le quedan bien."
    k = eco.set_index("cultivo").loc[fila["cultivo"]]
    r = []
    if fila["f_altitud"] < 1:
        r.append("no se da a esta altura")
    if fila["f_temperatura"] < 0.6:
        r.append("hace demasiado frío" if fila["tmed"] < k.t_opt_min else "hace demasiado calor")
    if fila["f_lluvia"] < 0.6:
        r.append("llueve muy poco al año" if fila["lluvia_anual"] < k.lluvia_opt_min else "llueve demasiado al año")
    if fila["f_ph"] < 0.6:
        r.append("el suelo es muy ácido" if fila["ph"] < k.ph_opt_min else "el suelo es muy alcalino")
    return (", ".join(r) or "condiciones justas").capitalize() + "."


def dona(p, color):
    """Indicador circular de probabilidad (SVG)."""
    r, c = 62, 2 * np.pi * 62
    return f"""
<svg width="170" height="170" viewBox="0 0 170 170">
  <circle cx="85" cy="85" r="{r}" fill="none" stroke="{VERDE}" stroke-width="20"/>
  <circle cx="85" cy="85" r="{r}" fill="none" stroke="{color}" stroke-width="20" stroke-linecap="round"
          stroke-dasharray="{c * max(p, 0.01):.1f} {c:.1f}" transform="rotate(-90 85 85)"/>
  <circle cx="85" cy="85" r="46" fill="#fff"/>
  <text x="85" y="86" text-anchor="middle" font-family="Space Grotesk, sans-serif" font-size="30" font-weight="700"
        fill="{TINTA}">{p:.0%}</text>
  <text x="85" y="106" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="10" fill="{GRIS}">evento fuerte</text>
</svg>"""


def plantilla(fig, alto=340):
    fig.update_layout(template="plotly_white", height=alto, margin=dict(t=30, b=10, l=10, r=10),
                      paper_bgcolor="#fff", plot_bgcolor="#fff",
                      font=dict(family="Space Grotesk, sans-serif", size=13, color=TINTA),
                      legend=dict(font=dict(family="IBM Plex Mono, monospace", size=11)))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#edf2ee", zeroline=False)
    return fig


def bloque(html_texto):
    st.markdown(html_texto, unsafe_allow_html=True)


def encabezado(etiqueta, titulo, derecha=""):
    bloque(f"""<div style="display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;
                flex-wrap:wrap;margin-bottom:1.2rem">
      <div><div class="etiqueta">{etiqueta}</div><div class="titulo-pag">{titulo}</div></div>
      <div style="display:flex;gap:.5rem;flex-wrap:wrap">{derecha}</div></div>""")


d = cargar()
if d is None:
    st.error("No encontré `salidas/metadatos.json`. Corran primero el notebook `notebooks/AgroClima_EC.ipynb` "
             "y copien su carpeta `salidas/` a la raíz del proyecto.")
    st.stop()
meta = d["meta"]
_p = str(meta["periodos"]["prueba"])
periodo_prueba = f"{_p[:4]} a {_p[-10:-6]}" if len(_p) >= 15 else _p
cantones_demo = d["cantones"].loc[d["cantones"]["demo"] == 1, "canton"].tolist()

# ----------------------------------------------------------------- barra lateral
with st.sidebar:
    bloque(f"""<div class="marca"><div class="logo">{icono("hoja", VERDE, 20)}</div>
      <div><div class="nom">AgroClima EC</div><div class="sub">OBSERVATORIO AGROCLIMÁTICO</div></div></div>""")
    pagina = st.radio("Menú", ["Monitor de alertas", "Cultivos y manejo", "Desempeño del modelo"],
                      label_visibility="collapsed")
    st.divider()
    lista = sorted(d["actual"]["canton"])
    canton = st.selectbox("Cantón", lista,
                          index=lista.index(cantones_demo[0]) if cantones_demo and cantones_demo[0] in lista else 0)
    vista = st.selectbox("Periodo", ["Alerta vigente", "Revisar una semana pasada"],
                         help="En una semana pasada se compara la alerta con lo que realmente pasó.")
    if vista == "Revisar una semana pasada":
        fechas = sorted(d["hist"]["fecha"].dt.date.unique())
        fecha_sel = st.select_slider("Semana de emisión", options=fechas, value=fechas[len(fechas) // 2],
                                     format_func=lambda f: f"{f.day} {MESES[f.month - 1][:3]} {f.year}")
    nombres_modelo = list(MODELOS)
    modelo = st.selectbox("Modelo", nombres_modelo,
                          index=nombres_modelo.index(meta["mejor_modelo"]) if meta["mejor_modelo"] in MODELOS else 0,
                          help=f"Recomendado: {meta['mejor_modelo']}, el que mejor anticipó eventos en las pruebas.")
    clave = MODELOS[modelo]
    st.divider()
    with st.expander("Fuentes de datos"):
        st.markdown(f"- Lluvia: {meta['fuente_lluvia']}\n- Temperatura y humedad: NASA POWER\n"
                    f"- El Niño: NOAA, índice ONI\n- Suelo: ISRIC SoilGrids\n- Cultivos: FAO ECOCROP\n"
                    f"- Entrenado con {meta['periodos']['entrenamiento']}\n- Probado con {periodo_prueba}\n"
                    f"- Actualizado: {meta['fecha_emision']}")
    st.caption("Cobertura piloto: Manabí, Los Ríos y Pichincha.")

# ----------------------------------------------------------------- riesgo de la vista elegida
if vista == "Alerta vigente":
    riesgo = d["actual"].copy()
    emision = pd.Timestamp(meta["fecha_emision"])
else:
    riesgo = d["hist"][d["hist"]["fecha"].dt.date == fecha_sel].copy()
    emision = pd.Timestamp(fecha_sel)
riesgo["nivel"] = riesgo[f"pred_{clave}"].map(dict(enumerate(CLASES)))
riesgo["prob_alto"] = riesgo[f"prob_alto_{clave}"]
riesgo["tipo"] = np.where(riesgo["nivel"] == "bajo", "ninguno", riesgo["tipo_probable"])
fila = riesgo.set_index("canton").loc[canton]
texto_ventana = ventana(emision)
pill_fecha = (f'<span class="pill">{icono("calendario", VERDE_2, 16)} Semanas del {texto_ventana}</span>'
              if vista == "Alerta vigente" else
              f'<span class="pill">{icono("calendario", VERDE_2, 16)} Alerta emitida el {fecha_larga(emision)} de {emision.year}</span>')
pill_canton = f'<span class="pill">{icono("pin", VERDE_2, 16)} {html.escape(canton)}, {html.escape(fila.provincia)}</span>'


# ================================================================= MONITOR DE ALERTAS
if pagina == "Monitor de alertas":
    encabezado("Pronóstico a 2–4 semanas", "Monitor de alertas", pill_canton + pill_fecha)

    izq, der = st.columns([5, 6], gap="medium")
    with izq:
        n = fila.nivel
        nombre_oni, expl_oni = texto_oni(fila.oni)
        comparacion = ""
        if vista != "Alerta vigente":
            real = CLASES[int(fila.riesgo)]
            ok = real == n
            que_paso = {"exceso": "llovió mucho", "deficit": "llovió muy poco", "ninguno": "lluvia normal"}[fila.tipo_evento]
            comparacion = (f'<div style="margin-top:1rem;padding-top:.9rem;border-top:1px solid {LINEA}" class="dato">'
                           f'{icono("check" if ok else "x", COLOR["bajo"] if ok else COLOR["alto"])} '
                           f'Lo que pasó: {TITULO_NIVEL[real].lower()} ({que_paso}). '
                           f'{"La alerta acertó." if ok else "La alerta no coincidió."}</div>')
        temp = (f'<span class="dato">{icono("termo", VERDE_2)} {fila.tmax_7d:.0f} °C máx.</span>'
                if "tmax_7d" in riesgo and pd.notna(fila.get("tmax_7d")) else "")
        bloque(f"""
<div class="card">
  <div style="display:flex;justify-content:space-between;gap:1rem;align-items:center">
    <div style="flex:1;min-width:0">
      <div class="etiqueta">Estado del cantón</div>
      <div style="font-weight:600;font-size:1.05rem;margin-top:.2rem">{html.escape(canton)}</div>
      <div class="grande" style="color:{COLOR[n]};margin:.55rem 0 .35rem">{TITULO_NIVEL[n]}</div>
      <span class="chip" style="background:{FONDO[n]};color:{COLOR[n]}">Riesgo {n}</span>
      <div style="margin-top:.8rem;font-size:.97rem;line-height:1.45">{frase_tipo(n, fila.tipo)}</div>
    </div>
    <div style="flex:none">{dona(fila.prob_alto, COLOR[n])}</div>
  </div>
  <div style="display:flex;gap:1.4rem;flex-wrap:wrap;margin-top:1.1rem;padding-top:1rem;border-top:1px solid {LINEA}">
    <span class="dato">{icono("gota", VERDE_2)} {fila.lluvia_30d:.0f} mm en 30 días</span>
    {temp}
    <span class="dato">{icono("ola", VERDE_2)} {nombre_oni} (ONI {fila.oni:+.1f})</span>
  </div>
  {comparacion}
</div>""")
        bloque(f'<div class="suave" style="margin:.6rem .3rem 0">{expl_oni}</div>')

        # Lluvia de los últimos 12 meses frente a lo normal
        if d["reciente"] is not None and d["clim_mes"] is not None:
            rec = d["reciente"][d["reciente"]["canton"] == canton].copy()
            rec["mes"] = rec["fecha"].dt.to_period("M").dt.to_timestamp()
            mensual = rec.groupby("mes")["lluvia"].sum().reset_index()
            mensual["mes_n"] = mensual["mes"].dt.month
            normal = d["clim_mes"].loc[d["clim_mes"]["canton"] == canton, ["mes", "lluvia_mensual_normal"]]
            mensual = mensual.merge(normal.rename(columns={"mes": "mes_n"}), on="mes_n", how="left")
            mensual["etiqueta"] = mensual["mes"].map(lambda x: f"{MESES[x.month - 1][:3].upper()}")
            fig = go.Figure()
            fig.add_bar(x=mensual["etiqueta"], y=mensual["lluvia_mensual_normal"], name="Normal",
                        marker_color=VERDE, hovertemplate="Normal: %{y:.0f} mm<extra></extra>")
            fig.add_bar(x=mensual["etiqueta"], y=mensual["lluvia"], name="Este año", marker_color=LIMA,
                        hovertemplate="Llovió: %{y:.0f} mm<extra></extra>")
            fig.update_layout(barmode="group", bargap=.35, bargroupgap=.08,
                              title=dict(text="Lluvia mensual frente a lo normal (mm)", font=dict(size=14)),
                              legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
            fig.update_traces(marker_line_width=0)
            bloque("<div style='height:.9rem'></div>")
            with st.container(border=True):
                st.plotly_chart(plantilla(fig, 300), width="stretch", config={"displayModeBar": False})

    with der:
        conteo = riesgo["nivel"].value_counts()
        k = st.columns(3)
        for col, niv, txt in zip(k, ["alto", "medio", "bajo"], ["en alerta", "en atención", "sin alerta"]):
            with col:
                bloque(f"<div class='kpi'><div class='punto' style='background:{COLOR[niv]}'></div>"
                       f"<div><div class='num'>{conteo.get(niv, 0)}</div><div class='lbl'>cantones {txt}</div></div></div>")
        bloque("<div style='height:.8rem'></div>")

        mapa = folium.Map(location=[fila.lat, fila.lon], zoom_start=8, zoom_control=True)
        if d["geojson"] is not None:   # polígonos opcionales en datos/cantones.geojson (propiedad "canton")
            por_canton = riesgo.set_index("canton")["nivel"]
            folium.GeoJson(d["geojson"], style_function=lambda f: {
                "fillColor": COLOR.get(por_canton.get(f["properties"].get("canton")), "#ccc"),
                "color": "#555", "weight": 1, "fillOpacity": 0.5}).add_to(mapa)
        for _, f in riesgo.iterrows():
            es_sel = f.canton == canton
            popup = (f"<div style='font-family:sans-serif'><b>{html.escape(f.canton)}</b><br>"
                     f"{TITULO_NIVEL[f.nivel]} (riesgo {f.nivel})<br>{frase_tipo(f.nivel, f.tipo)}<br>"
                     f"Probabilidad de evento fuerte: {f.prob_alto:.0%}</div>")
            folium.CircleMarker(
                [f.lat, f.lon], radius=15 if es_sel else 9, color=VERDE if es_sel else "#fff",
                weight=3.5 if es_sel else 1.5, fill=True, fill_color=COLOR[f.nivel], fill_opacity=0.92,
                tooltip=f"{f.canton}: {TITULO_NIVEL[f.nivel]}", popup=folium.Popup(popup, max_width=260),
            ).add_to(mapa)
        mapa.fit_bounds([[riesgo["lat"].min() - 0.1, riesgo["lon"].min() - 0.1],
                         [riesgo["lat"].max() + 0.1, riesgo["lon"].max() + 0.1]])
        leyenda = "".join(f"<div style='margin-top:3px'><span style='display:inline-block;width:10px;height:10px;"
                          f"border-radius:50%;background:{COLOR[c]};margin-right:7px'></span>{TITULO_NIVEL[c]}</div>"
                          for c in CLASES[::-1])
        mapa.get_root().html.add_child(folium.Element(
            "<style>.leaflet-tile-pane{filter:grayscale(.75) brightness(1.04) contrast(.92);}</style>"
            f"<div style='position:fixed;bottom:18px;left:14px;z-index:9999;background:#fff;padding:10px 14px;"
            f"border-radius:14px;box-shadow:0 2px 10px rgba(0,0,0,.12);font:12px sans-serif;color:{TINTA}'>"
            f"<div style='font:600 10px monospace;letter-spacing:.06em;color:{GRIS}'>RIESGO</div>{leyenda}"
            f"<div style='margin-top:5px;color:{GRIS}'>Borde verde: cantón elegido</div></div>"))
        st_folium(mapa, height=600, use_container_width=True, returned_objects=[])

    with st.expander("Ver todos los cantones"):
        tabla = riesgo.sort_values("prob_alto", ascending=False)
        mostrar = pd.DataFrame({
            "Cantón": tabla["canton"], "Provincia": tabla["provincia"],
            "Estado": tabla["nivel"].map(TITULO_NIVEL),
            "Qué se espera": tabla["tipo"].map({"exceso": "Mucha lluvia", "deficit": "Poca lluvia", "ninguno": "Normal"}),
            "Probabilidad": tabla["prob_alto"],
        })
        if vista != "Alerta vigente":
            mostrar["Lo que pasó"] = tabla["riesgo"].map(lambda k: TITULO_NIVEL[CLASES[int(k)]])
        st.dataframe(mostrar, hide_index=True, width="stretch", column_config={
            "Probabilidad": st.column_config.ProgressColumn("Probabilidad de evento fuerte", min_value=0, max_value=1,
                                                            format="percent")})

# ================================================================= CULTIVOS Y MANEJO
elif pagina == "Cultivos y manejo":
    apt = d["aptitud"][d["aptitud"]["canton"] == canton].sort_values("indice_aptitud", ascending=False).copy()
    clima = apt.iloc[0]
    datos_clima = (f'<span class="pill">{icono("termo", VERDE_2, 16)} {clima.tmed:.0f} °C media</span>'
                   f'<span class="pill">{icono("gota", VERDE_2, 16)} {miles(clima.lluvia_anual)} mm/año</span>'
                   f'<span class="pill">{icono("hoja", VERDE_2, 16)} pH {clima.ph:.1f}</span>')
    encabezado(f"Aptitud agroclimática · {html.escape(canton)}", "Qué sembrar y cómo cuidarlo", datos_clima)

    estilo = {"apto": ("Recomendado", VERDE_2, "#e3f1e7", VERDE_2),
              "marginal": ("Posible con cuidados", "#9a6a07", "#fbf0d6", "#d99a1e"),
              "no apto": ("No recomendado", "#a23a2a", "#fbe7e3", "#cf4430")}
    columnas = st.columns(4, gap="medium")
    for i, (_, c) in enumerate(apt.iterrows()):
        txt, fg, bg, barra = estilo[c.clase]
        b64 = imagen_b64(IMAGEN_CULTIVO.get(c.cultivo, ""))
        foto = f'<img src="data:image/png;base64,{b64}" alt="{html.escape(c.cultivo)}">' if b64 else ""
        opacidad = "1" if c.clase != "no apto" else ".55"
        with columnas[i % 4]:
            bloque(f"""
<div class="cultivo">
  <div class="foto" style="opacity:{opacidad}">{foto}</div>
  <div class="nombre">{html.escape(c.cultivo)}</div>
  <div class="cuerpo">
    <span class="chip" style="color:{fg};background:{bg}">{txt}</span>
    <div class="barra"><div style="width:{max(c.indice_aptitud, 0.02) * 100:.0f}%;background:{barra}"></div></div>
    <div class="razon">{razones_cultivo(c, d["ecocrop"])}</div>
  </div>
</div>""")

    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    bloque('<div class="etiqueta">Base de conocimiento</div>'
           '<div style="font-size:1.5rem;font-weight:700;letter-spacing:-.02em;margin-bottom:.8rem">'
           'Recomendaciones de manejo para las próximas semanas</div>')
    a, b = st.columns([2, 3], gap="large")
    with a:
        cultivo = st.selectbox("Cultivo", apt["cultivo"].tolist())
        etapa = st.segmented_control("Etapa del cultivo", ETAPAS, default="Siembra") or "Siembra"
        n = fila.nivel
        b64 = imagen_b64(IMAGEN_CULTIVO.get(cultivo, ""))
        mini = (f'<img src="data:image/png;base64,{b64}" style="height:92px;object-fit:contain">' if b64 else "")
        bloque(f"""
<div class="card oscura" style="display:flex;gap:1rem;align-items:center;margin-top:.4rem">
  <div style="background:#fff;border-radius:16px;padding:.4rem .6rem">{mini}</div>
  <div>
    <div class="etiqueta" style="color:#9fb8aa">Alerta en {html.escape(canton)}</div>
    <div style="font-size:1.6rem;font-weight:700;color:{LIMA};letter-spacing:-.02em">{TITULO_NIVEL[n]}</div>
    <div style="font-size:.9rem;color:#d5e2da;line-height:1.4">{frase_tipo(n, fila.tipo)}</div>
  </div>
</div>""")
    with b:
        if apt.set_index("cultivo").loc[cultivo, "clase"] == "no apto":
            bloque(f'<div class="aviso">{icono("info", "#a07a12")} {html.escape(cultivo)} no es un cultivo '
                   f'recomendado para {html.escape(canton)}.</div>')
        recs = recomendar(d["reglas"], fila.tipo, fila.nivel, cultivo, etapa)
        if recs.empty:
            st.info("Aún no hay recomendaciones para esta combinación.")
        for i, (_, r) in enumerate(recs.iterrows(), 1):
            bloque(f"<div class='reco'><div class='n'>{i:02d}</div><div>{html.escape(r.recomendacion)}"
                   f"<div class='fuente'>FUENTE · {html.escape(str(r.fuente_a_validar)).upper()}</div></div></div>")

    with st.expander("Comparar la aptitud de todos los cantones"):
        piv = d["aptitud"].pivot(index="canton", columns="cultivo", values="indice_aptitud")
        fig = px.imshow(piv, color_continuous_scale=[[0, "#f4f7f4"], [0.5, "#b9dc8a"], [1, VERDE]], zmin=0, zmax=1,
                        aspect="auto", text_auto=".1f", labels=dict(color="aptitud", x="", y=""))
        st.plotly_chart(plantilla(fig, 760), width="stretch", config={"displayModeBar": False})
        st.caption("1 = condiciones ideales · 0 = no se puede cultivar. Rangos de FAO ECOCROP y altitud en Ecuador.")

# ================================================================= DESEMPEÑO DEL MODELO
else:
    m = d["metricas"]
    encabezado("Evaluación con datos nunca vistos", "Desempeño del modelo",
               f'<span class="pill">{icono("calendario", VERDE_2, 16)} Prueba {periodo_prueba}</span>'
               f'<span class="pill">{icono("objetivo", VERDE_2, 16)} {miles(meta["n_muestras"]["prueba"])} alertas evaluadas</span>')
    bloque(f"<div class='suave' style='margin:-.4rem 0 1rem'>Los modelos se entrenaron con {meta['periodos']['entrenamiento']} "
           f"y se pusieron a prueba con alertas semanales de {periodo_prueba}. La métrica clave es cuántos eventos fuertes "
           f"(lluvias extremas o sequías) se anticiparon.</div>")

    explicacion = {"Random Forest": "Muchos árboles de decisión que votan.",
                   "XGBoost": "Árboles que se corrigen unos a otros.",
                   "LSTM": "Red neuronal que lee los últimos 30 días."}
    cols = st.columns(len(MODELOS), gap="medium")
    for col, nombre in zip(cols, MODELOS):
        if nombre not in m.index:
            continue
        r = m.loc[nombre]
        elegido = nombre == meta["mejor_modelo"]
        clase_card = "card oscura modelo" if elegido else "card modelo"
        c_num = LIMA if elegido else VERDE
        c_txt = "#c9d8cf" if elegido else GRIS
        etiqueta_uso = (f'<span class="chip" style="background:{LIMA};color:{VERDE}">Modelo en uso</span>' if elegido
                        else '<span class="chip" style="background:#eef3ef;color:#6b7a72">Alternativa</span>')
        with col:
            bloque(f"""
<div class="{clase_card}">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <div style="font-weight:700;font-size:1.15rem;color:{'#fff' if elegido else TINTA}">{nombre}</div>{etiqueta_uso}
  </div>
  <div style="font-size:.88rem;color:{c_txt};margin-top:.2rem">{explicacion[nombre]}</div>
  <div style="display:flex;gap:1.6rem;margin-top:1.1rem">
    <div><div class="grande" style="color:{c_num}">{r.recall_alto * 10:.1f}<span style="font-size:1rem"> /10</span></div>
         <div style="font-size:.82rem;color:{c_txt}">eventos fuertes anticipados</div></div>
    <div><div class="grande" style="color:{'#fff' if elegido else TINTA};font-size:1.7rem;margin-top:.45rem">{r.precision_alto * 10:.1f}<span style="font-size:.9rem"> /10</span></div>
         <div style="font-size:.82rem;color:{c_txt}">alertas rojas correctas</div></div>
  </div>
  <div class="barra" style="background:{'#2a5a43' if elegido else '#edf2ee'};margin-top:1rem">
    <div style="width:{r.recall_alto * 100:.0f}%;background:{LIMA if elegido else VERDE_2}"></div></div>
</div>""")

    if "Referencia (mes)" in m.index:
        ref = m.loc["Referencia (mes)"]
        bloque(f"<div class='card' style='margin-top:1rem;display:flex;gap:.7rem;align-items:center'>"
               f"{icono('info', VERDE_2)}<div><b>Punto de comparación.</b> Si solo dijéramos \"lo de siempre en este "
               f"mes\", se anticiparían {ref.recall_alto * 10:.1f} de cada 10 eventos fuertes. Un modelo que supera "
               f"eso sí aporta información.</div></div>")

    bloque("<div style='height:1rem'></div>")
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        datos_g = m["recall_alto"].rename(index={"Referencia (mes)": "Lo de siempre"}).sort_values()
        fig = go.Figure(go.Bar(x=datos_g.values, y=datos_g.index, orientation="h",
                               marker_color=[LIMA if i == meta["mejor_modelo"] else VERDE for i in datos_g.index],
                               text=[f"{v:.0%}" for v in datos_g.values], textposition="outside",
                               hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
        fig.update_layout(title=dict(text="Eventos fuertes anticipados", font=dict(size=14)),
                          xaxis=dict(range=[0, 1], tickformat=".0%"), bargap=.45)
        with st.container(border=True):
          st.plotly_chart(plantilla(fig, 320), width="stretch", config={"displayModeBar": False})
    with g2:
        imp = d["importancias"]
        col_imp = {"rf": "Perm. RF", "xgb": "Perm. XGBoost", "lstm": "Perm. LSTM"}[MODELOS.get(meta["mejor_modelo"], "rf")]
        if imp is not None and col_imp in imp:
            top = imp[col_imp].rename(index=NOMBRE_VARIABLE).groupby(level=0).sum().clip(lower=0).sort_values().tail(8)
            top = top / top.max() if top.max() > 0 else top
            fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=VERDE_2,
                                   hovertemplate="%{y}<extra></extra>"))
            fig.update_layout(title=dict(text="En qué se fija el modelo", font=dict(size=14)),
                              xaxis=dict(showticklabels=False, title="importancia relativa"), bargap=.45)
            with st.container(border=True):
              st.plotly_chart(plantilla(fig, 320), width="stretch", config={"displayModeBar": False})

    ab = d["ablacion"]
    if ab is not None and (ab["región"] == "Costa").any():
        costa = ab[ab["región"] == "Costa"].iloc[0]
        mejora = costa["AP alto con ONI"] - costa["AP alto sin ONI"]
        veredicto = ("sí ayuda: el modelo predice mejor en la Costa cuando sabe cómo está El Niño"
                     if mejora > 0.005 else "no mejoró la predicción en la Costa con estos datos")
        bloque(f"<div class='card' style='display:flex;gap:.7rem;align-items:center;margin-bottom:1rem'>"
               f"{icono('ola', VERDE_2, 22)}<div><b>¿Sirve saber cómo está El Niño?</b> Al quitarle al modelo esa "
               f"información comprobamos que {veredicto}.</div></div>")

    with st.expander("Detalle técnico para el informe"):
        nombres = {"accuracy": "Accuracy", "precision_macro": "Precisión (macro)", "recall_macro": "Recall (macro)",
                   "f1_macro": "F1-macro", "recall_alto": "Recall riesgo alto", "precision_alto": "Precisión riesgo alto",
                   "ap_alto": "AP riesgo alto"}
        paleta = [GRIS, VERDE_2, "#8fb996", LIMA]
        mt = m.rename(columns=nombres)
        st.markdown("**Tabla de métricas (prueba)**")
        st.dataframe(mt.style.format("{:.3f}").highlight_max(axis=0, color="#e3f5b0"), width="stretch")
        larga = mt.reset_index(names="Modelo").melt(id_vars="Modelo", var_name="Métrica", value_name="Valor")
        fig = px.bar(larga, x="Métrica", y="Valor", color="Modelo", barmode="group", range_y=[0, 1],
                     color_discrete_sequence=paleta)
        fig.update_layout(legend=dict(orientation="h", y=1.15))
        st.plotly_chart(plantilla(fig, 400), width="stretch")
        if d["matrices"]:
            st.markdown("**Matrices de confusión** (filas = real; el color es la proporción de la fila)")
            cc = st.columns(len(d["matrices"]))
            for col, (nombre, cm) in zip(cc, d["matrices"].items()):
                cm = np.array(cm)
                fig = px.imshow(cm / cm.sum(1, keepdims=True), x=CLASES, y=CLASES,
                                color_continuous_scale=[[0, "#f4f7f4"], [1, VERDE]], zmin=0, zmax=1,
                                labels=dict(x="predicho", y="real"))
                fig.update_traces(text=cm, texttemplate="%{text}")
                fig.update_layout(title=dict(text=nombre, font=dict(size=13)), coloraxis_showscale=False)
                col.plotly_chart(plantilla(fig, 290), width="stretch")
        if d["pr"] is not None:
            ap = m["ap_alto"]
            pr = d["pr"].assign(Modelo=lambda x: x["modelo"] + " (AP=" + x["modelo"].map(ap).round(2).astype(str) + ")")
            fig = px.line(pr, x="recall", y="precision", color="Modelo", color_discrete_sequence=paleta,
                          title="Curvas precisión-recall, clase riesgo alto")
            fig.update_layout(yaxis_range=[0, 1])
            st.plotly_chart(plantilla(fig, 400), width="stretch")
        if d["importancias"] is not None:
            tipo_imp = st.radio("Importancia de variables", list(d["importancias"].columns), horizontal=True)
            top = d["importancias"][tipo_imp].sort_values().tail(15)
            fig = px.bar(top, orientation="h", labels={"value": "importancia", "index": "variable"},
                         color_discrete_sequence=[VERDE_2])
            fig.update_layout(showlegend=False)
            st.plotly_chart(plantilla(fig, 460), width="stretch")
        shap_png = SALIDAS / "figuras" / "shap_xgboost_alto.png"
        if shap_png.exists():
            st.markdown("**SHAP de XGBoost, clase riesgo alto**")
            st.image(str(shap_png))
        if ab is not None:
            st.markdown("**Ablación de El Niño (XGBoost con y sin ONI)**")
            st.dataframe(ab, hide_index=True, width="stretch")
        if d["metricas_val"] is not None:
            st.markdown("**Métricas en validación (con las que se eligió el modelo)**")
            st.dataframe(d["metricas_val"].rename(columns=nombres).style.format("{:.3f}"), width="stretch")

bloque(f"<div class='mono' style='font-size:.72rem;color:{GRIS};margin-top:2rem'>AGROCLIMA EC · PROYECTO ACADÉMICO · "
       "DATOS: CHIRPS, NASA POWER, NOAA, ISRIC SOILGRIDS, FAO ECOCROP · NO REEMPLAZA LOS BOLETINES OFICIALES DEL "
       "INAMHI NI DE LA SECRETARÍA DE GESTIÓN DE RIESGOS</div>")
