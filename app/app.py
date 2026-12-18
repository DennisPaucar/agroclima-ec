"""AgroClima EC — app de Streamlit.

Lee los resultados que genera el notebook (carpeta salidas/) y la base de conocimiento (carpeta conocimiento/).
Ejecutar desde la raíz del proyecto:  streamlit run app/app.py
"""
import json
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

RAIZ = Path(__file__).resolve().parent.parent
SALIDAS = RAIZ / "salidas"
CONOC = RAIZ / "conocimiento"
DATOS = RAIZ / "datos"

CLASES = ["bajo", "medio", "alto"]
COLORES = {"bajo": "#2e9d5b", "medio": "#f2a516", "alto": "#d7301f"}
ICONOS = {"bajo": "🟢", "medio": "🟠", "alto": "🔴"}
MODELOS = {"Random Forest": "rf", "XGBoost": "xgb", "LSTM": "lstm"}
ETAPAS = ["Siembra", "Desarrollo", "Floración", "Cosecha"]
TIPO_TEXTO = {"exceso": "exceso de lluvia", "deficit": "déficit de lluvia", "ninguno": "sin evento"}

st.set_page_config(page_title="AgroClima EC", page_icon="🌱", layout="wide")


# ----------------------------------------------------------------- datos
@st.cache_data
def cargar():
    if not (SALIDAS / "metadatos.json").exists():
        return None
    d = {"meta": json.loads((SALIDAS / "metadatos.json").read_text(encoding="utf-8"))}
    d["actual"] = pd.read_csv(SALIDAS / "riesgo_actual.csv", parse_dates=["fecha"])
    d["hist"] = pd.read_csv(SALIDAS / "predicciones_prueba.csv", parse_dates=["fecha"])
    d["aptitud"] = pd.read_csv(SALIDAS / "aptitud_cultivos.csv")
    d["metricas"] = pd.read_csv(SALIDAS / "metricas_prueba.csv", index_col=0)
    d["metricas_val"] = pd.read_csv(SALIDAS / "metricas_validacion.csv", index_col=0)
    d["matrices"] = json.loads((SALIDAS / "matrices_confusion.json").read_text(encoding="utf-8"))
    d["pr"] = pd.read_csv(SALIDAS / "curvas_pr.csv")
    d["importancias"] = pd.read_csv(SALIDAS / "importancias.csv", index_col=0)
    d["ablacion"] = pd.read_csv(SALIDAS / "ablacion_oni.csv")
    d["reciente"] = pd.read_csv(SALIDAS / "clima_reciente.csv", parse_dates=["fecha"])
    d["clim_mes"] = pd.read_csv(SALIDAS / "climatologia_mensual.csv")
    d["reglas"] = pd.read_csv(CONOC / "reglas_cuidados.csv")
    d["cantones"] = pd.read_csv(DATOS / "cantones_piloto.csv")
    geo = DATOS / "cantones.geojson"
    d["geojson"] = json.loads(geo.read_text(encoding="utf-8")) if geo.exists() else None
    return d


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


d = cargar()
if d is None:
    st.error("No encontré `salidas/metadatos.json`. Corran primero el notebook `notebooks/AgroClima_EC.ipynb` "
             "y copien su carpeta `salidas/` a la raíz del proyecto.")
    st.stop()
meta = d["meta"]

# ----------------------------------------------------------------- barra lateral
with st.sidebar:
    st.title("🌱 AgroClima EC")
    st.caption("Alerta temprana de riesgo agroclimático por cantón — Manabí, Los Ríos y Pichincha")
    nombres_modelo = list(MODELOS)
    modelo = st.selectbox("Modelo", nombres_modelo,
                          index=nombres_modelo.index(meta["mejor_modelo"]) if meta["mejor_modelo"] in MODELOS else 0,
                          help=f"El mejor modelo según validación fue **{meta['mejor_modelo']}**.")
    clave = MODELOS[modelo]
    vista = st.radio("¿Qué mostrar?", ["Pronóstico actual", "Reproducir una semana pasada"],
                     help="La segunda opción usa el periodo de prueba, donde ya se sabe qué pasó.")
    if vista == "Reproducir una semana pasada":
        fechas = sorted(d["hist"]["fecha"].dt.date.unique())
        fecha_sel = st.select_slider("Semana de emisión", options=fechas, value=fechas[len(fechas) // 2])
    st.divider()
    st.markdown(f"**Lluvia:** {meta['fuente_lluvia']}  \n**Ventana del pronóstico:** {meta['ventana_pronostico']}  \n"
                f"**Entrenamiento:** {meta['periodos']['entrenamiento']}  \n**Validación:** {meta['periodos']['validacion']}  \n"
                f"**Prueba:** {meta['periodos']['prueba']}")

if meta.get("modo") == "demo":
    st.warning("⚠️ **Datos de demostración sintéticos.** Estos resultados solo prueban que la app funciona. "
               "Corran el notebook con `MODO = \"real\"` para obtener los datos y métricas reales.")

# Tabla de riesgo según la vista elegida
if vista == "Pronóstico actual":
    riesgo = d["actual"].copy()
    titulo_fecha = f"Pronóstico emitido el {meta['fecha_emision']} para los próximos {meta['ventana_pronostico']}"
else:
    riesgo = d["hist"][d["hist"]["fecha"].dt.date == fecha_sel].copy()
    titulo_fecha = f"Pronóstico emitido el {fecha_sel} (periodo de prueba) — se compara con lo que realmente pasó"
riesgo["nivel"] = riesgo[f"pred_{clave}"].map(dict(enumerate(CLASES)))
riesgo["prob_alto"] = riesgo[f"prob_alto_{clave}"]
riesgo["tipo_txt"] = np.where(riesgo["nivel"] == "bajo", "sin evento", riesgo["tipo_probable"].map(TIPO_TEXTO))

tab_mapa, tab_cultivos, tab_modelos = st.tabs(["🗺️ Mapa de riesgo", "🌾 Cultivos y cuidados", "📊 Comparación de modelos"])

# ================================================================= PESTAÑA 1
with tab_mapa:
    st.subheader("¿Viene un evento?")
    st.caption(titulo_fecha + f" · modelo: **{modelo}**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cantones en riesgo alto", int((riesgo["nivel"] == "alto").sum()))
    c2.metric("Cantones en riesgo medio", int((riesgo["nivel"] == "medio").sum()))
    c3.metric("Cantones en riesgo bajo", int((riesgo["nivel"] == "bajo").sum()))
    c4.metric("ONI (El Niño)", f"{riesgo['oni'].iloc[0]:+.2f}",
              help="Índice ONI disponible en la fecha de emisión. Mayor a +0.5: condiciones de El Niño.")
    if vista != "Pronóstico actual":
        acierto = (riesgo[f"pred_{clave}"] == riesgo["riesgo"]).mean()
        st.info(f"En esta semana el modelo acertó la clase de **{acierto:.0%}** de los cantones.")

    col_mapa, col_tabla = st.columns([3, 2])
    with col_mapa:
        mapa = folium.Map(location=[-0.85, -79.5], zoom_start=8)
        por_canton = riesgo.set_index("canton")
        if d["geojson"] is not None:   # polígonos opcionales en datos/cantones.geojson (propiedad "canton")
            def estilo(f):
                n = por_canton["nivel"].get(f["properties"].get("canton"))
                return {"fillColor": COLORES.get(n, "#cccccc"), "color": "#555", "weight": 1, "fillOpacity": 0.6}
            folium.GeoJson(d["geojson"], style_function=estilo).add_to(mapa)
        for _, f in riesgo.iterrows():
            texto = (f"<b>{f.canton}</b> ({f.provincia})<br>Riesgo: <b>{f.nivel}</b> — {f.tipo_txt}<br>"
                     f"Prob. riesgo alto: {f.prob_alto:.0%}<br>Lluvia últimos 30 días: {f.lluvia_30d:.0f} mm")
            if vista != "Pronóstico actual":
                texto += f"<br>Real: <b>{CLASES[int(f.riesgo)]}</b> ({TIPO_TEXTO[f.tipo_evento]})"
            folium.CircleMarker(
                [f.lat, f.lon], radius=8 + 14 * f.prob_alto, color="#333", weight=1,
                fill=True, fill_color=COLORES[f.nivel], fill_opacity=0.85,
                tooltip=f"{f.canton}: {f.nivel}", popup=folium.Popup(texto, max_width=260),
            ).add_to(mapa)
        st_folium(mapa, height=520, use_container_width=True, returned_objects=[])
        st.caption("🟢 bajo · 🟠 medio · 🔴 alto. El tamaño del círculo es la probabilidad de riesgo alto.")

    with col_tabla:
        tabla = riesgo.sort_values("prob_alto", ascending=False)
        mostrar = pd.DataFrame({
            "Cantón": tabla["canton"],
            "Riesgo": tabla["nivel"].map(lambda n: f"{ICONOS[n]} {n}"),
            "Tipo esperado": tabla["tipo_txt"],
            "P(alto)": tabla["prob_alto"],
        })
        if vista != "Pronóstico actual":
            mostrar["Real"] = tabla["riesgo"].map(lambda k: f"{ICONOS[CLASES[int(k)]]} {CLASES[int(k)]}")
        st.dataframe(mostrar, hide_index=True, height=520, width="stretch",
                     column_config={"P(alto)": st.column_config.ProgressColumn("P(alto)", min_value=0, max_value=1, format="%.2f")})

    st.divider()
    demos = d["cantones"].loc[d["cantones"]["demo"] == 1, "canton"].tolist()
    lista = sorted(riesgo["canton"])
    canton = st.selectbox("Ver detalle de un cantón", lista, index=lista.index(demos[0]) if demos else 0, key="det")
    fila = riesgo.set_index("canton").loc[canton]
    a, b = st.columns([1, 2])
    with a:
        st.markdown(f"### {ICONOS[fila.nivel]} {canton}")
        st.markdown(f"**Riesgo {fila.nivel}** — {fila.tipo_txt}")
        probs = pd.DataFrame({"clase": CLASES, "probabilidad": [fila[f"prob_{n}_{clave}"] for n in CLASES]})
        fig = px.bar(probs, x="clase", y="probabilidad", color="clase", color_discrete_map=COLORES, range_y=[0, 1])
        fig.update_layout(showlegend=False, height=260, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with b:
        rec = d["reciente"][d["reciente"]["canton"] == canton].copy()
        rec["mes"] = rec["fecha"].dt.to_period("M").dt.to_timestamp()
        mensual = rec.groupby("mes")["lluvia"].sum().reset_index()
        mensual["mes_n"] = mensual["mes"].dt.month
        normal = d["clim_mes"].loc[d["clim_mes"]["canton"] == canton, ["mes", "lluvia_mensual_normal"]]
        mensual = mensual.merge(normal.rename(columns={"mes": "mes_n"}), on="mes_n", how="left")
        fig = go.Figure()
        fig.add_bar(x=mensual["mes"], y=mensual["lluvia"], name="Lluvia del mes", marker_color="#3b7dd8")
        fig.add_scatter(x=mensual["mes"], y=mensual["lluvia_mensual_normal"], name="Normal (2010–2021)",
                        mode="lines+markers", line=dict(color="#333", dash="dash"))
        fig.update_layout(title="Lluvia de los últimos 12 meses frente a lo normal", yaxis_title="mm/mes",
                          height=300, margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")

# ================================================================= PESTAÑA 2
with tab_cultivos:
    st.subheader("¿Qué siembro? y ¿cómo lo cuido?")
    lista = sorted(d["aptitud"]["canton"].unique())
    canton2 = st.selectbox("Cantón", lista, index=lista.index(canton) if canton in lista else 0, key="cult")
    apt = d["aptitud"][d["aptitud"]["canton"] == canton2].sort_values("indice_aptitud", ascending=False)
    clima = apt.iloc[0]
    st.caption(f"Clima del cantón: temperatura media **{clima.tmed} °C**, lluvia anual **{clima.lluvia_anual:.0f} mm**, "
               f"pH del suelo **{clima.ph}**.")

    izq, der = st.columns([3, 2])
    with izq:
        st.markdown("#### Módulo A — Aptitud de cultivos (FAO ECOCROP + altitud en Ecuador)")
        icono_clase = {"apto": "✅ apto", "marginal": "⚠️ marginal", "no apto": "❌ no apto"}
        st.dataframe(
            pd.DataFrame({"Cultivo": apt["cultivo"], "Aptitud": apt["indice_aptitud"],
                          "Clase": apt["clase"].map(icono_clase), "Limitantes": apt["limitantes"]}),
            hide_index=True, width="stretch",
            column_config={"Aptitud": st.column_config.ProgressColumn("Aptitud", min_value=0, max_value=1, format="%.2f")})
        st.caption("Índice = mínimo de los factores de temperatura, lluvia, pH y altitud (ley del mínimo). "
                   "Apto ≥ 0,6 · marginal 0,3–0,6.")

    with der:
        st.markdown("#### Módulo C — Cuidados recomendados")
        cultivos_ordenados = apt["cultivo"].tolist()
        cultivo = st.selectbox("Cultivo", cultivos_ordenados)
        etapa = st.radio("Etapa del cultivo", ETAPAS, horizontal=True)
        f2 = riesgo.set_index("canton").loc[canton2]
        tipo = f2.tipo_probable if f2.nivel != "bajo" else "ninguno"
        st.markdown(f"Riesgo para las próximas semanas: **{ICONOS[f2.nivel]} {f2.nivel}** ({f2.tipo_txt}) · modelo {modelo}")
        if apt.set_index("cultivo").loc[cultivo, "clase"] == "no apto":
            st.warning(f"El {cultivo.lower()} no es apto para {canton2} según el Módulo A.")
        recs = recomendar(d["reglas"], tipo, f2.nivel, cultivo, etapa)
        if recs.empty:
            st.info("No hay reglas para esta combinación. Pueden agregarlas en `conocimiento/reglas_cuidados.csv`.")
        for _, r in recs.iterrows():
            st.markdown(f"- {r.recomendacion}  \n  <span style='color:gray;font-size:0.8em'>"
                        f"{r.cultivo} · {r.etapa} · fuente: {r.fuente_a_validar}</span>", unsafe_allow_html=True)

    st.markdown("#### Mapa de aptitud de todos los cantones")
    piv = d["aptitud"].pivot(index="canton", columns="cultivo", values="indice_aptitud")
    fig = px.imshow(piv, color_continuous_scale="YlGn", zmin=0, zmax=1, aspect="auto", text_auto=".1f")
    fig.update_layout(height=750, margin=dict(t=10), coloraxis_colorbar_title="aptitud")
    st.plotly_chart(fig, width="stretch")

# ================================================================= PESTAÑA 3
with tab_modelos:
    st.subheader("Comparación de modelos — periodo de prueba")
    st.caption(f"Prueba: {meta['periodos']['prueba']} ({meta['n_muestras']['prueba']} pronósticos semanales). "
               f"Modelo elegido con validación ({meta['periodos']['validacion']}): **{meta['mejor_modelo']}**.")
    nombres = {"accuracy": "Accuracy", "precision_macro": "Precisión (macro)", "recall_macro": "Recall (macro)",
               "f1_macro": "F1-macro", "recall_alto": "Recall riesgo alto", "precision_alto": "Precisión riesgo alto",
               "ap_alto": "AP riesgo alto"}
    m = d["metricas"].rename(columns=nombres)
    st.markdown("#### 1. Tabla de métricas")
    st.dataframe(m.style.format("{:.3f}").highlight_max(axis=0, color="#b7e4c7"), width="stretch")
    st.caption("Lo más importante es el **recall de riesgo alto**: cuántos eventos reales se anticiparon.")

    st.markdown("#### 2. Barras agrupadas")
    larga = m.reset_index(names="Modelo").melt(id_vars="Modelo", var_name="Métrica", value_name="Valor")
    fig = px.bar(larga, x="Métrica", y="Valor", color="Modelo", barmode="group", range_y=[0, 1],
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=420, legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### 3. Matrices de confusión")
    cols = st.columns(len(d["matrices"]))
    for col, (nombre, cm) in zip(cols, d["matrices"].items()):
        cm = np.array(cm)
        norm = cm / cm.sum(1, keepdims=True)
        fig = px.imshow(norm, x=CLASES, y=CLASES, color_continuous_scale="Blues", zmin=0, zmax=1,
                        labels=dict(x="predicho", y="real", color="recall"))
        fig.update_traces(text=cm, texttemplate="%{text}")
        fig.update_layout(title=nombre, height=330, margin=dict(t=40, b=10, l=10, r=10), coloraxis_showscale=False)
        col.plotly_chart(fig, width="stretch")
    st.caption("Filas = clase real; el color es la proporción de cada fila (recall por clase); el número es el conteo.")

    st.markdown("#### 4. Curvas precisión-recall (riesgo alto)")
    ap = d["metricas"]["ap_alto"]
    pr = d["pr"].assign(Modelo=lambda x: x["modelo"] + " (AP=" + x["modelo"].map(ap).round(2).astype(str) + ")")
    fig = px.line(pr, x="recall", y="precision", color="Modelo", color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=420, xaxis_title="Recall", yaxis_title="Precisión", yaxis_range=[0, 1])
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### 5. Importancia de variables")
    imp = d["importancias"]
    tipo_imp = st.radio("Tipo", list(imp.columns), horizontal=True, index=list(imp.columns).index("Perm. LSTM") if "Perm. LSTM" in imp else 0)
    top = imp[tipo_imp].sort_values().tail(15)
    fig = px.bar(top, orientation="h", labels={"value": "importancia", "index": "variable"})
    fig.update_layout(height=480, showlegend=False)
    st.plotly_chart(fig, width="stretch")
    shap_png = SALIDAS / "figuras" / "shap_xgboost_alto.png"
    if shap_png.exists():
        with st.expander("SHAP de XGBoost para la clase riesgo alto"):
            st.image(str(shap_png))

    st.markdown("#### ¿Aporta El Niño? (XGBoost con y sin ONI)")
    st.dataframe(d["ablacion"], hide_index=True, width="stretch")
    with st.expander("Métricas en validación (2022), con las que se eligió el modelo"):
        st.dataframe(d["metricas_val"].rename(columns=nombres).style.format("{:.3f}"), width="stretch")

st.divider()
st.caption("AgroClima EC · Datos: CHIRPS (UCSB), NASA POWER, NOAA CPC (ONI), ISRIC SoilGrids, FAO ECOCROP · "
           "Proyecto académico, no reemplaza los boletines oficiales del INAMHI ni de la SNGR.")
