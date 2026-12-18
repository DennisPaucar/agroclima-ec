# 🌱 AgroClima EC

Sistema de alerta temprana de riesgo agroclimático por cantón para Ecuador (piloto: Manabí, Los Ríos y Pichincha).

- **Módulo A, "¿Qué siembro?":** aptitud de 8 cultivos por cantón (FAO ECOCROP más rangos de altitud de Ecuador).
- **Módulo B, "¿Viene un evento?":** riesgo bajo, medio o alto de exceso o déficit de lluvia entre 2 y 4 semanas después de la fecha de emisión. Compara Random Forest, XGBoost y LSTM contra un modelo de referencia.
- **Módulo C, cuidados:** base de reglas `riesgo × cultivo × etapa → cuidado`.

## Estructura

```
agroclima-ec/
├── notebooks/AgroClima_EC.ipynb   ← todo el flujo: descarga, EDA, limpieza, variables, modelos, comparación
├── app/app.py                     ← app de Streamlit (3 pestañas)
├── datos/cantones_piloto.csv      ← 29 cantones con coordenadas y altitud (Machachi y Tosagua marcados como demo)
├── conocimiento/
│   ├── cultivos_ecocrop.csv       ← rangos de temperatura, lluvia, pH y altitud por cultivo
│   └── reglas_cuidados.csv        ← base de reglas del Módulo C
├── salidas/                       ← lo que genera el notebook y lee la app
├── requirements.txt               ← dependencias de la app
└── requirements-notebook.txt
```

## 1. Correr el notebook en Google Colab

1. Suban la carpeta `agroclima-ec` completa a la raíz de su Google Drive (`MyDrive/agroclima-ec`).
2. Abran `notebooks/AgroClima_EC.ipynb` con Colab.
3. En la celda de configuración ajusten:
   - `MODO = "real"`
   - `GEE_PROYECTO = "su-proyecto"`: el ID del proyecto de Google Cloud registrado en [Earth Engine](https://code.earthengine.google.com/register) (es gratis para uso académico). Si aún no lo tienen, pongan `USAR_CHIRPS_GEE = False` y la lluvia saldrá de NASA POWER.
4. *Entorno de ejecución → Ejecutar todas*. La primera vez descarga unos 16 años de datos diarios de 29 cantones, lo que toma entre 10 y 20 minutos. Los archivos quedan en `datos/crudos/` y no se vuelven a descargar.
5. Al final, la carpeta `salidas/` en Drive tiene las tablas, figuras y modelos.

`MODO = "demo"` genera datos **sintéticos** para probar el código sin internet. Los resultados que trae ahora la carpeta `salidas/` salen de ese modo y **no sirven para el informe**. La app muestra un aviso amarillo mientras sean datos de demostración.

## 2. Correr la app

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

La app no necesita TensorFlow: lee las predicciones que ya calculó el notebook. Para actualizar el pronóstico, se vuelve a correr el notebook (borrando `datos/crudos/nasa_power.csv` y `chirps.csv` para que se descarguen los días nuevos) y se reemplaza `salidas/`.

**Publicar:** suban el proyecto a GitHub, incluida la carpeta `salidas/` (sin `salidas/modelos/`, que el `.gitignore` excluye). Luego, en [Streamlit Community Cloud](https://share.streamlit.io), elijan *New app* y pongan `app/app.py` como archivo principal.

**Polígonos de cantones (opcional):** si guardan un GeoJSON de los cantones en `datos/cantones.geojson`, con una propiedad `canton` que tenga los mismos nombres de `cantones_piloto.csv`, el mapa pinta los polígonos además de los círculos. Pueden sacarlo de los límites del INEC o de GADM.

## Decisiones de metodología (para el informe)

| Tema | Decisión |
|---|---|
| Unidad de pronóstico | Un pronóstico por cantón **cada lunes**, para los días 14 a 28 siguientes |
| Etiquetas | Percentiles de lluvia futura por cantón y mes (P10/P25/P75/P90), calculados **solo con 2010–2021**. El déficit solo cuenta en meses con lluvia normal ≥ 30 mm |
| Fuga de información | El ONI se usa con 2 meses de retraso (cuando ya estaba publicado). Climatologías y percentiles solo con entrenamiento. Purga de 28 días entre conjuntos |
| Partición | Entrenamiento 2010–2021, validación 2022, prueba 2023 en adelante |
| Escalado | `StandardScaler` dentro de un `Pipeline` |
| Desbalance | Pesos de clase (en el notebook también está el ejemplo con SMOTE) |
| Hiperparámetros | `RandomizedSearchCV` con `PredefinedSplit` (entrena en 2010–2021 y evalúa en 2022) |
| Elección del modelo | Recall de riesgo alto + 0,5 × F1-macro **en validación**. Se reporta en prueba |
| Temperatura en la Sierra | Corrección por altitud (−6,5 °C/km) entre la celda de NASA POWER y la cabecera cantonal |
| Aporte de El Niño | Ablación: XGBoost con y sin ONI, separado por Costa y Sierra |

## Pendientes antes de presentar

- [ ] Correr el notebook en modo real y revisar las métricas.
- [ ] Revisar los rangos de `cultivos_ecocrop.csv` con la base de FAO ECOCROP. Son rangos globales: con ellos la papa en Machachi sale "marginal" por temperatura, porque las variedades andinas toleran climas más fríos. Conviene ajustarlos con datos del INIAP o reemplazarlos por los mapas de aptitud del MAG cuando lleguen.
- [ ] Confirmar cada regla de `reglas_cuidados.csv` con la guía técnica real del INIAP o del MAG y anotar la cita exacta. La columna `fuente_a_validar` solo indica de qué tipo de guía debería salir.
- [ ] Cuando lleguen los eventos de la SGR, cruzarlos con las alertas de `salidas/predicciones_prueba.csv`.

*Proyecto académico. No reemplaza los boletines oficiales del INAMHI ni de la SNGR.*
