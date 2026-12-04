
from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

from credit_inference import predecir_clientes

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Riesgo crediticio",
    layout="wide"
)

# Recuperación del modelo entrenado
@st.cache_resource
def cargar_modelo():
    return joblib.load(
        BASE / "modelos/modelo_crediticio_v1.joblib"
    )

artefacto = cargar_modelo()

st.title("Evaluación de riesgo crediticio")

st.caption(
    f'{artefacto["nombre"]} | Versión {artefacto["version"]}'
)

st.write(
    "Estimación de la probabilidad de incumplimiento "
    "y priorización del seguimiento de clientes."
)

# Carga de datos
archivo = st.file_uploader(
    "Cargar archivo de clientes",
    type=["csv"]
)

if archivo is None:
    st.info("Sin archivo cargado, se utilizarán datos de ejemplo.")

# Generación de predicciones y registro de la consulta
if st.button("Evaluar clientes", type="primary"):

    st.session_state.pop("resultados", None)

    try:
        if archivo is None:
            datos = pd.read_csv(BASE / "data/ejemplo_clientes.csv")
            ruta_log = BASE / "logs/prueba_app.csv"
        else:
            datos = pd.read_csv(archivo)
            ruta_log = BASE / "logs/predicciones.csv"

        st.session_state["resultados"] = predecir_clientes(
            datos, artefacto, ruta_log
        )

    except Exception as error:
        st.error(f"No se pudo procesar el archivo: {error}")

# Presentación de los resultados de la última consulta
if "resultados" in st.session_state:

    resultados = st.session_state["resultados"]

    conteos = resultados["Nivel de riesgo"].value_counts().reindex(
        ["Bajo", "Medio", "Alto"], fill_value=0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Clientes evaluados", len(resultados))
    col2.metric("Seguimiento preventivo", int(conteos["Medio"]))
    col3.metric("Seguimiento prioritario", int(conteos["Alto"]))

    st.subheader("Distribución por nivel de riesgo")
    st.bar_chart(conteos)

    st.subheader("Resultados de la última evaluación")

    resultados = resultados.sort_values(
        "Probabilidad", ascending=False
    )

    st.dataframe(
        resultados.round(4),
        hide_index=True
    )

    st.download_button(
        "Descargar resultados",
        resultados.to_csv(index=False),
        file_name="predicciones.csv",
        mime="text/csv"
    )

st.caption(
    "Prototipo académico de apoyo al seguimiento de clientes. "
    "No sustituye la evaluación del analista."
)
