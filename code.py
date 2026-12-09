import streamlit as st
import pandas as pd
from google import genai

st.set_page_config(page_title="Analizador IA de Datos", layout="wide")
st.title("🤖 Analizador de Datos Empresariales con IA")

st.sidebar.header("Configuración de IA")
api_key = st.sidebar.text_input("Gemini API Key (opcional):", type="password")
st.sidebar.caption("Podés obtener una clave gratuita en Google AI Studio.")

archivo = st.file_uploader("Subí un archivo CSV de la empresa:", type=["csv"])

if archivo is not None:
    df = pd.read_csv(archivo)
    
    st.subheader("Vista Previa de Datos")
    st.dataframe(df.head(10), use_container_width=True)
    
    # Resumen estadístico automático
    st.subheader("Resumen Estadístico Automático")
    st.dataframe(df.describe(), use_container_width=True)
    
    # Si existen columnas Ingresos y Costos, calculamos ganancia
    if "Ingresos" in df.columns and "Costos" in df.columns:
        df["Ganancia"] = df["Ingresos"] - df["Costos"]
        st.bar_chart(df.groupby(df.columns[1])["Ganancia"].sum())

    st.divider()
    st.subheader("💬 Consultarle a la IA sobre estos datos")
    pregunta = st.text_input(
        "Escribí tu consulta:",
        placeholder="Ej: ¿Qué sucursal tiene mejor margen de ganancia y qué anomalías ves?"
    )

    if st.button("Analizar con IA") and pregunta:
        # Preparamos un contexto compacto con estadísticas y filas clave para no saturar tokens
        contexto_datos = f"""
        Columnas: {list(df.columns)}
        Total de filas: {len(df)}
        Estadísticas numéricas:
        {df.describe().to_string()}
        
        Primeras 30 filas de datos:
        {df.head(30).to_csv(index=False)}
        """
        
        prompt = f"""
        Actuá como un analista de datos senior. Respondé de forma directa, ejecutiva y con números exactos
        basándote únicamente en estos datos de la empresa:
        {contexto_datos}
        
        Pregunta del usuario: {pregunta}
        """
        
        if api_key:
            try:
                with st.spinner("Analizando métricas con Gemini..."):
                    client = genai.Client(api_key=api_key)
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt
                    )
                    st.markdown("### Respuesta del Analista IA")
                    st.write(response.text)
            except Exception as e:
                st.error(f"Error al consultar la API de Gemini: {e}")
        else:
            st.warning("No ingresaste una API Key en la barra lateral. Mostrando resumen analítico local:")
            st.info(f"El dataset tiene {len(df)} registros y {len(df.columns)} columnas ({', '.join(df.columns)}). Ingresá tu Gemini API Key para habilitar respuestas en lenguaje natural.")
else:
    st.info("👆 Subí un archivo CSV (por ejemplo `ventas_ejemplo.csv`) para comenzar el análisis.")